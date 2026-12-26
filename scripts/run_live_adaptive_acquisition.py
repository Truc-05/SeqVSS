"""Freeze the replay policy and evaluate it on fresh questions with local Ollama."""

import argparse
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

import numpy as np
from scipy.stats import beta

from evaluate_adaptive_verifier_panels import REJECT, HistoryProgram
from evaluate_exact_verifier_scheduling import order_result
from evaluate_quality_constrained_latency import MARGIN, MAX_CALLS, NAMES, choose, options
from evaluate_rcmv import POOL, load
from run_live_ollama_quality import (
    FAMILIES, SYSTEM, cohort, eligible_cohorts, hash_text, read_rows, request, verify,
)


MODELS = dict(qwen7b="qwen2.5:7b", llama31="llama3.1:8b", mistral7b="mistral:7b",
              llama32_3b="llama3.2:3b", gemma2_9b="gemma2:9b",
              mistral_small_24b="mistral-small3.1:24b")
POLICIES = ("static", "adaptive")
CONFIRM_PER_CLASS_PER_FAMILY = 915
CERTIFICATION_ALPHA = .05 / (2 * len(FAMILIES))
LOCKED_MODULES = ("run_live_adaptive_acquisition.py", "run_live_ollama_quality.py",
                    "run_targeted_context_pilot.py", "evaluate_adaptive_verifier_panels.py",
                    "evaluate_quality_constrained_latency.py", "evaluate_exact_verifier_scheduling.py",
                    "evaluate_rcmv.py", "audit_cave.py")


def digest(value):
    return hash_text(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False))


def module_hashes():
    scripts = Path(__file__).resolve().parent
    return {name: sha256((scripts / name).read_bytes()).hexdigest() for name in LOCKED_MODULES}


def freeze(data):
    program = HistoryProgram(len(POOL), MAX_CALLS)
    plans = {}
    for family in FAMILIES:
        y, votes, seconds, _, folds = load(data, family)
        training = np.ones(len(y), dtype=bool)
        specs, reference, candidates = options(votes, seconds, training)
        selected = choose(candidates, y, training, specs, reference)
        column = NAMES.index("catch_priority_mixture")
        static = candidates[0] @ selected[:, column]
        fixed = candidates[0] @ selected[:, NAMES.index("constrained_fixed")]
        target = (max(static[y == 1].mean(), fixed[y == 1].mean()),
                  candidates[0, y == 0, reference].mean())
        guards = [(folds == fold, static, MARGIN / 2) for fold in np.unique(folds)]
        policy = program.fit(y, votes, seconds, target, guards=guards)
        mixture = []
        for index in np.flatnonzero(selected[:, column] > 0):
            subset, threshold = specs[index]
            order = min(permutations(subset), key=lambda p: order_result(votes, seconds, p, threshold)[2].mean())
            mixture.append(dict(order=order, threshold=threshold, weight=float(selected[index, column])))
        plans[family] = dict(adaptive=policy.tolist(), static=mixture,
                             training_input_sha256=digest([y.tolist(), votes.tolist(), seconds.tolist(), folds.tolist()]))
    return dict(protocol="verdict-history-adaptive-v1", max_calls=MAX_CALLS, plans=plans,
                model_tags=[MODELS[name] for name in POOL], pool=POOL, module_sha256=module_hashes(),
                confirm_per_class_per_family=CONFIRM_PER_CLASS_PER_FAMILY,
                margins=dict(catch_loss=MARGIN, added_false_alarm=MARGIN, alpha_per_bound=CERTIFICATION_ALPHA),
                fallback="Majority of acquired verdicts, ties accepted at a zero-mass state.")


def draw(key, policy, step):
    return int(hash_text(f"adaptive-live-v1:{policy}:{key}:{step}")[:13], 16) / 16**13


def choose_action(weights, sample):
    cumulative = np.cumsum(weights)
    if cumulative[-1] <= 0:
        raise ValueError("Cannot sample from empty action mass")
    return min(len(weights) - 1, int(np.searchsorted(cumulative, sample * cumulative[-1], side="right")))


def execute(url, program, plan, key, item, name):
    started = perf_counter()
    overhead, calls, observed = 0., [], {}
    seed = int(hash_text("adaptive-verdict:" + key)[:7], 16)
    if name == "static":
        index = choose_action([p["weight"] for p in plan["static"]], draw(key, name, 0))
        panel = plan["static"][index]
        order, threshold = panel["order"], panel["threshold"]
    else:
        policy = np.asarray(plan["adaptive"])
    overhead += perf_counter() - started
    fallback = False
    for step in range(MAX_CALLS + 1):
        before_decision = perf_counter()
        if name == "static":
            rejects = sum(observed.values())
            if rejects >= threshold or step - rejects > len(order) - threshold:
                decision = int(rejects >= threshold)
                overhead += perf_counter() - before_decision
                break
            action = order[step]
        else:
            state = program.state_id[tuple(sorted(observed.items()))]
            actions = np.flatnonzero(program.parents == state)
            weights_ = policy[actions]
            if weights_.sum() == 0:
                decision = int(2 * sum(observed.values()) > step)
                fallback = True
                overhead += perf_counter() - before_decision
                break
            action = program.action_types[actions[choose_action(weights_, draw(key, name, step))]]
            if action < 0:
                decision = int(action == REJECT)
                overhead += perf_counter() - before_decision
                break
        overhead += perf_counter() - before_decision
        record = verify(url, MODELS[POOL[action]], SYSTEM[item["family"]], item["prompt"], seed)
        calls.append(record)
        if record["reject"] is None:
            # An abstention is counted as a verification error in its class in reporting.
            decision = None
            break
        observed[action] = record["reject"]
    else:
        raise ArithmeticError("The frozen policy exceeded its call horizon")
    return dict(id=key, family=item["family"], label=item["label"], policy=name, calls=calls,
                reject=decision, majority_fallback=fallback, decision_overhead_seconds=overhead,
                wall_seconds=perf_counter() - started)


def report(rows, confirm):
    pairs = {}
    for row in rows:
        pairs.setdefault(row["id"], {})[row["policy"]] = row
    if any(set(pair) != set(POLICIES) for pair in pairs.values()):
        raise ValueError("Both policies must finish on every held-out item")
    summary, upper = {}, {}
    rng = np.random.default_rng(20261214)
    timings = []
    for family in FAMILIES:
        subset = [pair for pair in pairs.values() if pair["static"]["family"] == family]
        by_policy = [[pair[name] for pair in subset] for name in POLICIES]
        counts, errors = {}, []
        for name, selected in zip(POLICIES, by_policy):
            label = np.array([r["label"] for r in selected])
            abstained = np.array([r["reject"] is None for r in selected])
            reject = np.array([1-r["label"] if r["reject"] is None else r["reject"] for r in selected])
            errors.append(reject != label)
            times = np.array([r["wall_seconds"] for r in selected])
            counts[name] = dict(catch=float(reject[label == 1].mean()), false_alarm=float(reject[label == 0].mean()),
                                wall_seconds=float(times.mean()), p50_p95_seconds=np.quantile(times,[.5,.95]).tolist(),
                                mean_calls=float(np.mean([len(r["calls"]) for r in selected])),
                                mean_decision_overhead_seconds=float(np.mean([r["decision_overhead_seconds"] for r in selected])),
                                abstentions=int(abstained.sum()), majority_fallbacks=sum(r["majority_fallback"] for r in selected))
        added = errors[1] & ~errors[0]
        upper[family] = {}
        for y in (0, 1):
            a, n = int(added[label == y].sum()), int((label == y).sum())
            upper[family][str(y)] = dict(added=a, items=n,
                                        upper=1. if a == n else float(beta.ppf(1-CERTIFICATION_ALPHA, a+1, n-a)))
        time = np.array([[row["wall_seconds"] for row in selected] for selected in by_policy]).T
        draws = []
        for y in (0, 1):
            strata = np.flatnonzero(label == y)
            draws.append(rng.choice(strata, size=(5000, len(strata))))
        indices = np.concatenate(draws, axis=1)
        timings.append(np.vstack((time.mean(axis=0),time[indices].mean(axis=1))))
        summary[family] = counts
    macro_time = np.mean(timings, axis=0)
    saving = 1 - macro_time[:,1] / macro_time[:,0]
    return dict(families=summary, paired_added_error_upper_bounds=upper,
                relative_wall_time_saved=dict(value=float(saving[0]), ci95=np.quantile(saving[1:],[.025,.975]).tolist()),
                passed_two_point_certification=all(v["upper"] <= MARGIN for cells in upper.values() for v in cells.values())
                if confirm else None)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "data")
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--solution-dir", type=Path, help="Fresh adjudicated GSM8K and MBPP solver caches")
    parser.add_argument("--exclude-run", type=Path, action="append", default=[])
    parser.add_argument("--pilot", type=int, help="Use this many independent questions per family and label")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:11579")
    args = parser.parse_args()
    if args.freeze:
        plan = freeze(args.data)
        with args.lock.open("x") as handle:
            json.dump(dict(sha256=digest(plan), plan=plan), handle, indent=2, allow_nan=False)
            handle.write("\n")
        print(digest(plan))
        return
    locked = json.loads(args.lock.read_text())
    plan = locked["plan"]
    if digest(plan) != locked["sha256"] or plan["module_sha256"] != module_hashes():
        parser.error("The lock or execution code changed")
    url = urlsplit(args.url)
    if url.scheme != "http" or url.hostname != "127.0.0.1" or url.username or url.path or url.query or url.fragment:
        parser.error("Use only a loopback Ollama endpoint")
    previous = root / "results/tables/ollama_live_quality_latency_calls.jsonl"
    exclude_paths = [previous, *args.exclude_run]
    excluded = {row["id"] for path in exclude_paths for row in read_rows(path)}
    eligible = eligible_cohorts(args.data, excluded, args.solution_dir)
    counts = {family: {label: len(rows) for label, rows in values.items()} for family, values in eligible.items()}
    n = CONFIRM_PER_CLASS_PER_FAMILY if args.pilot is None else args.pilot
    if n < 1:
        parser.error("The pilot size must be positive")
    if args.plan_only:
        print(json.dumps(dict(eligible=counts, required_per_family_and_class=n,
                              locked_sha256=locked["sha256"], required_models=plan["model_tags"]), indent=2))
        return
    if args.out is None:
        parser.error("--out is required to write the call records and report")
    calls_path = args.out.with_suffix(".jsonl")
    if calls_path.exists() or args.out.exists():
        parser.error("Choose a new output path to retain existing study records")
    manifest = cohort(eligible, 0, n)
    api_tags = {m["name"]: m["digest"] for m in request(args.url, "/api/tags")["models"]}
    missing = set(plan["model_tags"]) - api_tags.keys()
    if missing:
        parser.error("Missing local study checkpoints: " + ", ".join(sorted(missing)))
    program = HistoryProgram(len(POOL), MAX_CALLS)
    rows = []
    ordered = sorted(manifest, key=lambda key: hash_text("adaptive-live-order:" + key))
    with calls_path.open("x", buffering=1) as handle:
        for position, key in enumerate(ordered):
            item = manifest[key]
            order = POLICIES if position % 2 == 0 else POLICIES[::-1]
            for name in order:
                row = execute(args.url, program, plan["plans"][item["family"]], key, item, name)
                handle.write(json.dumps(row, allow_nan=False) + "\n")
                rows.append(row)
    payload = dict(lock_sha256=locked["sha256"], cohort_sha256=digest(manifest),
                   model_digests={tag: api_tags[tag] for tag in plan["model_tags"]},
                   confirmatory=args.pilot is None, **report(rows, args.pilot is None))
    with args.out.open("x") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
