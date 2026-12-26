"""Analyze the locked, solver-held-out MAST context-window pilot."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit_selective_verification import tied_quota
from run_targeted_context_pilot import (
    ARMS, BLOCKS, ORIGINAL_ARMS, ORIGINAL_SOLVERS, OUTCOMES, SOLVERS, excerpts, manifest,
)


RHO = 1.
QUOTA = .50
FA_CAP = .20
TOK_PRICE = .02  # Cost-aware baseline price per 1,000 tokens.


def inputs(path):
    rows, config = {}, None
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if config is None:
            config = row["experiment"]
        if config != row["experiment"]:
            raise ValueError("Mismatched experiment")
        for previous in rows.get(row["item_id"], {}).values():
            if (previous["split"], previous["label"]) != (row["split"], row["label"]):
                raise ValueError("Condition labels disagree")
        group = rows.setdefault(row["item_id"], {})
        if row["arm"] in group:
            raise ValueError("Duplicate observation")
        group[row["arm"]] = row
    return rows, config


def load_arrays(rows, cohort, arms):
    ids = sorted(cohort)
    y, split, features, decisions, prices = [], [], [], [], []
    invalid = {arm: 0 for arm in arms}
    for key in ids:
        if set(rows.get(key, {})) != set(arms):
            raise ValueError(f"Incomplete arms for {key}")
        domain, label, text = cohort[key]
        for r in rows[key].values():
            if (r["split"], r["label"]) != (domain, label):
                raise ValueError("Verdict metadata differs from frozen cohort")
        ordered = [rows[key][arm] for arm in arms]
        for arm, call in zip(arms, ordered):
            invalid[arm] += call["reject"] is None
        if ordered[0]["reject"] is None:
            continue
        # An undecided second call returns the first verifier's decision.
        first = ordered[0]["reject"]
        decisions.append([first if r["reject"] is None else r["reject"] for r in ordered])
        prices.append([[r["prompt_tokens"]+r["completion_tokens"], r["seconds"]-r["load_seconds"]]
                       for r in ordered])
        y.append(label)
        split.append(domain)
        visible = excerpts(text, key)
        def count(excerpt):
            return sum(1+bool(OUTCOMES.search(line)) for line in excerpt.splitlines() if BLOCKS.search(line))
        branch_delta = count(visible["targeted"])-count(visible["baseline"])
        features.append([np.log1p(len(text)), count(visible["baseline"]), branch_delta])
    return (np.asarray(y), np.asarray(split), np.asarray(features), np.asarray(decisions),
            np.asarray(prices), invalid)


def outcomes(y, test, d, price, x, candidates):
    chosen = list(range(1, len(candidates)+1))
    train = ~test
    initial = d[:, 0]
    new = (1-initial[:, None])*d[:, chosen]
    dist = np.bincount(y[train], minlength=2)
    weight = .5*train.sum()/dist[y[train]]
    reward = np.where(y[:, None], 1., -RHO)*new
    score = np.average(reward[train], axis=0, weights=weight)
    cost = price[:, chosen, 0]
    base_rank = (initial[test] == 0).astype(int)
    fraction = min(QUOTA, float(base_rank.mean()))
    common = tied_quota(base_rank, fraction)
    best = int(np.argmax(score))
    ges = int(np.argmax(score-TOK_PRICE*cost[train].mean(axis=0)/1000))
    # Ridge prediction uses the pre-verification metadata and the proposed window alone.
    z = np.clip((x-x[train].mean(axis=0))/np.maximum(x[train].std(axis=0), 1e-8), -4, 4)
    X = np.column_stack([np.ones(len(y)), z])
    A = X[train]
    coefficients = np.linalg.solve(A.T @ (A*weight[:, None])+np.diag([1e-5, 10, 10, 10]),
                                   A.T @ (reward[train]*weight[:, None]))
    predicted = X[test] @ coefficients
    greedy_choice = np.argmax(predicted, axis=1)
    row = np.flatnonzero(test)
    ranks = np.where(base_rank, predicted[np.arange(len(row)), greedy_choice], -np.inf)
    learned_quota = tied_quota(ranks, fraction)
    gain = np.where(y[test, None], 1., -RHO)*new[test]
    counts = np.bincount(y[test], minlength=2)
    oracle_score = gain/counts[y[test],None]
    best_oracle = oracle_score.argmax(axis=1)
    oracle_value = oracle_score[np.arange(len(row)), best_oracle]
    oracle_quota = tied_quota(oracle_value, fraction)*(oracle_value > 0)
    policies = {name: (i, common) for i, name in enumerate(candidates)}
    policies.update({"stop": (0, np.zeros(len(row))), "cost_aware_ges": (ges, common),
                     "best_static": (best, common), "direct_context_router": (greedy_choice, learned_quota),
                     "oracle": (best_oracle, oracle_quota)})
    return {
        name: (initial[test]+allocation*new[row, action], 1+allocation,
               price[row, 0, 0]+allocation*price[row, np.asarray(chosen)[action], 0],
               price[row, 0, 1]+allocation*price[row, np.asarray(chosen)[action], 1])
        for name,(action, allocation) in policies.items()
    }, {"cost_aware_ges": candidates[ges], "best_static": candidates[best]}


def stratified(y):
    rng = np.random.default_rng(20261214)
    pools = [np.flatnonzero(y == label) for label in (0, 1)]
    return tuple(np.vstack([ids, rng.choice(ids, (5000, len(ids)))]) for ids in pools)


def summary(d, resamples):
    clean, err = resamples
    fa = d[clean].mean(axis=1)
    catch = d[err].mean(axis=1)
    utility = catch-RHO*fa
    return {"catch": float(catch[0]), "false_alarm": float(fa[0]), "utility": float(utility[0]),
            "observed_fa_under_ceiling": bool(fa[0] <= FA_CAP)}, utility


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--calls", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows, config = inputs(args.calls)
    original = config.get("profile") == "original-ollama"
    arm_specs, solvers = (ORIGINAL_ARMS, ORIGINAL_SOLVERS) if original else (ARMS, SOLVERS)
    candidates = list(arm_specs)[1:]
    partner = "llama" if original else "gemma"
    partner_base, partner_target = f"{partner}_baseline", f"{partner}_targeted"
    cohort = {key: (split, y, text) for key,split,y,text in manifest(
        args.dataset, root/"data/raw_cascade_runs", config["per_label"], solvers)}
    if set(rows) != set(cohort):
        raise ValueError("Verdicts do not match manifest")
    y, split, features, decisions, prices, invalid = load_arrays(rows, cohort, arm_specs)
    test = split == "test"
    results, selected = outcomes(y, test, decisions, prices, features, candidates)
    resamples = stratified(y[test])
    arms, policies, boot = {}, {}, {}
    for i, arm in enumerate(arm_specs):
        arms[arm], boot[arm] = summary(decisions[test,i], resamples)
        arms[arm]["mean_tokens"] = float(prices[test,i,0].mean())
        arms[arm]["mean_seconds_excluding_load"] = float(prices[test,i,1].mean())
    for name,(d, calls, tokens, seconds) in results.items():
        policies[name], boot["policy:"+name] = summary(d, resamples)
        policies[name].update(mean_calls=float(calls.mean()), mean_tokens=float(tokens.mean()),
                              mean_seconds_excluding_load=float(seconds.mean()))
    pairs = [
        ("qwen_targeted", "qwen_baseline"), ("qwen_targeted", "qwen_repeat"),
        ("qwen_targeted", "qwen_random"), (partner_target, partner_base),
        ("policy:direct_context_router", "policy:cost_aware_ges"),
        ("policy:direct_context_router", "policy:best_static"),
    ]
    missed = (decisions[test,0] == 0) & (y[test] == 1)
    observed_rescues = {arm: int(decisions[test,i][missed].sum()) for i,arm in enumerate(candidates, 1)}
    interaction = ((boot[partner_target]-boot[partner_base]) -
                   (boot["qwen_targeted"]-boot["qwen_baseline"]))
    report = {"items_by_split": {dataset: np.bincount(y[split == dataset], minlength=2).tolist()
                                 for dataset in ("development", "test")},
              "invalid_verdicts": invalid, "selected_fixed_actions_on_development": selected,
              "arms": arms, "policies": policies, "missed_errors": int(missed.sum()),
              "observed_rescues": observed_rescues,
              "verifier_by_context_interaction": {"gain": float(interaction[0]),
                                                   "ci95": np.quantile(interaction[1:], [.025,.975]).tolist()},
              "contrasts": {a+" minus "+b: {"gain": float((boot[a]-boot[b])[0]),
                                           "ci95": np.quantile((boot[a]-boot[b])[1:], [.025,.975]).tolist()}
                            for a,b in pairs}}
    if original:
        report["experiment"] = config
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
