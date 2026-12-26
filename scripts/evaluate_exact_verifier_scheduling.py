"""Measure exact early execution of the same verifier panel and fusion rule."""

import argparse
from functools import lru_cache
from itertools import combinations, permutations
import json
from pathlib import Path

import numpy as np

from audit_cave import FAMILIES
from evaluate_rcmv import POOL, load, weights


CORE = ("qwen7b", "llama31", "gemma2_9b", "mistral7b")
RULES = ("or", "and", "strict_majority")
POLICIES = ("full_panel", "fixed_order", "fastest_first", "best_fixed_order", "conditional_order")


def order_result(votes, costs, order, threshold):
    sorted_votes = votes[:, order]
    n = len(order)
    seen = np.arange(1, n+1)
    rejections = sorted_votes.cumsum(axis=1)
    determined = (rejections >= threshold) | (rejections+n-seen < threshold)
    first_determined = determined.argmax(axis=1)
    rows = np.arange(len(votes))
    final = rejections[rows, first_determined] >= threshold
    seconds = costs[:, order].cumsum(axis=1)[rows, first_determined]
    return final, first_determined+1, seconds


def fit_tree(votes, costs, threshold, static_order):
    """Minimize training-time cost conditional on the currently observed verdicts."""
    n = votes.shape[1]

    @lru_cache(maxsize=None)
    def solve(state):
        pending = [i for i,v in enumerate(state) if v == -1]
        rejects = state.count(1)
        if rejects >= threshold or rejects+len(pending) < threshold:
            return 0., None
        matched = np.ones(len(votes), dtype=bool)
        for i, answer in enumerate(state):
            if answer != -1:
                matched &= votes[:, i] == answer
        size = np.count_nonzero(matched)
        if not size:
            # This fallback concerns ordering only. It cannot change the fused result.
            return 0., next(i for i in static_order if i in pending)
        best_seconds, best_model = np.inf, None
        for i in pending:
            expected = costs[matched, i].sum()
            for answer in (0, 1):
                group_count = np.count_nonzero(matched & (votes[:, i] == answer))
                if group_count:
                    updated = tuple(answer if j == i else state[j] for j in range(n))
                    expected += group_count*solve(updated)[0]
            expected /= size
            if expected < best_seconds-1e-10:
                best_seconds, best_model = expected, i
        return best_seconds, best_model

    return solve


def tree_result(votes, costs, choose, threshold):
    n = votes.shape[1]
    final, calls, seconds = np.zeros(len(votes), bool), np.zeros(len(votes), int), np.zeros(len(votes))
    for i, (v, t) in enumerate(zip(votes, costs)):
        state = [-1]*n
        while state.count(1) < threshold <= state.count(1)+state.count(-1):
            _, model = choose(tuple(state))
            if model is None or state[model] != -1:
                raise RuntimeError("Invalid scheduling state")
            state[model] = int(v[model])
            calls[i] += 1
            seconds[i] += t[model]
        final[i] = state.count(1) >= threshold
    return final, calls, seconds


def evaluate_fold(votes, costs, train, threshold, orders):
    x, t = votes[train], costs[train]
    fixed = orders[0]
    fastest = tuple(np.argsort(t.mean(axis=0), kind="stable"))
    optimized = min(orders, key=lambda order: order_result(x, t, order, threshold)[2].mean())
    chooser = fit_tree(x, t, threshold, optimized)
    xv, tv = votes[~train], costs[~train]
    reference = xv.sum(axis=1) >= threshold
    predictions = {
        "full_panel": (reference, np.full(len(xv), xv.shape[1]), tv.sum(axis=1)),
        "fixed_order": order_result(xv, tv, fixed, threshold),
        "fastest_first": order_result(xv, tv, fastest, threshold),
        "best_fixed_order": order_result(xv, tv, optimized, threshold),
        "conditional_order": tree_result(xv, tv, chooser, threshold),
    }
    for name, (verdict, calls, time) in predictions.items():
        if not np.array_equal(verdict, reference):
            raise AssertionError(f"{name} changed a terminal verdict")
        if (calls > xv.shape[1]).any() or (time > tv.sum(axis=1)+1e-9).any():
            raise AssertionError(f"{name} spent more resources than calling all verifiers")
    return predictions


def evaluate(data_dir, replicates):
    data = {name: load(data_dir, name) for name in FAMILIES}
    rng = np.random.default_rng(20261214)
    n = len(CORE)
    idx = [POOL.index(m) for m in CORE]
    selection = list(permutations(range(n)))
    resamples = {family: weights(item[3], replicates, rng) for family,item in data.items()}
    out = {"pool": CORE, "exact_terminal_policy": True, "draws": replicates, "results": {}}
    for rule, threshold in zip(RULES, (1, n, n//2+1)):
        row = out["results"][rule] = {}
        boots = {name: [] for name in POLICIES}
        families = row["families"] = {}
        for family, (y, votes, costs, groups, folds) in data.items():
            x, t = votes[:, idx], costs[:, idx]
            usage = {name: np.zeros((len(y), 2)) for name in POLICIES}
            for fold in np.unique(folds):
                train = folds != fold
                for name, (_, calls, seconds) in evaluate_fold(x, t, train, threshold, selection).items():
                    usage[name][~train] = np.column_stack([calls, seconds])
            verdict = x.sum(axis=1) >= threshold
            catch, fa = (float(verdict[y == label].mean()) for label in (1, 0))
            families[family] = {"catch": catch, "false_alarm": fa, "balanced_accuracy": .5*(1+catch-fa)}
            w = resamples[family]
            for name, u in usage.items():
                calls, seconds = u.mean(axis=0)
                families[family][name] = {"mean_calls": float(calls), "mean_logged_seconds": float(seconds)}
                boots[name].append((w@u)/w.sum(axis=1, keepdims=True))
        metrics = row["macro"] = {
            k: float(np.mean([v[k] for v in families.values()]))
            for k in ("catch", "false_alarm", "balanced_accuracy")
        }
        for name in POLICIES:
            metrics[name] = {k: float(np.mean([v[name][k] for v in families.values()]))
                             for k in ("mean_calls", "mean_logged_seconds")}
        mean_draws = {name: np.mean(series, axis=0) for name,series in boots.items()}
        row["conditional_vs"] = {}
        for other in POLICIES[:-1]:
            baseline = mean_draws[other]
            contextual = mean_draws["conditional_order"]
            row["conditional_vs"][other] = {
                "relative_time_saved": 1-metrics["conditional_order"]["mean_logged_seconds"]/metrics[other]["mean_logged_seconds"],
                "relative_time_saved_ci95": np.quantile(1-contextual[:, 1]/baseline[:, 1], [.025,.975]).tolist(),
            }
    return out


def summarize_savings(fixed, adaptive):
    """Summarize panel savings using common question draws across all panels."""
    ratios = 1 - adaptive / fixed
    point = ratios[0]
    return {
        "fixed_seconds": float(fixed[0].mean()),
        "adaptive_seconds": float(adaptive[0].mean()),
        "mean_saved": float(point.mean()),
        "mean_ci95": np.quantile(ratios[1:].mean(axis=1), [.025, .975]).tolist(),
        "median_saved": float(np.median(point)),
        "median_ci95": np.quantile(np.median(ratios[1:], axis=1), [.025, .975]).tolist(),
        "faster_panels": int(np.count_nonzero(point > 1e-10)),
        "slower_panels": int(np.count_nonzero(point < -1e-10)),
        "ties": int(np.count_nonzero(np.abs(point) <= 1e-10)),
    }


def evaluate_all_panels(data_dir, replicates):
    """Compare all four-verifier panels at every threshold on shared grouped folds."""
    data = {family: load(data_dir, family) for family in FAMILIES}
    rng = np.random.default_rng(20261214)
    panel_size = 4
    orders = tuple(permutations(range(panel_size)))
    panels = tuple(combinations(range(len(POOL)), panel_size))
    resamples = {
        family: np.vstack((np.ones(len(y)), weights(groups, replicates, rng)))
        for family, (y, _, _, groups, _) in data.items()
    }
    results = {}
    for threshold in range(1, panel_size + 1):
        by_family = {}
        n_decisions = 0
        for family, (y, votes, costs, _, folds) in data.items():
            times = np.empty((len(y), len(panels), 2))
            for col, panel in enumerate(panels):
                x, t = votes[:, panel], costs[:, panel]
                for fold in np.unique(folds):
                    train = folds != fold
                    runs = evaluate_fold(x, t, train, threshold, orders)
                    _, _, fixed = runs["best_fixed_order"]
                    _, _, adaptive = runs["conditional_order"]
                    if threshold in (1, panel_size):
                        # The adaptive class collapses to fixed permutations.
                        # Use the same fitted permutation to resolve calibration ties.
                        adaptive = fixed
                    times[~train, col] = np.column_stack((fixed, adaptive))
            w = resamples[family]
            draws = (w @ times.reshape(len(y), -1)) / w.sum(axis=1, keepdims=True)
            by_family[family] = draws.reshape(len(w), len(panels), 2)
            n_decisions += len(y) * len(panels)

        fixed, adaptive = np.mean(list(by_family.values()), axis=0).transpose(2, 0, 1)
        results[threshold] = {
            "macro": summarize_savings(fixed, adaptive),
            "families": {
                family: summarize_savings(*draws.transpose(2, 0, 1))
                for family, draws in by_family.items()
            },
            "panels": [
                {"verifiers": [POOL[i] for i in panel],
                 **summarize_savings(fixed[:, col:col+1], adaptive[:, col:col+1])}
                for col, panel in enumerate(panels)
            ],
            "panel_item_decisions": n_decisions,
            "decision_changes": 0,
        }
    return {"pool": POOL, "items": {family: len(arrays[0]) for family, arrays in data.items()},
            "seed": 20261214, "draws": replicates, "results": results}


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--all-panels", action="store_true", help="Sweep every four-verifier panel and threshold.")
    parser.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    if args.all_panels:
        result = evaluate_all_panels(args.data_dir, args.bootstrap)
        default_name = "exact_scheduling_panel_sweep.json"
    else:
        result = evaluate(args.data_dir, args.bootstrap)
        default_name = "exact_verifier_scheduling.json"
    output = args.output or root / "results/tables" / default_name
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
