"""Replay a stop-or-call decision after Qwen at matched expected call counts."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit_cave import (
    FAMILIES, NATURAL, bootstrap_differences, load_family, realized_reward, replay, utility,
)


BUDGETS = (0.0, 0.25, 0.5, 0.75, 1.0)


def tied_quota(scores, fraction):
    """Assign exact expected quota mass, with random allocation within ties."""
    if not 0 <= fraction <= 1:
        raise ValueError("Call fraction must be in [0,1]")
    remaining = fraction * len(scores)
    scores = np.round(scores, 12)
    allocation = np.zeros(len(scores))
    for score in np.unique(scores)[::-1]:
        tied = scores == score
        spend = min(remaining, tied.sum())
        allocation[tied] = spend / tied.sum()
        remaining -= spend
        if remaining <= 1e-12:
            break
    return allocation


def quota_by_fold(scores, folds, budget):
    probabilities = np.zeros(len(scores))
    for fold in np.unique(folds):
        held = folds == fold
        probabilities[held] = tied_quota(scores[held], budget)
    return probabilities


def evaluate(data, predictions, rho, fusion, budget):
    y, h, _, folds, *_ = data
    decisions, _, _, _, _, values = predictions
    stop = decisions["anchor_only"]
    if fusion == "or":
        # A call after an anchor reject cannot change OR. Tie its priority to the bottom.
        values = {name: np.where(h, -np.inf, value) for name, value in values.items()}
    policies = {name: (decisions[name], quota_by_fold(value, folds, budget))
                for name, value in values.items()}
    policies["random_static"] = decisions["static"], np.full(len(y), budget)
    policies["accept_first_static"] = decisions["static"], quota_by_fold(1 - h, folds, budget)
    policies["anchor_only"] = stop, np.zeros(len(y))

    # The label-aware oracle uses the same fusion and may spend less than its quota.
    gain = realized_reward(y, decisions["oracle"], rho) - realized_reward(y, stop, rho)
    gain *= np.where(y == 1, 1 / np.count_nonzero(y), 1 / np.count_nonzero(y == 0))
    allocation = quota_by_fold(gain, folds, budget)
    policies["oracle_cap"] = decisions["oracle"], np.where(gain > 0, allocation, 0.0)
    actual = {name: stop + probability * (post - stop) for name, (post, probability) in policies.items()}
    rates = {name: float(probability.mean()) for name, (_, probability) in policies.items()}
    free_stop = {}
    for name, value in values.items():
        acquire = value > 1e-12
        post = np.where(acquire, decisions[name], stop)
        free_stop[name] = {"call_rate": float(acquire.mean()), "utility": utility(y, post, rho)}
    return actual, rates, free_stop


def audit(data_dir, replicates):
    rng = np.random.default_rng(20261214)
    data = {name: load_family(data_dir, name) for name in FAMILIES}
    report = {}
    contrasts = (
        ("history", "standalone"), ("direct_gain", "accept_first_static"),
        ("history", "direct_gain"), ("text_interaction", "direct_text_gain"),
        ("oracle_cap", "anchor_only"),
    )
    for fusion in ("bayes", "or"):
        report[fusion] = {}
        for rho in (0.25, 0.5, 1.0, 2.0):
            predictions = {
                family: replay(dataset, rho, fusion, for_selective=True) for family, dataset in data.items()
            }
            entries = {}
            for budget in BUDGETS:
                rows, boots = {}, {}
                for family, dataset in data.items():
                    decisions, rates, free_stop = evaluate(dataset, predictions[family], rho, fusion, budget)
                    y = dataset[0]
                    rows[family] = {
                        name: {"utility": utility(y, d, rho), "call_rate": rates[name]}
                        for name, d in decisions.items()
                    }
                    boots[family] = bootstrap_differences(
                        dataset, (decisions,), rho, contrasts, replicates, rng
                    )
                    if budget == 0.0:
                        rows[family]["positive_gain_stop"] = free_stop
                clusters = {}
                for subset, families in (("all", list(data)), ("natural", list(NATURAL))):
                    keys = rows[families[0]].keys() - {"positive_gain_stop"}
                    summary = {}
                    for name in sorted(keys.intersection(*(rows[f].keys() for f in families))):
                        summary[name] = {
                            metric: np.mean([rows[f][name][metric] for f in families])
                            for metric in ("utility", "call_rate")
                        }
                    intervals = {}
                    for hi, lo in contrasts:
                        if (hi, lo) in boots[families[0]]:
                            paired = np.mean([boots[f][(hi, lo)] for f in families], axis=0)
                            intervals[f"{hi}_minus_{lo}"] = {
                                "estimate": summary[hi]["utility"] - summary[lo]["utility"],
                                "ci95": np.quantile(paired, [0.025, 0.975]).tolist(),
                            }
                    clusters[subset] = {"policies": summary, "contrasts": intervals}
                entries[str(budget)] = {"families": rows, **clusters}
            report[fusion][str(rho)] = entries
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    repo = Path(__file__).resolve().parents[1]
    parser.add_argument("--data-dir", type=Path, default=repo / "data")
    parser.add_argument("--output", type=Path, default=repo / "results/tables/selective_verification.json")
    parser.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    result = audit(args.data_dir, args.bootstrap)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
