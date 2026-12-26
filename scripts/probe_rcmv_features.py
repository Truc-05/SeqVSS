"""Test whether observable answer shape predicts the benefit of a second verifier."""

import argparse
import json
from itertools import product
from pathlib import Path
import re

import numpy as np

from audit_cave import FAMILIES, NATURAL, bootstrap_differences, design, json_lines, text_inputs, utility
from audit_selective_verification import tied_quota
from evaluate_rcmv import INDEX, POLICIES, POOL, STOP, load, oracle, potential, terminal

RHOS = (.5, 1., 2.)
QUOTA = .50
CONTRASTS = (("direct_text", "direct_history"), ("direct_text", "static_accept_first"),
             ("direct_history", "static_accept_first"), ("oracle", "stop"))


def load_features(root, family, y):
    path, = (root / "raw_cascade_runs" / f"{FAMILIES[family]}__ctx_truncate").glob(
        "*__cross_family_3__cross_family_3.jsonl")
    questions = [r["item_id"].rsplit("#", 1)[0] for r in json_lines(path)]
    cache = text_inputs(root, family, questions)
    assert all(cache[q][2] == label for q, label in zip(questions, y))
    return np.array([
        np.log1p([len(question.split()), len(re.findall(r"\w+|[^\w\s]", answer)),
                  len(answer.splitlines()), len(re.findall(r"\d+", answer))])
        for question, answer, _ in (cache[q] for q in questions)
    ])


def estimate(history, text, y, train, gain):
    h = 2*history-1
    base = np.column_stack([np.ones(len(h)), h])
    z = design(text, train)
    feature_sets = (base, np.column_stack([base, z, z*h[:, None]]))
    w = .5*train.sum()/np.bincount(y[train], minlength=2)[y[train]]
    estimates = []
    for features in feature_sets:
        m = features[train]
        penalty = np.diag([1e-5]+[10.]*(m.shape[1]-1))
        coefficients = np.linalg.solve((m*w[:, None]).T @ m + penalty, (m*w[:, None]).T @ gain)
        estimates.append(features @ coefficients)
    return estimates


def replay(data, text, rho, fusion):
    y, x, latency, _, folds = data
    history = x[:, 0]
    static_indices = [INDEX[0, b, b] for b in range(1, len(POOL))]
    keep = [INDEX[0, STOP, STOP], *static_indices]
    # The constrained oracle starts with the same observed Qwen verdict.
    oracle_indices = [i for i, policy in enumerate(POLICIES) if policy[0] == 0]
    risk_upper, error_sizes = [], []
    infeasible_folds = 0
    outcomes = {name: np.zeros(len(y)) for name in
                ("stop", "static_accept_first", "direct_history", "direct_text", "oracle")}
    allocations = {name: np.zeros(len(y)) for name in outcomes}
    for fold in np.unique(folds):
        test = folds == fold
        train = ~test
        learn = np.zeros((train.sum(), len(keep)))
        for inner in np.unique(folds[train]):
            val = folds[train] == inner
            rule = terminal(y, x, train & (folds != inner), rho, fusion)
            learn[val] = potential(x[train][val], latency[train][val], rule)[0][:, keep]
        rule = terminal(y, x, train, rho, fusion)
        possible = potential(x[test], latency[test], rule)
        predictions = possible[0][:, keep]
        stop = predictions[:, 0]
        observed = predictions[:, 1:]-stop[:, None]
        training_gain = (learn[:, 1:]-learn[:, :1])*np.where(y[train, None], 1, -rho)
        best_static = int(np.argmax(utility(y[train], learn[:, 1:], rho)))
        priority = np.where(history[test] == 0, 1., 0.)
        outcomes["stop"][test] = stop
        allocations["static_accept_first"][test] = tied_quota(priority, QUOTA)
        outcomes["static_accept_first"][test] = (
            stop + allocations["static_accept_first"][test]*observed[:, best_static]
        )
        for name, score in zip(("direct_history", "direct_text"),
                               estimate(history, text, y, train, training_gain)):
            score = score[test]
            if fusion == "or":
                score[history[test] == 1] = -np.inf
            best = score.argmax(axis=1)
            rows = np.arange(len(best))
            # Quota assignments count as calls even when the terminal rule is invariant.
            allocations[name][test] = tied_quota(score[rows, best], QUOTA)
            outcomes[name][test] = stop + allocations[name][test]*observed[rows, best]
        gain = observed*np.where(y[test, None], 1, -rho)
        best = gain.argmax(axis=1)
        rows = np.arange(len(best))
        gains = gain[rows, best]
        # Rank by each available decision's contribution to class-normalized utility.
        weighted = gains/np.bincount(y[test], minlength=2)[y[test]]
        allocations["oracle"][test] = np.where(gains > 0, tied_quota(weighted, QUOTA), 0)
        outcomes["oracle"][test] = stop + allocations["oracle"][test]*observed[rows, best]
        if rho == 1:
            bound = oracle(y[test], possible[:, :, oracle_indices], .20, 1.50)
            if bound is None:
                infeasible_folds += 1
            else:
                risk_upper.append(bound)
                error_sizes.append(y[test].sum())
    calls = {name: float(1+allocation.mean()) for name, allocation in allocations.items()}
    for name in ("static_accept_first", "direct_history", "direct_text"):
        if not np.isclose(calls[name], 1+QUOTA):
            raise ArithmeticError("Second-call quota mismatch")
    return outcomes, calls, {
        "catch_on_feasible_folds": float(np.average(risk_upper, weights=error_sizes)) if error_sizes else None,
        "infeasible_folds": infeasible_folds,
    } if rho == 1 else None


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results/tables/rcmv_predictability.json")
    args = parser.parse_args()
    rng = np.random.default_rng(20261214)
    datasets = {f: load(args.data_dir, f) for f in NATURAL}
    features = {f: load_features(args.data_dir, f, d[0]) for f, d in datasets.items()}
    report = {}
    for fusion, rho in product(("or", "bayes"), RHOS):
        entry = report[f"{fusion}:{rho}"] = {}
        boot_by_family = {}
        for family, (y, x, latency, groups, folds) in datasets.items():
            outcomes, calls, risk_oracle = replay(datasets[family], features[family], rho, fusion)
            boot = bootstrap_differences((y, None, None, None, groups, None, None), (outcomes,),
                                         rho, CONTRASTS, 5000, rng)
            entry[family] = {
                "utility": {name: float(utility(y, d, rho)) for name, d in outcomes.items()},
                "mean_calls": calls,
                "qwen_anchored_oracle_at_0.20_fa_cap": risk_oracle,
            }
            boot_by_family[family] = boot
        families = list(datasets)
        summary = entry["macro"] = {}
        summary["utility"] = {name: float(np.mean([entry[f]["utility"][name] for f in families]))
                              for name in entry[families[0]]["utility"]}
        summary["contrasts"] = {
            f"{a}_minus_{b}": {
                "difference": summary["utility"][a]-summary["utility"][b],
                "ci95": np.quantile(np.mean([boot_by_family[f][a,b] for f in families], axis=0), [.025,.975]).tolist()
            } for a, b in CONTRASTS
        }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
