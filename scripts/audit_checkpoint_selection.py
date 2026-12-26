"""Compare checkpoint-summary selectors with source-question grouped folds."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

import reviewer_analyses as legacy
from audit_cave import (
    COST_RATIOS, FAMILIES, NATURAL, bootstrap_differences, fold_id,
    group_questions, json_lines, text_inputs,
)
from fusion_selection_baselines import ges as historical_ges
from theory.marginal_value import _per_model_reject, _prep


ROOT = Path(__file__).resolve().parents[1]
PENALTY = 0.1


def load_family(family):
    directory = ROOT / "data/raw_cascade_runs" / legacy.FAM[family]
    frame = pd.DataFrame(row for path in sorted(directory.glob("*.jsonl"))
                         for row in json_lines(path) if row["n_gates"] == 50)
    data = _prep(frame, 0.5)
    questions = []
    labels = []
    columns = []
    for is_error, key in ((True, "Ce"), (False, "Cf")):
        found = _per_model_reject(frame, 0.5, is_error)
        items = sorted(set().union(*(found.get(model, {}) for model in data["models"])))
        questions.extend(item.rsplit("#", 1)[0] for item in items)
        labels.extend([int(is_error)] * len(items))
        columns.append(np.column_stack([data[key][model] for model in data["models"]]))
    if family in NATURAL:
        cache = text_inputs(ROOT / "data", family, questions)
        groups = group_questions(questions, cache)
    else:
        groups = np.asarray(questions)
    return data, np.asarray(labels), np.vstack(columns), groups


def objective(e, f, names, rho):
    c, false_alarm = legacy.cascade(names, e, f)
    return c - rho * false_alarm


def greedy(e, f, cost, rho, penalty=0.0, cap=np.inf):
    selection = []
    price = 0.0
    while len(selection) < len(cost):
        available = [m for m in cost if m not in selection and price + cost[m] <= cap + 1e-12]
        if not available:
            break
        best = max(available, key=lambda m: objective(e, f, selection + [m], rho) - penalty * cost[m])
        proposed = objective(e, f, selection + [best], rho) - penalty * (price + cost[best])
        if selection and proposed <= objective(e, f, selection, rho) - penalty * price + 1e-9:
            break
        selection.append(best)
        price += cost[best]
    return selection


def exhaustive(e, f, cost, rho, cap):
    return max(
        (list(subset) for n in range(1, len(cost) + 1) for subset in combinations(cost, n)
         if sum(cost[m] for m in subset) <= cap + 1e-12),
        key=lambda names: (objective(e, f, names, rho), -sum(cost[m] for m in names)),
    )


def replay(loaded, rho):
    original, y, x, groups = loaded
    models = original["models"]
    cost = original["cost"]
    indices = {m: i for i, m in enumerate(models)}
    folds = np.array([fold_id(group) for group in groups])
    policies = ("cmv", "ges", "ges_cost_penalty", "ges_under_cap", "exhaustive_under_cap")
    predicted = {name: np.zeros(len(y), dtype=bool) for name in policies}
    proxy = {name: np.zeros(len(y)) for name in policies}
    equal = np.zeros(len(y), dtype=bool)
    for fold in np.unique(folds):
        test = folds == fold
        train = ~test
        e = {m: x[train & (y == 1), j] for m, j in indices.items()}
        f = {m: x[train & (y == 0), j] for m, j in indices.items()}
        cmv = legacy.greedy_normalized(e, f, cost, w_f=rho, lam=PENALTY, gate=True)
        cap = sum(cost[m] for m in cmv)
        choices = {
            "cmv": cmv,
            "ges": historical_ges(e, f, rho),
            "ges_cost_penalty": greedy(e, f, cost, rho, penalty=PENALTY),
            "ges_under_cap": greedy(e, f, cost, rho, cap=cap),
            "exhaustive_under_cap": exhaustive(e, f, cost, rho, cap),
        }
        equal[test] = choices["ges_cost_penalty"] == cmv
        for name, selected in choices.items():
            predicted[name][test] = x[test][:, [indices[m] for m in selected]].any(axis=1)
            proxy[name][test] = sum(cost[m] for m in selected)
    return y, groups, predicted, proxy, equal


def main():
    rng = np.random.default_rng(20261214)
    data = {family: load_family(family) for family in FAMILIES}
    output = {}
    for rho in COST_RATIOS:
        family_rows, distributions = {}, {}
        for family, loaded in data.items():
            y, groups, predictions, proxy, equal = replay(loaded, rho)
            family_rows[family] = {
                name: {"utility": pred[y == 1].mean() - rho * pred[y == 0].mean(),
                       "proxy": proxy[name].mean()}
                for name, pred in predictions.items()
            }
            family_rows[family]["same_selection_fraction"] = equal.mean()
            distributions[family] = bootstrap_differences(
                (y, None, None, None, groups, None, None), (predictions,), rho,
                [("cmv", name) for name in predictions if name != "cmv"], 5000, rng
            )
        summary = {}
        for contrast in distributions[next(iter(data))]:
            boot = np.mean([distribution[contrast] for distribution in distributions.values()], axis=0)
            better, worse = contrast
            difference = np.mean([row[better]["utility"] - row[worse]["utility"] for row in family_rows.values()])
            summary[f"{better}_minus_{worse}"] = {
                "estimate": difference, "ci95": np.quantile(boot, [0.025, 0.975]).tolist()
            }
        output[str(rho)] = {"families": family_rows, "contrasts": summary}
    (ROOT / "results/tables/checkpoint_selection_audit.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
