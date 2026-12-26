"""Compare global acquisition with one-step policies under shared calibration constraints."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from evaluate_adaptive_verifier_panels import ACCEPT, REJECT, HistoryProgram
from evaluate_quality_constrained_latency import MARGIN, MAX_CALLS, NAMES, choose, measures, options
from evaluate_rcmv import FAMILIES, NATURAL, POOL, load, weights


RATIOS = (.125, .25, .5, .75, 1., 1.5, 2., 4., 8.)
PRICES = (0., .005, .015, .04, .10, .25, .60, 1.60)
BASELINE = "static"
NAMES_OUT = (BASELINE, "one_step_voi", "one_step_or", "joint", "product",
             "joint_support_5", "joint_support_10", "joint_class_average_time")


def one_step_menu(program, y, votes, seconds, rule):
    """Use empirical joint outcomes in both local rules; stop when the net gain is nonpositive."""
    mask = program.compatible(votes)
    count = mask.sum(axis=0)
    errors, clean = (mask[y == label].mean(axis=0) for label in (1, 0))
    mass = count / len(y)
    cost = mask.T @ seconds / len(y)
    acquired = np.array([len(h) > 0 for h in program.states])
    majority = np.array([2 * sum(z for _, z in h) > len(h) for h in program.states])
    or_decision = np.array([any(z for _, z in h) for h in program.states])
    actions = np.flatnonzero(program.action_types >= 0)
    parents = program.parents[actions]
    models = program.action_types[actions]
    children = np.array([program.edges[j] for j in actions])
    policies = {}
    for ratio in RATIOS:
        reject = (errors > ratio * clean) if rule == "voi" else or_decision.copy()
        reject[count == 0] = majority[count == 0]
        losses = np.where(reject, ratio * clean, errors)
        gain = losses[parents] - losses[children].sum(axis=1)
        for price in PRICES:
            score = gain - price * cost[parents, models]
            decision = np.where(reject, REJECT, ACCEPT)
            best = np.zeros(len(program.states))
            for parent, model, value in zip(parents, models, score):
                if acquired[parent] and count[parent] and value > best[parent] + 1e-12:
                    decision[parent], best[parent] = model, value
            for anchor in range(votes.shape[1]):
                decision[0] = anchor
                policies.setdefault(decision.tobytes(), decision.copy())
    return list(policies.values())


def replay_local(program, menu, votes, seconds):
    """Execute all deterministic policies in parallel over items and menu entries."""
    transitions = np.full((len(program.states), votes.shape[1], 2), -1)
    for edge, children in program.edges.items():
        parent, model = program.actions[edge]
        transitions[parent, model] = children
    actions = np.stack(menu)
    states = np.zeros((len(votes), len(menu)), dtype=int)
    out = np.zeros((3, *states.shape))
    active = np.ones_like(states, dtype=bool)
    for _ in range(MAX_CALLS + 1):
        rows, columns = np.nonzero(active)
        choices = actions[columns, states[rows, columns]]
        terminal = choices < 0
        out[0, rows[terminal], columns[terminal]] = choices[terminal] == REJECT
        active[rows[terminal], columns[terminal]] = False
        i, j, model = rows[~terminal], columns[~terminal], choices[~terminal]
        out[1, i, j] += 1
        out[2, i, j] += seconds[i, model]
        states[i, j] = transitions[states[i, j], model, votes[i, model]]
    if active.any():
        raise ArithmeticError("A local acquisition policy failed to terminate")
    return out


def quality_rows(reject, y, target, guards):
    rows = [-reject[y == 1].mean(axis=0), reject[y == 0].mean(axis=0)]
    limits = [-target[0], target[1]]
    for subset, reference, slack in guards:
        errors, clean = subset & (y == 1), subset & (y == 0)
        rows.extend((-reject[errors].mean(axis=0), reject[clean].mean(axis=0)))
        limits.extend((-reference[errors].mean() + MARGIN / 2, reference[clean].mean() + slack))
    return np.array(rows), np.array(limits)


def choose_local(program, rule, y, votes, seconds, train, target, guards, static):
    menu = one_step_menu(program, y[train], votes[train], seconds[train], rule)
    outputs = np.concatenate([replay_local(program, menu, votes, seconds), static[:, :, None]], axis=2)
    rows, limits = quality_rows(outputs[0, train], y[train], target, guards)
    result = linprog(outputs[2, train].mean(axis=0), A_ub=rows, b_ub=limits,
                     A_eq=np.ones((1, len(menu) + 1)), b_eq=[1], bounds=(0, 1), method="highs")
    if not result.success or np.any(rows @ result.x > limits + 1e-7):
        raise ArithmeticError("Local acquisition mixture violated its calibration constraints")
    return outputs[:, ~train] @ result.x, float(result.x[-1]), len(menu)


def new_diagnostic():
    return dict(items=0, errors=0, clean=0, unseen=0., fallback=0., error_fallback=0.,
                clean_fallback=0., error_fallback_reject=0., clean_fallback_reject=0.,
                static_substitution_folds=0)


def summarize_diagnostics(d):
    ratio = lambda n, k: d[n] / d[k] if d[k] else None
    return dict(d, unseen_rate=ratio("unseen", "items"), fallback_rate=ratio("fallback", "items"),
                fallback_catch=ratio("error_fallback_reject", "error_fallback"),
                fallback_fa=ratio("clean_fallback_reject", "clean_fallback"))


def evaluate(root, draws, include_map=False):
    if include_map:
        from evaluate_panel_review_sensitivities import choose_panel, map_options

    names = (*NAMES_OUT, "full_map_mix") if include_map else NAMES_OUT
    program = HistoryProgram(len(POOL), MAX_CALLS)
    rng = np.random.default_rng(20261214)
    metrics, fold_results = {}, {}
    fallback_stats = {name: new_diagnostic() for name in NAMES_OUT[3:]}
    for family in FAMILIES:
        y, votes, seconds, groups, folds = load(root, family)
        held = np.zeros((3, len(y), len(names)))
        fold_results[family] = []
        for fold in np.unique(folds):
            train = folds != fold
            y_train = y[train]
            specs, reference, candidates = options(votes, seconds, train)
            prepared = candidates @ choose(candidates, y, train, specs, reference)
            static = prepared[:, :, NAMES.index("catch_priority_mixture")]
            target = (float(max(prepared[0, train & (y == 1), NAMES.index(baseline)].mean()
                                for baseline in ("reference", "constrained_fixed"))),
                      float(prepared[0, train & (y == 0), 0].mean()))
            inner_folds = folds[train]
            guards = [(inner_folds == inner, static[0, train], MARGIN / 2) for inner in np.unique(inner_folds)]
            held[:, ~train, 0] = static[:, ~train]
            notes = {"fold": int(fold), "target": target}
            for index, rule in enumerate(("voi", "or"), 1):
                out, static_weight, size = choose_local(program, rule, y, votes, seconds, train, target, guards, static)
                held[:, ~train, index] = out
                notes[NAMES_OUT[index]] = dict(static_weight=static_weight, candidate_policies=size)
            for index, name in enumerate(NAMES_OUT[3:], 3):
                independent = name == "product"
                min_support = {"joint_support_5": 5, "joint_support_10": 10}.get(name, 1)
                stats = fallback_stats[name]
                support_count = program.compatible(votes[train]).sum(axis=0)
                policy = program.fit(y_train, votes[train], seconds[train], target, independent, guards,
                                     empirical_constraints=True, min_support=min_support,
                                     allow_infeasible=True,
                                     class_average_time=name == "joint_class_average_time")
                y_test = y[~train]
                stats["items"] += len(y_test)
                stats["errors"] += int(y_test.sum())
                stats["clean"] += int((y_test == 0).sum())
                if policy is None:
                    stats["static_substitution_folds"] += 1
                    held[:, ~train, index] = static[:, ~train]
                    notes[name] = dict(static_substitution=True)
                    continue
                detail = {}
                out, fallback = program.replay(policy, votes[~train], seconds[~train],
                                               support_count=support_count, min_support=min_support,
                                               diagnostics=detail)
                train_out, _ = program.replay(policy, votes[train], seconds[train])
                rows, limits = quality_rows(train_out[0], y_train, target, guards)
                if np.any(rows > limits + 1e-7):
                    raise ArithmeticError("Global policy violated the shared calibration constraints")
                stats["unseen"] += float(detail["unseen"].sum())
                stats["fallback"] += float(fallback.sum())
                for label, key in ((1, "error"), (0, "clean")):
                    stats[key + "_fallback"] += float(fallback[y_test == label].sum())
                    stats[key + "_fallback_reject"] += float(detail["fallback_reject"][y_test == label].sum())
                held[:, ~train, index] = out
                notes[name] = dict(train_time=float(train_out[2].mean()), mean_fallback=float(fallback.mean()))
            if include_map:
                _, full = map_options(votes, seconds, y, train)
                menu = np.concatenate((candidates[:, :, reference, None], full), axis=-1)
                _, map_mix, _ = choose_panel(menu, y, train, 0)
                held[:, ~train, -1] = map_mix[:, ~train]
                rows, limits = quality_rows(map_mix[0, train], y_train, target, guards)
                notes["map_meets_portfolio_constraints"] = bool(np.all(rows <= limits + 1e-7))
            fold_results[family].append(notes)
        metrics[family] = measures(y, held, np.vstack([np.ones(len(y)), weights(groups, draws, rng)]))

    keys = ("catch", "false_alarm", "balanced_accuracy", "mean_calls", "summed_logged_seconds")
    result = {}
    for scope, families in (("all", FAMILIES), ("natural", NATURAL)):
        macro = np.mean([metrics[f] for f in families], axis=0)
        comparisons = {}
        for index, name in enumerate(names[1:], 1):
            baselines = (BASELINE, "one_step_voi", "one_step_or", "product")
            if name == "full_map_mix":
                baselines = (BASELINE, "joint")
            for other in baselines:
                j = names.index(other)
                if j == index:
                    continue
                diff = np.column_stack([macro[:, index] - macro[:, j],
                                        1 - macro[:, index, -1] / macro[:, j, -1]])
                records = {key: dict(value=float(diff[0, k]), ci95=np.quantile(diff[1:, k], [.025,.975]).tolist())
                           for k, key in enumerate((*keys, "relative_time_saved"))}
                records["passes"] = records["catch"]["ci95"][0] >= -MARGIN and records["false_alarm"]["ci95"][1] <= MARGIN
                comparisons[name + "_vs_" + other] = records
        result[scope] = dict(macro={name: dict(zip(keys, macro[0, i].tolist())) for i, name in enumerate(names)},
                             comparisons=comparisons)
        if include_map:
            index = names.index("full_map_mix")
            result[scope]["map_bootstrap_sd"] = dict(zip(keys, macro[1:, index].std(axis=0, ddof=1).tolist()))
    return dict(result, diagnostics={name: summarize_diagnostics(d) for name, d in fallback_stats.items()},
                folds=fold_results, bootstrap_draws=draws)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=root / "data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--include-map", action="store_true", help="Pair the exhaustive MAP mixture with SeqVSS.")
    parser.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args()
    if args.bootstrap < (2 if args.include_map else 1):
        parser.error("--bootstrap must be at least 2 with --include-map and positive otherwise")
    result = evaluate(args.data_dir, args.bootstrap, include_map=args.include_map)
    default_name = "adaptive_map_comparison.json" if args.include_map else "adaptive_acquisition_controls.json"
    output = args.output or root / "results/tables" / default_name
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
