"""Paired MAST replay of changing verifier, redistributing context, or both."""

import argparse
from collections import Counter
from pathlib import Path
import json

import numpy as np
from scipy.optimize import linprog

from audit_cave import fold_id, json_lines
from audit_selective_verification import tied_quota


MODES = ("3.1", "3.2")
RATIOS = (.25, .5, 1., 2.)
CALL_CAP = .50
RISK_CAP = .20
LATENCY_PRICE = .10  # Exploratory utility penalty per logged second.
ARMS = ("qwen_truncate", "qwen_evidence", "mistral_truncate", "mistral_evidence")
ACTIONS = ("repeat", "restore", "switch", "restore_and_switch")
ESTIMANDS = {
    "restore_qwen": np.array([-1, 1, 0, 0]),
    "switch_truncate": np.array([-1, 0, 1, 0]),
    "restore_mistral": np.array([0, 0, -1, 1]),
    "switch_evidence": np.array([0, -1, 0, 1]),
    "restore_and_switch": np.array([-1, 0, 0, 1]),
    "interaction": np.array([1, -1, -1, 1]),
}


def read(root, mode, context, scenario, model):
    folder = root / f"mast__{mode.replace('.', '_')}__ctx_{context}"
    path, = folder.glob(f"*__{scenario}__{scenario}.jsonl")
    rows, ambiguous = {}, set()
    for row in json_lines(path):
        key = row["item_id"]
        if key in rows:
            ambiguous.add(key)
            continue
        gates = {}
        for gate in row["gates"]:
            if gate["verifier_id"] != model:
                continue
            seed, index = gate["seed"], gate["gate_index"]
            if seed in gates or type(gate["accepted"]) is not bool or not np.isfinite(gate["latency_seconds"]):
                raise ValueError(f"{path}: invalid gate for {key} at {index}")
            gates[seed] = (index, int(not gate["accepted"]), gate["latency_seconds"])
        rows[key] = int(row["ground_truth_is_error"]), gates
    return rows, ambiguous


def load(root, modes, mistral_arm, min_common_gates=1):
    ids, modes_used, labels, votes, seconds, repeat_votes, repeat_seconds = [], [], [], [], [], [], []
    coverage = {}
    for mode in modes:
        specs = [("truncate", "same_model", "qwen7b"), ("evidence", "same_model", "qwen7b")]
        if len(modes) > 1:
            specs += [("truncate", "cross_family_3", "mistral7b"),
                      ("evidence", mistral_arm, "mistral7b")]
        sources = [read(root, mode, *spec) for spec in specs]
        ambiguous = set.union(*(d for _, d in sources))
        sets = [set(rows) for rows, _ in sources]
        common = set.intersection(*sets)-ambiguous
        coverage[mode] = {"trace_mode_items": len(common), "ambiguous_ids_dropped": len(ambiguous),
                          "unpaired_ids": len(set.union(*sets)-set.intersection(*sets))}
        pairs = []
        for key in sorted(common):
            found = [rows[key] for rows, _ in sources]
            if len({y for y, _ in found}) != 1:
                raise ValueError(f"{mode}: inconsistent labels for {key}")
            matched = set.intersection(*(set(gates) for _, gates in found))
            anchor = found[0][1]
            indices = {gate[0]: gate for gate in anchor.values()}
            usable = [seed for seed in sorted(matched) if anchor[seed][0]+1 in indices]
            if len(usable) < min_common_gates:
                raise ValueError(f"{mode}: incomplete matched gates for {key}")
            if any(len({gates[seed][0] for _, gates in found}) != 1 for seed in usable):
                raise ValueError(f"{mode}: inconsistent gate index for {key}")
            pairs.append(len(usable))
            ids.append(key)
            modes_used.append(mode)
            labels.append(found[0][0])
            votes.append([[gates[seed][1] for _, gates in found] for seed in usable])
            seconds.append([[gates[seed][2] for _, gates in found] for seed in usable])
            repeat_votes.append([indices[anchor[s][0]+1][1] for s in usable])
            repeat_seconds.append([indices[anchor[s][0]+1][2] for s in usable])
        coverage[mode]["seed_blocks_per_trace"] = dict(Counter(pairs))
    if len({len(v) for v in votes}) != 1:
        raise ValueError("Replay requires rectangular trace-by-seed coverage")
    return (np.array(ids), np.array(modes_used), np.array(labels), np.array(votes),
            np.array(seconds), np.array(repeat_votes), np.array(repeat_seconds), coverage)


def class_means(trace_value, truth, mode, w):
    """Use the same trace-cluster draws for both modes, including shared traces."""
    caught, fa = [], []
    for label in np.unique(mode):
        positive, clean = (mode == label) & (truth == 1), (mode == label) & (truth == 0)
        wp, wc = w[:, positive], w[:, clean]
        caught.append(wp @ trace_value[positive] / wp.sum(axis=1, keepdims=True))
        fa.append(wc @ trace_value[clean] / wc.sum(axis=1, keepdims=True))
    return np.mean(caught, axis=0), np.mean(fa, axis=0)


def clustered_weights(ids, draws):
    rng = np.random.default_rng(20261214)
    _, groups = np.unique(ids, return_inverse=True)
    n = groups.max()+1
    weight = rng.multinomial(n, np.full(n, 1/n), size=draws)[:, groups]
    return np.vstack([np.ones(len(ids)), weight]).astype(float)


def effect(vote, truth, mode, weights, names, ratios):
    catch, fa = class_means(vote, truth, mode, weights)
    return {
        name: {
            "catch": float(catch[0, index]), "false_alarm": float(fa[0, index]),
            "utility": {str(rho): interval(catch[:, index]-rho*fa[:, index]) for rho in ratios},
        } for index, name in enumerate(names)
    }


def interval(values):
    return {"value": float(values[0]), "ci95": np.quantile(values[1:], [.025, .975]).tolist()}


def fit_gain(x, y, train, target, modes):
    """Predict realized rescue minus harm from inference-visible run metadata."""
    sublabels = modes[train]
    weight = np.zeros(train.sum())
    for m in set(sublabels):
        for outcome in (0, 1):
            mask = (sublabels == m) & (y[train] == outcome)
            if mask.any():
                weight[mask] = train.sum()/(2*len(set(sublabels))*mask.sum())
    plain = np.broadcast_to(np.average(target[train], axis=0, weights=weight), target.shape)
    matrix = np.column_stack([np.ones(len(y)), x])
    m = matrix[train]
    penalty = np.diag([1e-5]+[20.]*(m.shape[1]-1))
    coef = np.linalg.solve((m*weight[:, None]).T @ m + penalty, (m*weight[:, None]).T @ target[train])
    learned = matrix @ coef
    return plain, learned


def choose_mixture(calibration, y, eligible, scores, gain):
    """Calibrate on one mode using the shared call quota and FA ceiling."""
    quota = min(CALL_CAP, eligible[calibration].mean())
    uniform = tied_quota(eligible[calibration].astype(int), quota)
    ranking = np.where(eligible[calibration], scores.max(axis=1), -np.inf)
    route = tied_quota(ranking, quota)*gain[calibration, scores.argmax(axis=1)]
    decisions = np.column_stack([
        1-eligible[calibration], (1-eligible[calibration])[:, None]+uniform[:, None]*gain[calibration],
        1-eligible[calibration]+route,
    ])
    catch = decisions[y[calibration] == 1].mean(axis=0)
    fa = decisions[y[calibration] == 0].mean(axis=0)
    mixtures = []
    for choices in (np.arange(5), np.arange(6)):
        result = linprog(-catch[choices], A_ub=[fa[choices]], b_ub=[RISK_CAP],
                         A_eq=np.ones((1, len(choices))), b_eq=[1], bounds=(0, 1), method="highs")
        mix = np.zeros(decisions.shape[1])
        # An OR policy cannot reverse an anchor rejection when calibration is infeasible.
        if result.status == 2:
            mix[0] = 1
        elif not result.success:
            raise RuntimeError(result.message)
        else:
            mix[choices] = result.x
        mixtures.append(mix)
    return mixtures


def replay(data, rho, held_by):
    ids, modes, y, votes, seconds, repeated, repeated_seconds, _ = data
    n, k, _ = votes.shape
    y_flat = np.repeat(y,k)
    mode_flat = np.repeat(modes,k)
    past = votes[:, :, 0].ravel()
    candidates = np.column_stack((repeated.ravel(), votes[:, :, 1:].reshape(n*k, 3)))
    incremental_cost = np.column_stack((repeated_seconds.ravel(), seconds[:, :, 1:].reshape(n*k, 3)))
    gain = (1-past[:, None])*candidates
    eligible = past == 0
    label_reward = np.where(y_flat, 1, -rho)[:, None]*gain
    # These are system and benchmark names available in the trace task brief.
    metadata = [tuple(i.split("|")[:2]) for i in ids]
    features = np.column_stack([np.repeat(np.array([pair[j] == value for pair in metadata]), k)
                                for j in (0, 1)
                                for value in sorted({pair[j] for pair in metadata})])
    folds = np.repeat([fold_id(i) if held_by == "trace" else metadata[j][0]
                       for j, i in enumerate(ids)], k)
    methods = (*ACTIONS, "ges_all_actions", "static_all_actions", "routed", "oracle", "stop",
               "risk_static", "risk_routed")
    results = {name: np.zeros((n*k, 3)) for name in methods}
    for values in results.values():
        values[:, 0] = past
        values[:, 1] = 1
        values[:, 2] = seconds[:, :, 0].ravel()
    for f in np.unique(folds):
        learn = folds != f
        global_mean, estimated = fit_gain(features, y_flat, learn, label_reward, mode_flat)
        global_latency, _ = fit_gain(features, y_flat, learn, incremental_cost, mode_flat)
        inner_folds = np.repeat([fold_id(trace) for trace in ids], k)
        inner_scores = np.zeros_like(label_reward)
        for inner in np.unique(inner_folds[learn]):
            validation = learn & (inner_folds == inner)
            _, predict = fit_gain(features, y_flat, learn & ~validation, label_reward, mode_flat)
            inner_scores[validation] = predict[validation]
        for m in MODES:
            held = (folds == f) & (mode_flat == m)
            if not held.any():
                continue
            mean, lat_mean = global_mean, global_latency
            mode_learn = learn & (mode_flat == m)
            if len(np.unique(y_flat[mode_learn])) == 2:
                mean, _ = fit_gain(features, y_flat, mode_learn, label_reward, mode_flat)
                lat_mean, _ = fit_gain(features, y_flat, mode_learn, incremental_cost, mode_flat)
            rows = np.flatnonzero(held)
            quota = min(CALL_CAP, eligible[held].mean())
            uniform = tied_quota(eligible[held].astype(int), quota)
            greedy = int(np.argmax((mean-LATENCY_PRICE*lat_mean)[rows[0]]))
            best_fixed = int(np.argmax(mean[rows[0]]))
            action = np.argmax(estimated[held], axis=1)
            ranking = np.where(eligible[held], estimated[rows, action], -np.inf)
            # Comparisons at the exact expected second-call quota within each split and mode.
            policies = {n: (i, uniform) for i, n in enumerate(ACTIONS)}
            policies["ges_all_actions"] = greedy, uniform
            policies["static_all_actions"] = best_fixed, uniform
            policies["routed"] = action, tied_quota(ranking, quota)
            counts = np.bincount(y_flat[held], minlength=2)
            oracle_score = label_reward[held]/counts[y_flat[held], None]
            oracle_action = oracle_score.argmax(axis=1)
            oracle_best = oracle_score[np.arange(len(rows)), oracle_action]
            policies["oracle"] = oracle_action, tied_quota(oracle_best, quota)*(oracle_best > 0)
            for name, (selected, prob) in policies.items():
                results[name][rows, 0] += prob*gain[rows, selected]
                results[name][rows, 1] += prob
                results[name][rows, 2] += prob*incremental_cost[rows, selected]
            calibration = mode_learn if len(np.unique(y_flat[mode_learn])) == 2 else learn
            risk_mixtures = choose_mixture(calibration, y_flat, eligible, inner_scores[calibration], gain)
            candidates = np.stack([results[name][rows] for name in ("stop", *ACTIONS, "routed")], axis=1)
            for name, mix in zip(("risk_static", "risk_routed"), risk_mixtures):
                results[name][rows] = np.einsum("k,ikj->ij", mix, candidates)
    return methods, np.stack([results[m].reshape(n,k,3).mean(axis=1) for m in methods], axis=1)


def residual_patterns(votes, repeated, y, mode, weights):
    """Summarize seed-level actions after an anchor accept, clustering by trace."""
    accepted = votes[:, :, 0] == 0
    restore, switch = votes[:, :, 1] == 1, votes[:, :, 2] == 1
    counts = {
        "restore_only_vs_switch": accepted & restore & ~switch,
        "switch_only_vs_restore": accepted & switch & ~restore,
        "both_single_changes": accepted & switch & restore,
        "neither_single_change": accepted & ~switch & ~restore,
        "restore_only_vs_switch_and_repeat": accepted & restore & ~switch & (repeated == 0),
        "switch_only_vs_restore_and_repeat": accepted & switch & ~restore & (repeated == 0),
    }
    report = {}
    for family in np.unique(mode):
        report[family] = {}
        for cls, label in [(1, "missed_errors"), (0, "accepted_clean")]:
            selected = (mode == family) & (y == cls)
            denominator = weights[:, selected] @ accepted[selected].sum(axis=1)
            if (denominator <= 0).any():
                raise ValueError("No anchor accepts in a trace-bootstrap sample")
            report[family][label] = {
                "accepted_seed_blocks": int(denominator[0]),
                **{name: {"seed_blocks": int(values[selected].sum()),
                          "conditional_rate": interval((weights[:, selected] @ values[selected].sum(axis=1))/denominator)}
                   for name, values in counts.items()},
            }
    return report


def main():
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=repo/"data/raw_cascade_runs")
    parser.add_argument("--output", type=Path, default=repo/"results/tables/context_or_verifier.json")
    parser.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args()
    results = {"risk_ceiling": RISK_CAP, "additional_call_cap": CALL_CAP, "bootstrap_draws": args.bootstrap}
    for label, source in (("primary", "same_model_mistral"), ("pool_sensitivity", "diverse_matched"),
                          ("mast_3.3_context_only", "same_model_mistral")):
        data = load(args.raw, ("3.3",) if label.endswith("only") else MODES, source)
        ids, modes, y, votes, _, repeated, _, coverage = data
        weights = clustered_weights(ids, args.bootstrap)
        means = votes.mean(axis=1)
        contrasts = ESTIMANDS if votes.shape[-1] == 4 else {"restore_qwen": np.array([-1, 1])}
        row = results[label] = {"coverage": coverage, "trace_clusters": len(set(ids)),
                                "arms": effect(means, y, modes, weights, ARMS[:votes.shape[-1]], RATIOS),
                                "contrasts": effect(means @ np.column_stack(list(contrasts.values())),
                                                    y, modes, weights, list(contrasts), RATIOS)}
        row["by_mode"] = {
            m: effect(means[modes == m], y[modes == m], modes[modes == m], weights[:, modes == m],
                      ARMS[:votes.shape[-1]], RATIOS) for m in set(modes)
        }
        if votes.shape[-1] != 4:
            continue
        row["residual_patterns"] = residual_patterns(votes, repeated, y, modes, weights)
        row["policies"] = {}
        for split in ("trace", "system"):
            row["policies"][split] = {}
            for rho in RATIOS:
                names, decisions = replay(data, rho, split)
                catch, fa = class_means(decisions[:, :, 0], y, modes, weights)
                row["policies"][split][str(rho)] = {
                    "metrics": {name: {"catch": float(catch[0, i]), "false_alarm": float(fa[0, i]),
                                      "average_calls": float(decisions[:, i, 1].mean()),
                                      "summed_logged_seconds": float(decisions[:, i, 2].mean()),
                                      "observed_macro_fa_under_ceiling": bool(fa[0, i] <= RISK_CAP),
                                      "utility": float(catch[0, i]-rho*fa[0, i])}
                                for i, name in enumerate(names)},
                    "routing_minus_baseline": {
                        baseline: interval((catch[:, names.index("routed")]-catch[:, names.index(baseline)])-
                                           rho*(fa[:, names.index("routed")]-fa[:, names.index(baseline)]))
                        for baseline in ("ges_all_actions", "static_all_actions")
                    },
                    "risk_routed_minus_risk_static": interval(
                        catch[:, names.index("risk_routed")]-catch[:, names.index("risk_static")]-
                        rho*(fa[:, names.index("risk_routed")]-fa[:, names.index("risk_static")])
                    ),
                }
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
