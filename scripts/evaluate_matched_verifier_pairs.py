"""Compare verifier pairs on identical items, call counts and estimands."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit_cave import json_lines
from evaluate_rcmv import FAMILIES, NATURAL, load, weights

ANCHOR = "llama31"
SAME = "same_family"
CROSS = "cross_family_3"
SPECS = {
    "repeat_same_log": (SAME, ANCHOR),
    "repeat_cross_log": (CROSS, ANCHOR),
    "same_family": (SAME, "llama32_3b"),
    "cross_qwen": (CROSS, "qwen7b"),
    "cross_mistral": (CROSS, "mistral7b"),
}
METRICS = (
    "anchor_bad", "candidate_bad", "joint_bad", "phi", "added_reject", "followup_seconds",
    "reject_given_anchor_accept", "independent_added_reject", "joint_bad_covariance",
    "conditional_minus_marginal_reject",
)
RHOS = (.25, .5, 1., 2.)


def records(folder, mode):
    path, = folder.glob(f"*__{mode}__{mode}.jsonl")
    result = {}
    for row in json_lines(path):
        item = row["item_id"]
        label = row["ground_truth_is_error"]
        if item in result or type(label) is not bool:
            raise ValueError(f"Invalid unique item or label in {path}")
        calls = {}
        for gate in sorted(row["gates"], key=lambda gate: gate["gate_index"]):
            calls.setdefault(gate["verifier_id"], []).append(gate)
        result[item] = label, calls
    return result


def pairs(root, family):
    derived = root / "replay_inputs" / f"matched-{family}.npz"
    if derived.is_file():
        with np.load(derived, allow_pickle=False) as data:
            return data["labels"], data["groups"], {name: data[name] for name in SPECS}, int(data["total"])
    folder = root/"raw_cascade_runs"/f"{FAMILIES[family]}__ctx_truncate"
    runs = {mode: records(folder, mode) for mode in (SAME,CROSS)}
    labels, _, _, groups, _ = load(root, family)
    keys = list(runs[CROSS])
    if set(keys) != set(runs[SAME]) or len(keys) != len(labels):
        raise ValueError(f"Item coverage differs for {family}")
    rows, included = {name: [] for name in SPECS}, []
    for i, item in enumerate(keys):
        if any(run[item][0] != labels[i] for run in runs.values()):
            raise ValueError(f"Label alignment fails for {item}")
        selected = {}
        for name, (mode, candidate) in SPECS.items():
            model_calls = runs[mode][item][1]
            if candidate == ANCHOR:
                # Use the same anchor slots as the mixed pairs, with two later calls.
                left, right = model_calls[ANCHOR][:2], model_calls[ANCHOR][2:4]
            else:
                left, right = model_calls[ANCHOR][:2], model_calls[candidate][:2]
            if len(left) != 2 or len(right) != 2 or any(
                type(c["accepted"]) is not bool or not np.isfinite(c["latency_seconds"])
                or c["latency_seconds"] <= 0 for c in left+right
            ):
                break
            accepted_a = np.array([x["accepted"] for x in left])
            accepted_b = np.array([x["accepted"] for x in right])
            added = accepted_a & ~accepted_b
            duration = [x["latency_seconds"] for x in right]
            bad_a = accepted_a if labels[i] else ~accepted_a
            bad_b = accepted_b if labels[i] else ~accepted_b
            selected[name] = np.mean([bad_a, bad_b, bad_a & bad_b, added, accepted_a*duration], axis=1)
        if len(selected) != len(SPECS):
            continue
        included.append(i)
        for name, values in selected.items():
            rows[name].append(values)
    return labels[included], groups[included], {name: np.array(rows[name]) for name in rows}, len(keys)


def summarize(draws, matrix, label):
    n = draws.sum(axis=1, keepdims=True)
    means = np.divide(draws @ matrix, n, out=np.full((len(n),matrix.shape[1]),np.nan), where=n>0)
    a,b,joint = means[:,:3].T
    denom = np.sqrt(a*(1-a)*b*(1-b))
    phi = np.divide(joint-a*b, denom, out=np.full_like(a,np.nan), where=denom>0)
    anchor_accept = a if label == "error" else 1-a
    candidate_reject = 1-b if label == "error" else b
    conditional = np.divide(means[:,3], anchor_accept, out=np.full_like(a,np.nan), where=anchor_accept>0)
    return np.column_stack([a,b,joint,phi,means[:,3:],conditional,anchor_accept*candidate_reject,joint-a*b,
                            conditional-candidate_reject])


def interval(values):
    low, high = np.nanquantile(values[1:],[.025,.975]) if np.isfinite(values[1:]).any() else (np.nan,np.nan)
    return dict(value=float(values[0]) if np.isfinite(values[0]) else None,
                ci95=[float(low),float(high)] if np.isfinite(low) else None)


def report(root, draws):
    rng = np.random.default_rng(20261214)
    support, family_metrics = {}, {}
    for family in FAMILIES:
        labels, groups, values, total = pairs(root,family)
        support[family] = dict(error=int(labels.sum()), clean=int((labels==0).sum()), available=total)
        boot = np.vstack([np.ones(len(groups)), weights(groups,draws,rng)])
        family_metrics[family] = {
            name: {label: summarize(boot[:,labels==cls], m[labels==cls], label)
                   for cls,label in ((1,"error"),(0,"clean"))} for name,m in values.items()}
    family_metrics["macro"] = {
        name: {label: np.mean([family_metrics[f][name][label] for f in FAMILIES],axis=0)
               for label in ("error","clean")} for name in SPECS}
    family_metrics["natural"] = {
        name: {label: np.mean([family_metrics[f][name][label] for f in sorted(NATURAL)],axis=0)
               for label in ("error","clean")} for name in SPECS}
    results = {}
    for family, methods in family_metrics.items():
        result = {"pairs":{}, "contrasts":{}}
        for name, classes in methods.items():
            row = {label:{metric:interval(series[:,k]) for k,metric in enumerate(METRICS)}
                   for label,series in classes.items()}
            row["utility_gain"] = {str(rho):interval(classes["error"][:,4]-rho*classes["clean"][:,4])
                                   for rho in RHOS}
            result["pairs"][name] = row
        for name, reference in (("same_family","repeat_same_log"), ("cross_qwen","repeat_cross_log"),
                                 ("cross_mistral","repeat_cross_log"), ("cross_mistral","cross_qwen")):
            delta = {label:methods[name][label]-methods[reference][label] for label in ("error","clean")}
            result["contrasts"][f"{name}_vs_{reference}"] = dict(
                reference=reference,
                error={m:interval(delta["error"][:,k]) for k,m in enumerate(METRICS)},
                clean={m:interval(delta["clean"][:,k]) for k,m in enumerate(METRICS)},
                utility_gain={str(rho):interval(delta["error"][:,4]-rho*delta["clean"][:,4]) for rho in RHOS},
            )
        results[family] = result
    return dict(anchor=ANCHOR, pair_specs=SPECS, matched_items=support, bootstrap_draws=draws, results=results)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results/tables/matched_verifier_pairs.json")
    parser.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    args.output.write_text(json.dumps(report(args.data_dir,args.bootstrap),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
