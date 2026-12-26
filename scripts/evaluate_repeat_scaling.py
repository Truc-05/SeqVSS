"""Estimate majority decisions from recorded repeats under prefix and all-order replay."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom

from audit_cave import NATURAL, group_questions, text_inputs
from audit_pair_margins_and_gate_order import json_lines
from evaluate_matched_verifier_pairs import interval
from evaluate_rcmv import FAMILIES, weights


DEPTHS = (1, 2, 3, 5, 10, 20, 49, 50)
MOMENTS = ("catch", "false_alarm", "utility_equal_weight", "logged_seconds")


def load_repeats(root, family, slug):
    derived = root/"replay_inputs"/f"repeat-scaling-{family}.npz"
    if derived.is_file():
        with np.load(derived, allow_pickle=False) as data:
            return tuple(data[k] for k in ("ids", "y", "votes", "seconds", "groups"))
    folder = root/"raw_cascade_runs"/f"{slug}__ctx_truncate"
    path, = folder.glob("*__same_model__same_model.jsonl")
    records = list(json_lines(path))
    counts = Counter(row["item_id"] for row in records)
    ids, labels, votes, seconds = [], [], [], []
    for row in records:
        key = row["item_id"]
        calls = sorted(row["gates"], key=lambda gate: gate["gate_index"])
        if counts[key] != 1 or len(calls) != 50 or any(
            type(g["accepted"]) is not bool or not np.isfinite(g["latency_seconds"])
            or g["latency_seconds"] <= 0 or g["verifier_id"] != "qwen7b" for g in calls
        ):
            continue
        ids.append(key)
        labels.append(int(row["ground_truth_is_error"]))
        votes.append([int(not g["accepted"]) for g in calls])
        seconds.append([g["latency_seconds"] for g in calls])
    questions = [key.rsplit("#",1)[0] for key in ids]
    groups = group_questions(questions, text_inputs(root,family,questions)) if family in NATURAL else questions
    return tuple(map(np.asarray, (ids, labels, votes, seconds, groups)))


def rates(labels, samples, rejects, time):
    catch, fa = ((samples[:, labels == cls] @ rejects[labels == cls]) /
                 samples[:, labels == cls].sum(axis=1, keepdims=True) for cls in (1, 0))
    return np.stack((catch, fa, catch-fa, samples @ time / samples.sum(axis=1, keepdims=True)), axis=-1)


def evaluate(root, draws):
    rng = np.random.default_rng(921447)
    dep = np.arange(1, 51)
    pool = {**FAMILIES, "MAST-3.3": "mast__3_3"}
    families, results = {}, {}
    coordinate = (dep-1)/49
    trend = (coordinate-coordinate.mean()) / np.sum((coordinate-coordinate.mean())**2)
    for family, slug in pool.items():
        ids, labels, votes, seconds, groups = load_repeats(root, family, slug)
        samples = np.vstack((np.ones(len(ids)), weights(groups, draws, rng)))
        cum = np.cumsum(votes, axis=1)
        totals = votes.sum(axis=1, keepdims=True)
        uniform = hypergeom.sf(dep//2, 50, totals, dep)
        ties = hypergeom.pmf(dep//2, 50, totals, dep) * (dep % 2 == 0)
        prefix = cum > dep//2
        prefix_ties = (cum == dep//2) & (dep % 2 == 0)
        uniform_time = seconds.mean(axis=1, keepdims=True)*dep
        prefix_time = np.cumsum(seconds, axis=1)
        orderings = {
            "uniform_permutation": (uniform, uniform_time),
            "recorded_prefix": (prefix, prefix_time),
            "uniform_permutation_random_ties": (uniform + .5*ties, uniform_time),
            "recorded_prefix_random_ties": (prefix + .5*prefix_ties, prefix_time),
        }
        families[family] = {name: rates(labels, samples, rejects, time)
                            for name, (rejects, time) in orderings.items()}
        gate = {}
        for label, key in ((1,"error_false_accept"), (0,"clean_false_alarm")):
            mask = labels == label
            event = 1-votes[mask] if label else votes[mask]
            series = (samples[:,mask] @ event) / samples[:,mask].sum(axis=1,keepdims=True)
            centered = series-series.mean(axis=1, keepdims=True)
            gate[key] = dict(linear_first_to_last=interval(series @ trend),
                             centered_simultaneous_half_width=float(np.quantile(
                                 np.abs(centered[1:]-centered[0]).max(axis=1),.95)),
                             per_gate=series[0].tolist())
        results[family] = dict(items=len(labels), error_items=int(labels.sum()),
                               class_gate_sensitivity=gate)
    for key, fam in (("macro",tuple(pool)), ("natural",tuple(NATURAL)), *((f,(f,)) for f in pool)):
        report = results.setdefault(key,{})
        for name in families[fam[0]]:
            data = np.mean([families[f][name] for f in fam],axis=0)
            report[name] = {
                str(k): dict(
                    metrics={metric:interval(data[:,k-1,m]) for m,metric in enumerate(MOMENTS)},
                    next_call_utility=interval(data[:,k,2]-data[:,k-1,2]) if k < 50 else None,
                    vs_first={metric:interval(data[:,k-1,m]-data[:,0,m]) for m,metric in enumerate(MOMENTS)},
                    vs_depth_5={metric:interval(data[:,k-1,m]-data[:,4,m]) for m,metric in enumerate(MOMENTS)},
                ) for k in DEPTHS
            }
            report[name]["odd_step_3_to_5"] = interval(data[:,4,2]-data[:,2,2])
    return dict(results=results, bootstrap=draws, primary_depths=(5,49),
                sensitivity_depth=50, tie_rules=("accept", "random"), max_calls=50)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=root/"data")
    parser.add_argument("--output",type=Path,default=root/"results/tables/repeat_scaling.json")
    parser.add_argument("--bootstrap",type=int,default=5000)
    args=parser.parse_args()
    args.output.write_text(json.dumps(evaluate(args.data_dir,args.bootstrap),indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
