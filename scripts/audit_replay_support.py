"""Audit complete repeat records and held-out support at different depths and sample sizes."""

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from audit_cave import json_lines
from evaluate_adaptive_verifier_panels import HistoryProgram
from evaluate_quality_constrained_latency import NAMES, choose, options
from evaluate_rcmv import FAMILIES, POOL, load
from evaluate_repeat_scaling import load_repeats


def audit_repeat_records(data):
    derived=data/"replay_inputs"/"repeat-record-audit.json"
    if derived.is_file():
        return json.loads(derived.read_text())
    out={}
    for family,slug in {**FAMILIES,"MAST-3.3":"mast__3_3"}.items():
        path,=(data/"raw_cascade_runs"/f"{slug}__ctx_truncate").glob("*__same_model__same_model.jsonl")
        records=list(json_lines(path))
        repeated=Counter(row["item_id"] for row in records)
        counts=Counter()
        for item in records:
            calls=item["gates"]
            counts["rows"]+=1
            counts["attempts"]+=len(calls)
            counts["indeterminate"]+=sum(type(g["accepted"]) is not bool for g in calls)
            counts["duplicate_rows"]+=repeated[item["item_id"]]>1
            counts["incomplete_rows"]+=len(calls)!=50
            counts["invalid_latency"]+=sum(not np.isfinite(g["latency_seconds"]) or
                                          g["latency_seconds"]<=0 for g in calls)
            counts["non_qwen_rows"]+=any(g["verifier_id"]!="qwen7b" for g in calls)
        out[family]={key:int(counts[key]) for key in ("rows","attempts","indeterminate","duplicate_rows",
                                                    "incomplete_rows","invalid_latency","non_qwen_rows")}
    return out


def support_by_depth(data):
    count=len(POOL)
    programs={d:HistoryProgram(count,d) for d in (3,4,5)}
    summary=[]
    rng=np.random.default_rng(168312)
    for family in FAMILIES:
        y,v,t,groups,folds=load(data,family)
        for fold in np.unique(folds):
            train=folds!=fold
            specs,ref,candidates=options(v,t,train)
            fit=choose(candidates,y,train,specs,ref)
            static=candidates@fit[:,NAMES.index("catch_priority_mixture")]
            static_reject=static[0]
            baseline=candidates[0,:,ref]
            target=(static_reject[train & (y==1)].mean(),baseline[train & (y==0)].mean())
            support_dist={}
            for depth in range(1,6):
                observed=[]
                for sub in combinations(range(count),depth):
                    code=v[:,sub]@(2**np.arange(depth))
                    observed.extend(np.bincount(code[train],minlength=2**depth)[code[~train]])
                n=np.asarray(observed)
                support_dist[depth]=dict(zero=float((n==0).mean()),below_five=float((n<5).mean()))
            policy_results={}
            available=np.unique(groups[train])
            permuted=rng.permutation(available)
            for fraction,horizon in ((1.,3),(1.,4),(1.,5),(.5,3),(.25,3)):
                subset=train & np.isin(groups,permuted[:max(1,round(fraction*len(available)))])
                if len(set(y[subset]))<2:
                    raise ValueError("Both outcome classes are required in reduced calibration sets")
                program=programs[horizon]
                counts=program.compatible(v[subset]).sum(axis=0)
                if fraction==1.:
                    qualities=target
                else:
                    local_specs,local_ref,local_candidates=options(v,t,subset)
                    selected=choose(local_candidates,y,subset,local_specs,local_ref)
                    local_static=local_candidates[0]@selected[:,NAMES.index("catch_priority_mixture")]
                    qualities=(local_static[subset & (y==1)].mean(),
                               local_candidates[0,subset & (y==0),local_ref].mean())
                # Common aggregate training targets for this diagnostic. The
                # portfolio fold guards in the main comparison are not used.
                policy=program.fit(y[subset],v[subset],t[subset],qualities)
                extra={}
                out,fallback=program.replay(policy,v[~train],t[~train],
                                             support_count=counts,diagnostics=extra)
                reached=extra["unseen"]
                online_zero=np.maximum(fallback-reached,0.)
                policy_results[f"{horizon}_{fraction:.2f}"]=dict(
                    training_items=int(subset.sum()),fallback=float(fallback.mean()),
                    unsupported=float(reached.mean()),zero_mass_supported=float(online_zero.mean()),
                    catch=float(out[0,y[~train]==1].mean()),fa=float(out[0,y[~train]==0].mean()),
                    seconds=float(out[2].mean()),calls=float(out[1].mean()))
            summary.append(dict(family=family,fold=int(fold),subset_support=support_dist,policy=policy_results))
    metrics={k:{m:float(np.mean([f["policy"][k][m] for f in summary])) for m in summary[0]["policy"][k]}
             for k in summary[0]["policy"]}
    depth_metrics={d:{k:float(np.mean([f["subset_support"][d][k] for f in summary])) for k in ("zero","below_five")}
                   for d in range(1,6)}
    return dict(by_depth=depth_metrics,fitted_policies=metrics,folds=summary)


def parse_failure_stress(data, simulations=512):
    """Inject independent failures into complete recorded vote sequences."""
    rng = np.random.default_rng(710592)
    scenarios = {}
    for family, slug in {**FAMILIES, "MAST-3.3": "mast__3_3"}.items():
        _, labels, votes, seconds, _ = load_repeats(data, family, slug)
        for depth in (5, 25):
            primary = votes[:, :depth]
            backup = votes[:, depth:2 * depth]
            primary_time = seconds[:, :depth].sum(axis=1)
            backup_time = seconds[:, depth:2 * depth]
            for probability in (0., .01, .05):
                failed = rng.random((simulations, *primary.shape)) < probability
                retry_failed = rng.random(failed.shape) < probability
                for retry in (False, True):
                    base = np.where(failed, backup if retry else primary, primary)
                    unresolved = failed & retry_failed if retry else failed
                    duration = primary_time
                    if retry:
                        duration = duration + np.sum(failed * backup_time, axis=2)
                    for reject_on_failure in (False, True):
                        rejects = np.where(unresolved, reject_on_failure, base).sum(axis=2) > depth // 2
                        key = f"{depth}/{probability:.2f}/{'retry' if retry else 'immediate'}/{'reject' if reject_on_failure else 'accept'}"
                        scenarios.setdefault(key, []).append(
                            [rejects[:, labels == 1].mean(), rejects[:, labels == 0].mean(), duration.mean()])
    return {key: dict(zip(("catch", "false_alarm", "seconds"), np.mean(metrics, axis=0).tolist()))
            for key, metrics in scenarios.items()}


def main():
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=root/"data")
    parser.add_argument("--output",type=Path,default=root/"results/tables/replay_support_audit.json")
    args=parser.parse_args()
    report=dict(repeat_record_audit=audit_repeat_records(args.data_dir),
                history=support_by_depth(args.data_dir), parse_failure_stress=parse_failure_stress(args.data_dir))
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
