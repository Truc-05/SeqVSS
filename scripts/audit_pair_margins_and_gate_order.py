"""Audit complementarity after marginal-rate matching and check repeat order."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from audit_cave import json_lines
from evaluate_matched_verifier_pairs import interval
from evaluate_rcmv import FAMILIES, POOL, load, weights

TOLERANCE = .03
GATE_BLOCK = 10


def paired_rates(y, votes, draws, anchor):
    """Return standalone, conditional, and association estimates per bootstrap draw."""
    summary = []
    for label in (1,0):
        cls = y==label
        w = draws[:,cls]
        n = w.sum(axis=1)
        anchor_accept = votes[cls,anchor]==0
        a = w @ anchor_accept
        totals = w @ votes[cls]
        residual = w @ (votes[cls]*anchor_accept[:,None])
        standalone = totals / n[:,None]
        conditional = np.divide(residual,a[:,None],out=np.full_like(residual,np.nan),where=a[:,None]>0)
        increment = residual/n[:,None]
        # This is the covariance of anchor acceptance with follow-up rejection.
        covariance = increment - a[:,None]/n[:,None]*standalone
        summary.append(np.stack([standalone,conditional,increment,covariance],axis=-1))
    return np.stack(summary,axis=-2)


def marginal_audit(root, draws, rng):
    rows=[]
    for family in FAMILIES:
        y,votes,_,groups,_=load(root,family)
        bootstrap=np.vstack([np.ones(len(y)),weights(groups,draws,rng)])
        for anchor in range(len(POOL)):
            metrics=paired_rates(y,votes,bootstrap,anchor)
            for a,b in combinations([i for i in range(len(POOL)) if i!=anchor],2):
                delta=metrics[:,a]-metrics[:,b]
                main=delta[0,:,0]
                conditional=delta[0,:,1]
                rows.append({
                    "family":family,"anchor":POOL[anchor],"a":POOL[a],"b":POOL[b],
                    "standalone_delta":dict(zip(("catch","fa"),main.tolist())),
                    "matched":bool(np.all(np.abs(main)<=TOLERANCE+1e-12)),
                    "conditional":{k:interval(delta[:,i,1]) for i,k in enumerate(("catch","fa"))},
                    "covariance":{k:interval(delta[:,i,3]) for i,k in enumerate(("catch","fa"))},
                    "conditional_minus_marginal":{k:interval(delta[:,i,1]-delta[:,i,0])
                                                  for i,k in enumerate(("catch","fa"))},
                    "increment":{k:interval(delta[:,i,2]) for i,k in enumerate(("catch","fa"))},
                })
    matched=[r for r in rows if r["matched"]]
    support={str(t):sum(max(map(abs,r["standalone_delta"].values()))<=t+1e-12 for r in rows)
             for t in (TOLERANCE,.05,.075,.10)}
    def abs_gain(row):
        return max(abs(v["value"]) for v in row["conditional"].values() if v["value"] is not None)
    return dict(tolerance=TOLERANCE,pair_comparisons=len(rows),matched_count=len(matched),
                largest_matched=sorted(matched,key=abs_gain,reverse=True)[:5],
                support_by_tolerance=support,comparisons=rows)


def local_repeat_sequences(root, family, slug):
    derived = root / "replay_inputs" / f"gate-order-{family}.npz"
    if derived.is_file():
        with np.load(derived, allow_pickle=False) as data:
            return data["votes"], data["groups"]
    folder = root/"raw_cascade_runs"/f"{slug}__ctx_truncate"
    path, = folder.glob("*__same_model__same_model.jsonl")
    observations, groups = [], []
    for item in json_lines(path):
        if not item["ground_truth_is_error"]:
            continue
        calls=sorted(item["gates"],key=lambda gate:gate["gate_index"])
        if len(calls)!=50 or any(type(g["accepted"]) is not bool for g in calls):
            continue
        observations.append([int(g["accepted"]) for g in calls])
        groups.append(item["item_id"].rsplit("#",1)[0])
    return np.array(observations,dtype=float),np.array(groups)


def repeat_blocks(root, draws, rng):
    rows={}
    pool={**FAMILIES,"MAST-3.3":"mast__3_3"}
    for family,slug in pool.items():
        matrix, groups = local_repeat_sequences(root,family,slug)
        if not len(matrix):
            rows[family]={"items":0}
            continue
        w=np.vstack([np.ones(len(matrix)),weights(groups,draws,rng)])
        early,late=matrix[:,:GATE_BLOCK],matrix[:,-GATE_BLOCK:]
        def moments(v):
            sums=v.sum(axis=1)
            marginal=w @ (sums/GATE_BLOCK) / w.sum(axis=1)
            joint=w @ (sums*(sums-1)/(GATE_BLOCK*(GATE_BLOCK-1))) / w.sum(axis=1)
            denom=marginal*(1-marginal)
            phi=np.divide(joint-marginal**2,denom,out=np.full_like(marginal,np.nan),where=denom>0)
            return marginal,phi
        r1,p1=moments(early)
        r2,p2=moments(late)
        rows[family]=dict(items=len(matrix),gate_false_accept_rate=matrix.mean(axis=0).tolist(),
                          block_false_accept={"first":float(r1[0]),"last":float(r2[0]),"late_minus_early":interval(r2-r1)},
                          block_repeat_correlation={"first":float(p1[0]),"last":float(p2[0]),"late_minus_early":interval(p2-p1)})
    return rows


def main():
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=root/"data")
    parser.add_argument("--output",type=Path,default=root/"results/tables/pair_margins_gate_order.json")
    parser.add_argument("--bootstrap",type=int,default=5000)
    args=parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    rng=np.random.default_rng(20261214)
    result={"matched_margins":marginal_audit(args.data_dir,args.bootstrap,rng),
            "gate_order":repeat_blocks(args.data_dir,args.bootstrap,rng),"bootstrap":args.bootstrap}
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
