"""Resample archive question clusters, refit selectors, and evaluate out of fold."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from compare_adaptive_acquisition import choose_local, quality_rows
from evaluate_adaptive_verifier_panels import HistoryProgram
from evaluate_quality_constrained_latency import MAX_CALLS, MARGIN, NAMES, choose, options
from evaluate_rcmv import FAMILIES, POOL, load


def stratified_cluster_indices(y, groups, folds):
    strata = {}
    for group in np.unique(groups):
        indices = np.flatnonzero(groups == group)
        cell = (int(folds[indices[0]]), tuple(np.unique(y[indices])))
        strata.setdefault(cell, []).append(indices)
    return tuple(strata.values())


def bootstrap_indices(strata, rng):
    return np.concatenate([group for cell in strata
                           for group in (cell[j] for j in rng.integers(len(cell), size=len(cell)))])


def evaluate_fold(program,y,votes,seconds,folds,test):
    train = ~test
    specs, ref, panels = options(votes, seconds, train)
    fitted = panels @ choose(panels,y,train,specs,ref)
    static = fitted[:,:,NAMES.index("catch_priority_mixture")]
    fixed = fitted[:,:,NAMES.index("constrained_fixed")]
    reference = fitted[:,:,NAMES.index("reference")]
    catch_target = max(out[0,train & (y==1)].mean() for out in (reference,fixed))
    target = catch_target, reference[0,train & (y==0)].mean()
    y0,v0,t0,f0 = y[train],votes[train],seconds[train],folds[train]
    guards = [(f0==f,static[0,train],MARGIN/2) for f in np.unique(f0)]
    fixed_guards = [(f0==f,fixed[0,train],0.) for f in np.unique(f0)]
    contenders = []
    for name,constraints in (("none",()),("fixed",fixed_guards),("portfolio",guards)):
        policy = program.fit(y0,v0,t0,target,guards=constraints,allow_infeasible=True)
        if policy is None:
            continue
        train_out,_ = program.replay(policy,v0,t0)
        out,_ = program.replay(policy,votes[test],seconds[test])
        rows, limits = quality_rows(train_out[0], y0, target, guards)
        if name == "portfolio":
            guarded = out
        if np.all(rows <= limits+1e-7):
            contenders.append((train_out[2].mean(),name,out))
    if not contenders:
        raise ArithmeticError("Portfolio-feasible library is empty")
    _,selected,reselected = min(contenders,key=lambda row: (round(row[0],10),row[1]))
    voi,_,_ = choose_local(program,"voi",y,votes,seconds,train,target,guards,static)
    return np.stack((static[:,test],voi,guarded,reselected),axis=-1),selected


def replicate(program, data, indices):
    metrics, selected = [],Counter()
    for arrays,index in zip(data,indices):
        y,votes,seconds,_,folds = (a[index] for a in arrays)
        outputs=np.zeros((3,len(y),4))
        for fold in np.unique(folds):
            test=folds==fold
            outputs[:,test], name = evaluate_fold(program,y,votes,seconds,folds,test)
            selected[name]+=1
        results = [outputs[0,y==1].mean(axis=0), outputs[0,y==0].mean(axis=0), outputs[2].mean(axis=0)]
        metrics.append(results)
    return np.mean(metrics,axis=0),selected


def combine(blocks):
    ordered=sorted(blocks,key=lambda row:row["start"])
    start=ordered[0]["start"]
    cursor=start
    counts=Counter()
    values=[]
    for block in ordered:
        if block["start"]!=cursor or len(block["values"])!=block["draws"]:
            raise ValueError("Refit replicate ranges must be contiguous and nonoverlapping")
        cursor+=block["draws"]
        counts.update(block["variant_selection"])
        values.extend(block["values"])
    scores=np.asarray(values)
    comparisons={}
    names=("static","voi","portfolio","reselect")
    for a in (2,3):
        for b in (0,1):
            differences=(scores[:,0,a]-scores[:,0,b],scores[:,1,a]-scores[:,1,b],
                         1-scores[:,2,a]/scores[:,2,b])
            comparisons[names[a]+"_vs_"+names[b]]={
                name:np.quantile(diff,[.025,.5,.975]).tolist()
                for name,diff in zip(("catch","false_alarm","relative_time_saved"),differences)}
    return dict(start=start,draws=cursor-start,values=values,variant_selection=dict(counts),
                policies=names,quantiles=(.025,.5,.975),comparisons=comparisons)


def main():
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=root/"data")
    parser.add_argument("--output",type=Path,default=root/"results/tables/adaptive_refit_bootstrap.json")
    parser.add_argument("--draws",type=int,default=100)
    parser.add_argument("--start",type=int,default=0)
    parser.add_argument("--merge",type=Path,nargs="+")
    args=parser.parse_args()
    if args.merge:
        result=combine([json.loads(path.read_text()) for path in args.merge])
        args.output.write_text(json.dumps(result,indent=2)+"\n")
        return
    program=HistoryProgram(len(POOL),MAX_CALLS)
    data=[load(args.data_dir,f) for f in FAMILIES]
    strata=[stratified_cluster_indices(y,g,f) for y,_,_,g,f in data]
    values,counts=[],Counter()
    for seed in range(args.start,args.start+args.draws):
        rng=np.random.default_rng(721981+seed)
        indices=[bootstrap_indices(s,rng) for s in strata]
        estimates,selected=replicate(program,data,indices)
        counts.update(selected)
        values.append(estimates.tolist())
    result=combine([dict(start=args.start,draws=args.draws,values=values,variant_selection=dict(counts))])
    args.output.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
