"""Replay agreement and conditional-MI/MAP panels, quality margins, and prevalence."""

import argparse
from itertools import combinations, permutations, product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.special import xlogy

from evaluate_exact_verifier_scheduling import order_result
from evaluate_quality_constrained_latency import MAX_CALLS, measures, options
from evaluate_rcmv import FAMILIES, NATURAL, POOL, load, weights


MARGINS = (0., .01, .02, .05)
PREVALENCES = (.10, .20, .50, 2/3)
MAP_ODDS = (.25, .5, 1., 2., 4.)
METRICS = ("catch", "false_alarm", "balanced_accuracy", "mean_calls", "seconds")


def joint_counts(votes, y, subset):
    bits = 2**np.arange(len(subset))
    code = votes[:, subset] @ bits
    return np.stack([np.bincount(code[y == label], minlength=2**len(subset)) for label in (0,1)])


def conditional_mi_menu(votes, y):
    """Greedy information paths from every singleton; each prefix is a candidate."""
    def information(subset):
        count = joint_counts(votes,y,subset)
        mass = count / count.sum(1,keepdims=True) / 2
        return float((xlogy(mass,mass) - xlogy(mass,mass.sum(0,keepdims=True)/2)).sum())
    all_subsets = [subset for size in range(1,MAX_CALLS+1)
                   for subset in combinations(range(votes.shape[1]),size)]
    score = {subset:information(subset) for subset in all_subsets}
    seen = set()
    for root in range(votes.shape[1]):
        subset = (root,)
        seen.add(subset)
        while len(subset)<MAX_CALLS:
            candidates = [tuple(sorted((*subset,j))) for j in range(votes.shape[1]) if j not in subset]
            subset = max(candidates,key=score.__getitem__)
            seen.add(subset)
    return seen, all_subsets


def map_replay(votes, seconds, order, subset, rule):
    """Stop only when every completion gives the same fitted MAP decision."""
    combinations_ = np.array(list(product((0,1),repeat=len(subset))),dtype=int)
    labels=rule[combinations_ @ (2**np.arange(len(subset)))]
    compatible=np.ones((len(votes),len(labels)),dtype=bool)
    timing=np.zeros(len(votes))
    calls=np.zeros(len(votes))
    pending=np.ones(len(votes),dtype=bool)
    for verifier in order:
        timing+=pending*seconds[:,verifier]
        calls+=pending
        compatible &= combinations_[None,:,subset.index(verifier)]==votes[:,verifier,None]
        pending=(compatible & labels).any(axis=1) & (compatible & ~labels).any(axis=1)
    codes=votes[:,subset] @ (2**np.arange(len(subset)))
    return np.stack((rule[codes],calls,timing))


def map_options(votes, seconds, y, train):
    mi_subsets, full=conditional_mi_menu(votes[train],y[train])
    all_results=[]; mi_results=[]
    for subset in full:
        # Laplace-smoothed class-conditional outcome likelihoods with equal prior.
        counts=joint_counts(votes[train],y[train],subset)+1
        likelihood=counts / counts.sum(axis=1,keepdims=True)
        for odds in MAP_ODDS:
            rule=likelihood[1]>odds*likelihood[0]
            best=min((map_replay(votes,seconds,order,subset,rule) for order in permutations(subset)),
                     key=lambda result:result[2,train].mean())
            all_results.append(best)
            if subset in mi_subsets:
                mi_results.append(best)
    return np.stack(mi_results,axis=-1),np.stack(all_results,axis=-1)


def choose_panel(candidates,y,train,reference,margin=0.,prevalence=None):
    errors=train & (y==1)
    clean=train & (y==0)
    catch=candidates[0,errors].mean(axis=0)
    fa=candidates[0,clean].mean(axis=0)
    if prevalence is None:
        time=candidates[2,train].mean(axis=0)
    else:
        time=prevalence*candidates[2,errors].mean(axis=0)+(1-prevalence)*candidates[2,clean].mean(axis=0)
    floor,ceiling=catch[reference]-margin,fa[reference]+margin
    admissible=np.flatnonzero((catch>=floor-1e-10)&(fa<=ceiling+1e-10))
    fixed=min(admissible,key=time.__getitem__)
    fit=linprog(time,A_ub=np.stack((-catch,fa)),b_ub=[-max(floor,catch[fixed]),ceiling],
                A_eq=np.ones((1,len(catch))),b_eq=[1.],bounds=(0.,1.),method="highs")
    if not fit.success or catch@fit.x<catch[fixed]-1e-7 or fa@fit.x>ceiling+1e-7:
        raise ArithmeticError("Invalid quality-constrained panel fit")
    return candidates[:,:,fixed],candidates@fit.x,float(fit.x[reference])


def statistics(y,out,draws,prevalence=None):
    result=measures(y,out,draws)
    if prevalence is not None:
        cls=[]
        for label in (0,1):
            w=draws[:,y==label]
            cls.append((w@out[2,y==label])/w.sum(axis=1,keepdims=True))
        result[:,:,-1]=(1-prevalence)*cls[0]+prevalence*cls[1]
    return result


def interval(a):
    return dict(value=float(a[0]), ci95=np.quantile(a[1:],[.025,.975]).tolist())


def summary(group,names):
    macro=np.mean(group,axis=0)
    comparisons={}
    for i,name in enumerate(names):
        for j,base in enumerate(names):
            if i==j:
                continue
            diff=macro[:,i]-macro[:,j]
            comparisons[f"{name}_vs_{base}"]={k:interval(diff[:,n]) for n,k in enumerate(METRICS)}
            comparisons[f"{name}_vs_{base}"]["relative_saved"]=interval(1-macro[:,i,-1]/macro[:,j,-1])
    return dict(metrics={name:dict(zip(METRICS,macro[0,i].tolist())) for i,name in enumerate(names)},
                comparisons=comparisons)


def run(root, count):
    rng=np.random.default_rng(708309)
    values={}
    tails={}
    agreement_execution={}
    names=("reference","deterministic","mixture","agreement","agreement_mix","mi_map","mi_map_mix",
           "full_map","full_map_mix")
    plans=[(f"margin_{m:.2f}",m,None) for m in MARGINS]
    plans.extend((f"prevalence_{v:.3f}",0.,v) for v in PREVALENCES)
    for family in FAMILIES:
        y,v,t,g,folds=load(root,family)
        cluster_draws=np.vstack((np.ones(len(y)),weights(g,count,rng)))
        archive={}
        execution=[]
        for key,_,_ in plans:
            width=len(names) if key=="margin_0.00" else 3
            archive[key]=np.zeros((3,len(y),width))
        for fold in np.unique(folds):
            train=folds!=fold
            specs,ref,candidates=options(v,t,train)
            for key,m,prev in plans:
                fixed,mix,_=choose_panel(candidates,y,train,ref,m,prev)
                archive[key][:,~train,:3]=np.stack((candidates[:,:,ref],fixed,mix),axis=-1)[:,~train]
            # A two-of-three threshold stops on first-two agreement. Keep the same
            # deployment reference as a feasibility option in every restricted library.
            agreement=candidates[:,:,[i for i,(subset,k) in enumerate(specs) if len(subset)==3 and k==2]]
            for subset,k in specs:
                if len(subset)!=3 or k!=2:
                    continue
                order=min(permutations(subset),
                          key=lambda o: order_result(v[train],t[train],o,2)[2].mean())
                first,second,third=order
                vt,tt=v[~train],t[~train]
                extra=(vt[:,first]!=vt[:,second])*tt[:,third]
                execution.append(np.mean(np.stack((tt[:,first]+tt[:,second]+extra,
                                                    np.maximum(tt[:,first],tt[:,second])+extra)),axis=1))
            mi,full=map_options(v,t,y,train)
            for offset,pool in enumerate((agreement,mi,full)):
                pool=np.concatenate((candidates[:,:,ref,None],pool),axis=-1)
                fixed,mix,_=choose_panel(pool,y,train,0)
                archive["margin_0.00"][:,~train,3+2*offset:5+2*offset]=np.stack((fixed,mix),axis=-1)[:,~train]
        values[family]={k:statistics(y,archive[k],cluster_draws,p) for k,_,p in plans}
        agreement_execution[family]=dict(zip(("serial_seconds","ideal_parallel_seconds"),
                                              np.mean(execution,axis=0).tolist()))
        e,c=y==1,y==0
        tails[family]={
            "errors":int(e.sum()),"clean":int(c.sum()),
            "unanimous_accept_errors":int((v[e].sum(1)==0).sum()),
            "unanimous_reject_clean":int((v[c].sum(1)==v.shape[1]).sum()),
        }
    groups={"all":FAMILIES,"natural":NATURAL,"without_truthfulqa":tuple(f for f in FAMILIES if f!="TruthfulQA")}
    scopes={k:{key:summary([values[f][key] for f in fam],names if key=="margin_0.00" else names[:3])
               for key,_,_ in plans} for k,fam in groups.items()}
    family_tables={f:summary([rows["margin_0.00"]],names) for f,rows in values.items()}
    return dict(draws=count,margin_grid=MARGINS,prevalence_grid=PREVALENCES,pool=POOL,scopes=scopes,
                family=family_tables,joint_failure_counts=tails,agreement_execution=agreement_execution)


def main():
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=root/"data")
    parser.add_argument("--output",type=Path,default=root/"results/tables/panel_review_sensitivities.json")
    parser.add_argument("--bootstrap",type=int,default=5000)
    args=parser.parse_args()
    args.output.write_text(json.dumps(run(args.data_dir,args.bootstrap),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
