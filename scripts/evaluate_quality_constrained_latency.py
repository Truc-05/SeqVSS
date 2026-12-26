"""Fit held-out verification policies by minimizing logged time under quality targets."""

import argparse
from itertools import combinations, permutations
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from evaluate_exact_verifier_scheduling import order_result
from evaluate_rcmv import FAMILIES, POOL, load, weights


REFERENCE = (POOL.index("qwen7b"), POOL.index("mistral_small_24b"))
MAX_CALLS = 3
MARGIN = .02
RHO = 1.
PRICES = (0., .025, .05, .10, .20, .40, .80, 1.60)
NAMES = ("reference", "constrained_greedy_or", "constrained_fixed",
         "constrained_mixture", "catch_priority_mixture")


def fastest(votes, seconds, subset, threshold, train):
    """Freeze the exact short-circuit order with the lowest calibration time."""
    permutations_ = permutations(subset)
    schedule = min(permutations_, key=lambda order: order_result(
        votes[train], seconds[train], order, threshold)[2].mean())
    return order_result(votes, seconds, schedule, threshold)


def options(votes, seconds, train):
    specs = [(subset,k)
             for size in range(1, MAX_CALLS+1)
             for subset in combinations(range(votes.shape[1]),size)
             for k in range(1,size+1)]
    candidates = [fastest(votes, seconds, subset, threshold, train) for subset,threshold in specs]
    ref_key = (tuple(sorted(REFERENCE)), 1)
    reference = specs.index(ref_key)
    return specs, reference, np.stack(candidates, axis=-1).astype(float)


def greedy_frontier(specs, catch, fa, seconds, reference):
    """Build cost-aware greedy OR paths over a fixed compute-price grid."""
    indices = {subset: i for i,(subset,k) in enumerate(specs) if k == 1}
    selected = {reference, *(i for s,i in indices.items() if len(s)==1)}
    for price in PRICES:
        rank = catch-RHO*fa-price*seconds
        subset = max((s for s in indices if len(s) == 1),key=lambda s:rank[indices[s]])
        while len(subset) < MAX_CALLS:
            candidates = [s for s in indices if len(s) == len(subset)+1 and set(subset) < set(s)]
            next_set = max(candidates, key=lambda s: rank[indices[s]])
            if rank[indices[next_set]] <= rank[indices[subset]]+1e-12:
                break
            selected.add(indices[next_set])
            subset = next_set
    return sorted(selected)


def choose(data, y, train, specs, reference):
    reject, _, durations = data
    catch = reject[train & (y == 1)].mean(axis=0)
    fa = reject[train & (y == 0)].mean(axis=0)
    seconds = durations[train].mean(axis=0)
    feasible = (catch >= catch[reference]-1e-12) & (fa <= fa[reference]+1e-12)
    fixed = min(np.flatnonzero(feasible), key=seconds.__getitem__)
    frontier = greedy_frontier(specs, catch, fa, seconds, reference)
    greedy = min((i for i in frontier if feasible[i]), key=seconds.__getitem__)
    mixtures = []
    for target in (catch[reference], max(catch[reference], catch[fixed])):
        solver = linprog(seconds, A_ub=np.stack([-catch,fa]), b_ub=[-target,fa[reference]],
                         A_eq=np.ones((1,len(specs))), b_eq=[1], bounds=(0,1), method="highs")
        if not solver.success:
            raise RuntimeError(solver.message)
        if catch @ solver.x < target-1e-8 or fa @ solver.x > fa[reference]+1e-8:
            raise ArithmeticError("Mixture violates a calibration quality threshold")
        mixtures.append(solver.x)
    onehot = np.eye(len(specs))
    return np.column_stack([onehot[reference],onehot[greedy],onehot[fixed],*mixtures])


def replay(data):
    y, votes, seconds, _, folds = data
    output = np.zeros((3,len(y),len(NAMES)))
    for fold in np.unique(folds):
        train = folds!=fold
        specs, reference, candidates = options(votes,seconds,train)
        selected = choose(candidates,y,train,specs,reference)
        output[:,~train] = candidates[:,~train] @ selected
    return output


def measures(y, output, draws):
    votes, calls, seconds = output
    e,c=draws[:,y==1],draws[:,y==0]
    denom=draws.sum(axis=1,keepdims=True)
    catch=e @ votes[y==1]/e.sum(axis=1,keepdims=True)
    fa=c @ votes[y==0]/c.sum(axis=1,keepdims=True)
    return np.stack([catch, fa, (1+catch-fa)/2, draws@calls/denom, draws@seconds/denom], axis=-1)


def evaluate(root, draws):
    rng=np.random.default_rng(20261214)
    values={}
    names=("catch","false_alarm","balanced_accuracy","mean_calls","summed_logged_seconds")
    for family in FAMILIES:
        data=load(root,family)
        y, _, _, groups, _ = data
        w=np.vstack([np.ones(len(y)),weights(groups,draws,rng)])
        values[family]=measures(y,replay(data),w)
    macro=np.mean(list(values.values()),axis=0)
    result={
        "candidate_pool":POOL,"max_candidate_calls":MAX_CALLS,"paired_draws":draws,
        "illustrative_quality_margin":MARGIN,
        "macro":{policy:dict(zip(names,macro[0,i].tolist())) for i,policy in enumerate(NAMES)},
        "families":{f:{policy:dict(zip(names,v[0,i].tolist())) for i,policy in enumerate(NAMES)}
                    for f,v in values.items()},
        "comparisons":{},
    }
    for i,policy in enumerate(NAMES[1:],1):
        comparisons=result["comparisons"][policy]={}
        for j,baseline in enumerate(NAMES[:i]):
            diff=macro[:,i]-macro[:,j]
            relative=1-macro[:,i,-1]/macro[:,j,-1]
            record={
                key: {"difference":float(diff[0,k]),"ci95":np.quantile(diff[1:,k],[.025,.975]).tolist()}
                for k,key in enumerate(names)
            }
            record["relative_logged_time_saved"]={
                "value":float(relative[0]), "ci95":np.quantile(relative[1:],[.025,.975]).tolist(),
            }
            record["within_two_point_quality_margins"] = (
                record["catch"]["ci95"][0] >= -MARGIN and record["false_alarm"]["ci95"][1] <= MARGIN
            )
            comparisons[baseline]=record
    return result


def main():
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=root/"data")
    parser.add_argument("--output",type=Path,default=root/"results/tables/quality_constrained_latency.json")
    parser.add_argument("--bootstrap",type=int,default=5000)
    args=parser.parse_args()
    args.output.write_text(json.dumps(evaluate(args.data_dir,args.bootstrap),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
