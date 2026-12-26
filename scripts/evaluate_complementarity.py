"""Decompose all paired first-call increments and test held-out candidate rankings."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from audit_pair_margins_and_gate_order import paired_rates
from evaluate_matched_verifier_pairs import interval
from evaluate_rcmv import FAMILIES, POOL, load, weights


PRICE = .05
RULES = ("correlation", "standalone", "marginal_product", "joint")
COMPONENTS = ("increment", "marginal_product", "negative_reject_covariance")


def scores(y, votes, seconds, anchor):
    result = paired_rates(y, votes, np.ones((1,len(y))), anchor)[0]
    catch, fa = result[:, 0], result[:, 1]
    anc = votes[:,anchor]
    anchor_catch, anchor_fa = (anc[y==label].mean() for label in (1,0))
    error_cov = -catch[:,3]
    denom = np.sqrt(anchor_catch * (1-anchor_catch) * catch[:,0] * (1-catch[:,0]))
    phi = np.divide(error_cov,denom,out=np.zeros_like(error_cov),where=denom>0)
    expected_time = ((anc == 0)[:,None] * seconds).mean(axis=0)
    cost = PRICE*expected_time
    standalone = catch[:,0]-fa[:,0]-cost
    marginal = (catch[:,2]-catch[:,3])-(fa[:,2]-fa[:,3])-cost
    joint = catch[:,2]-fa[:,2]-cost
    return np.stack((-phi, standalone, marginal, joint))


def rank_correlation(a,b):
    a,b = (rankdata(x) for x in (a,b))
    return float(np.corrcoef(a,b)[0,1]) if np.ptp(a) and np.ptp(b) else None


def evaluate(root, draws):
    rng = np.random.default_rng(321917)
    rows, fold_rows, summaries = [], [], []
    for family in FAMILIES:
        y,votes,seconds,groups,folds = load(root,family)
        boot = np.vstack((np.ones(len(y)),weights(groups,draws,rng)))
        selected_reject = np.zeros((len(y),len(RULES)))
        selected_time = np.zeros_like(selected_reject)
        for anchor in range(len(POOL)):
            cand = np.flatnonzero(np.arange(len(POOL))!=anchor)
            empirical = paired_rates(y,votes,boot,anchor)
            for candidate in cand:
                row=dict(family=family,anchor=POOL[anchor],candidate=POOL[candidate])
                for i, cls in enumerate(("error","clean")):
                    d = empirical[:,candidate,i]
                    for name, values in zip(COMPONENTS, (d[:,2], d[:,2]-d[:,3], d[:,3])):
                        for key,val in interval(values).items():
                            if key=="value":
                                row[f"{cls}_{name}"]=val
                            else:
                                row[f"{cls}_{name}_lo"],row[f"{cls}_{name}_hi"]=val
                rows.append(row)
            for fold in np.unique(folds):
                hold = folds == fold
                train = scores(y[~hold],votes[~hold],seconds[~hold],anchor)[:,cand]
                target = scores(y[hold],votes[hold],seconds[hold],anchor)[-1,cand]
                residual = paired_rates(y[hold],votes[hold],np.ones((1,hold.sum())),anchor)[0,cand,0,1]
                index = train.argmax(axis=1)
                selected = cand[index]
                found = (votes[hold,anchor]==0)[:,None]
                selected_reject[hold] += found*votes[hold][:,selected]/len(POOL)
                selected_time[hold] += found*seconds[hold][:,selected]/len(POOL)
                fold_rows.append(dict(family=family,anchor=POOL[anchor],fold=int(fold),
                    minus_phi_residual_catch_rank=rank_correlation(train[0],residual) if np.isfinite(residual).all() else None,
                    utility_rank={name:rank_correlation(pred,target) for name,pred in zip(RULES,train)},
                    top_choice={name:POOL[j] for name,j in zip(RULES,selected)}))
        catch, fa = ((boot[:,y==label] @ selected_reject[y==label]) /
                     boot[:,y==label].sum(axis=1,keepdims=True) for label in (1,0))
        samples = catch-fa-PRICE*(boot @ selected_time)/boot.sum(axis=1,keepdims=True)
        summaries.append(samples)
    macro = np.mean(summaries,axis=0)
    rs = [r["minus_phi_residual_catch_rank"] for r in fold_rows if r["minus_phi_residual_catch_rank"] is not None]
    return rows, dict(pairs=len(rows), train_test_anchor_folds=len(fold_rows),
        minus_phi_residual_catch_rank_mean=float(np.mean(rs)), defined_residual_rank=len(rs),
        mean_heldout_utility_rank={
            name:float(np.mean([r["utility_rank"][name] for r in fold_rows if r["utility_rank"][name] is not None]))
            for name in RULES},
        chosen_utility={name:interval(macro[:,j]) for j,name in enumerate(RULES)},
        joint_minus={name:interval(macro[:,-1]-macro[:,j]) for j,name in enumerate(RULES[:-1])},
        dependence_changes_top=sum(r["top_choice"]["joint"]!=r["top_choice"]["marginal_product"] for r in fold_rows),
        folds=fold_rows, latency_price=PRICE)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=root/"data")
    parser.add_argument("--output",type=Path,default=root/"results/tables/complementarity_rankings.json")
    parser.add_argument("--pairs",type=Path,default=root/"results/tables/complementarity_pairs.csv")
    parser.add_argument("--bootstrap",type=int,default=5000)
    args = parser.parse_args()
    rows, summary = evaluate(args.data_dir,args.bootstrap)
    with args.pairs.open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    args.output.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
