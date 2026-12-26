"""Measure oracle latency headroom, conditional coverage, and certification capacity."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations, permutations
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.stats import beta, binom

from audit_cave import json_lines
from evaluate_exact_verifier_scheduling import order_result
from evaluate_quality_constrained_latency import REFERENCE, options
from evaluate_rcmv import FAMILIES, NATURAL, POOL, load, weights

MARGINS = (0., .01, .02, .05)
ALPHA = .05
MATCHED_FA_CAP = .05
REPEAT_RUNS = ("same_model", "redun_mistral24b", "same_family", "cross_family_3")


def cp(count, size, alpha, upper):
    """One-sided exact binomial bound."""
    count = np.asarray(count)
    if upper:
        return np.where(count == size, 1., beta.ppf(1-alpha, count+1, size-count))
    return np.where(count == 0, 0., beta.ppf(alpha, count, size-count+1))


def oracle(candidates, reference, y, margin):
    """Relax routing to see each item's candidate verdicts, label and durations."""
    votes, _, times = candidates
    cheapest = np.stack([np.where(votes == d, times, np.inf).min(axis=1)
                         for d in (0, 1)], axis=1)
    if margin is None:
        verdict = reference.astype(int)
        return verdict, cheapest[np.arange(len(y)), verdict]
    verdict = cheapest.argmin(axis=1)
    for label in (0, 1):
        members = np.flatnonzero(y == label)
        target = reference[members].mean()
        rejects = int(verdict[members].sum())
        if label == 1:
            limit = int(np.ceil((target-margin)*len(members)-1e-10))
            flip = members[verdict[members] == 0]
        else:
            limit = int(np.floor((target+margin)*len(members)+1e-10))
            flip = members[verdict[members] == 1]
        needed = max(0, (limit-rejects) if label else (rejects-limit))
        extra = cheapest[flip, label] - cheapest[flip, 1-label]
        pick = flip[np.argsort(extra, kind="stable")[:needed]]
        if len(pick) != needed or not np.isfinite(cheapest[pick, label]).all():
            raise ValueError("Quality target is infeasible in the oracle menu")
        verdict[pick] = label
    return verdict, cheapest[np.arange(len(y)), verdict]


def stats(y, verdict, times):
    return dict(catch=float(verdict[y==1].mean()), false_alarm=float(verdict[y==0].mean()),
                logged_seconds=float(times.mean()))


def one_per_group(mask, groups):
    ids = np.flatnonzero(mask)
    return ids[np.unique(groups[ids], return_index=True)[1]]


def minimum_robust_margin(candidates, y, groups, train, reference):
    """Find the smallest common slack making both simultaneous bounds feasible."""
    n = candidates.shape[-1]
    alpha = ALPHA/(2*n)
    error = one_per_group(train & (y==1), groups)
    clean = one_per_group(train & (y==0), groups)
    votes = candidates[0]
    r = votes[error].sum(axis=0)
    f = votes[clean].sum(axis=0)
    r_ref, f_ref = r[reference]/len(error), f[reference]/len(clean)
    lower, upper = cp(r, len(error), alpha, False), cp(f, len(clean), alpha, True)
    result = linprog(np.r_[np.zeros(n),1.],
                     A_ub=[np.r_[-lower,-1.],np.r_[upper,-1.]], b_ub=[-r_ref,f_ref],
                     A_eq=[np.r_[np.ones(n),0.]], b_eq=[1], bounds=(0,1), method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    return float(result.x[-1])


def transition_support(y, votes, train, evaluation):
    result = {}
    for depth in (1, 2):
        counts = []
        for subset in combinations(range(votes.shape[1]), depth):
            powers = 2**np.arange(depth)
            codes = votes[:, subset] @ powers
            for label in (0, 1):
                support = np.bincount(codes[train & (y==label)], minlength=2**depth)
                counts.extend(support[codes[evaluation & (y==label)]].tolist())
        result[str(depth)] = {
            "evaluated_item_histories": len(counts),
            "zero_train_support": counts.count(0)/len(counts),
            "fewer_than_five_train_rows": sum(c < 5 for c in counts)/len(counts),
        }
    return result


def complementarity(y, votes, groups, draws, rng):
    boot = weights(groups, draws, rng)
    tables = {}
    for anchor, candidate in permutations(range(votes.shape[1]), 2):
        add = (votes[:,anchor] == 0) & (votes[:,candidate] == 1)
        entry = {}
        for label, name in ((1,"catch"),(0,"false_alarm")):
            cls = y==label
            total = boot[:,cls].sum(axis=1)
            increment = np.divide(boot[:,cls] @ add[cls], total,
                                  out=np.full(draws,np.nan), where=total>0)
            reached = cls & (votes[:,anchor] == 0)
            entry[name] = {
                "increment": float(add[cls].mean()),
                "increment_ci95": np.nanquantile(increment,[.025,.975]).tolist(),
                "anchor_accepts": int(reached.sum()),
                "conditional_reject": float(add[reached].mean()) if reached.any() else None,
            }
        entry["net_increment_rho_1"] = entry["catch"]["increment"]-entry["false_alarm"]["increment"]
        tables[f"{POOL[anchor]}->{POOL[candidate]}"] = entry
    return tables


def matched_fa_replay(y, votes, folds):
    anchor = votes[:, REFERENCE[0]]
    adds = (anchor[:,None] == 0) & (votes == 1)
    decisions = {name: anchor.copy() for name in ("residual_catch_rank", "standalone_catch_rank")}
    choices = [i for i in range(len(POOL)) if i != REFERENCE[0]]
    for fold in np.unique(folds):
        train = folds != fold
        errors, clean = train & (y==1), train & (y==0)
        fa = adds[clean].mean(axis=0)
        feasible = [i for i in choices if fa[i] <= MATCHED_FA_CAP]
        if not feasible:
            continue
        for name, score in (("residual_catch_rank", adds[errors].mean(axis=0)),
                            ("standalone_catch_rank", votes[errors].mean(axis=0))):
            best = max(feasible, key=score.__getitem__)
            decisions[name][~train] |= adds[~train,best]
    return decisions


def repeat_dependence(root, family):
    folder = root/"raw_cascade_runs"/f"{FAMILIES[family]}__ctx_truncate"
    report = {}
    for mode in REPEAT_RUNS:
        path, = folder.glob(f"*__{mode}__{mode}.jsonl")
        buckets = defaultdict(list)
        first = defaultdict(list)
        for row in json_lines(path):
            by_model = defaultdict(list)
            label = int(row["ground_truth_is_error"])
            for gate in sorted(row["gates"], key=lambda gate: gate["gate_index"]):
                if type(gate["accepted"]) is bool:
                    by_model[gate["verifier_id"]].append(int(not gate["accepted"]))
            for model, rejects in by_model.items():
                if len(rejects) >= 2:
                    buckets[(label, model)].append((sum(rejects), len(rejects)))
            for a, b in combinations(sorted(by_model), 2):
                first[(label, a, b)].append((by_model[a][0], by_model[b][0]))
        same, pairs = {}, {}
        for (label, model), sample in buckets.items():
            k, n = np.array(sample).T
            if label:
                k = n-k
            marginal = np.mean(k/n)
            joint = np.mean(k*(k-1)/(n*(n-1)))
            rho = (joint-marginal**2)/(marginal*(1-marginal)) if 0 < marginal < 1 else None
            same[f"{label}:{model}"] = dict(items=len(n), marginal=float(marginal), joint_bad=float(joint),
                rho=float(rho) if rho is not None else None,
                effective_50=float(50/(1+49*rho)) if rho is not None and rho >= 0 and min(n)==50 else None)
        for (label, a, b), sample in first.items():
            bad = np.array(sample, dtype=float)
            if label:
                bad = 1-bad
            rho = np.corrcoef(bad.T)[0,1] if np.all(bad.std(axis=0)>0) else None
            pairs[f"{label}:{a}:{b}"] = dict(items=len(bad), joint_bad=float(np.prod(bad,axis=1).mean()),
                first_decided_bad_vote_correlation=float(rho) if rho is not None else None)
        report[mode] = dict(same_checkpoint=same, across_checkpoints=pairs)
    return report


def audit(root, draws):
    rng = np.random.default_rng(20261214)
    results = {}
    for family in FAMILIES:
        y, votes, seconds, groups, folds = load(root,family)
        reference = np.zeros(len(y))
        reference_time = np.zeros(len(y))
        oracle_outputs = {(menu, m): np.zeros((2,len(y)))
                          for menu in ("all_panels", "qwen_first") for m in (*MARGINS, None)}
        robust_counts = Counter()
        robust_minimums = {}
        qwen_ref, _, qwen_ref_time = order_result(votes,seconds,REFERENCE,1)
        support = {}
        for fold in np.unique(folds):
            train, held = folds!=fold, folds==fold
            specs, ref, candidates = options(votes,seconds,train)
            reference[held], _, reference_time[held] = candidates[:,held,ref]
            qwen_candidates = [order_result(votes,seconds,order,k)
                               for subset,k in specs if REFERENCE[0] in subset
                               for order in permutations(subset) if order[0] == REFERENCE[0]]
            qwen = np.stack(qwen_candidates,axis=-1)
            # Use the same Qwen-first reference for both menus.
            for margin in (*MARGINS, None):
                for name, menu in (("all_panels",candidates),("qwen_first",qwen)):
                    oracle_outputs[name,margin][:,held] = oracle(menu[:,held],qwen_ref[held],y[held],margin)
            minimum_slack = minimum_robust_margin(candidates,y,groups,train,ref)
            robust_minimums[str(fold)] = minimum_slack
            for margin in MARGINS:
                robust_counts[str(margin)] += int(minimum_slack <= margin + 1e-10)
            support[str(fold)] = transition_support(y,votes,train,held)
        test = folds==0
        counts = {str(c): len(one_per_group(test & (y==c),groups)) for c in (0,1)}
        certified = {str(c): float(cp(0, n, ALPHA/2,True)) for c,n in counts.items()}
        gate_ref = stats(y,qwen_ref,qwen_ref_time)
        oracle_rows = {}
        for (menu,margin),(decision,time) in oracle_outputs.items():
            row = stats(y,decision,time)
            row["saved_fraction"] = 1-row["logged_seconds"]/gate_ref["logged_seconds"]
            oracle_rows.setdefault(menu,{})["identical_verdicts" if margin is None else str(margin)] = row
        results[family] = dict(
            reference_qwen_first=gate_ref, reference_order_optimized=stats(y,reference,reference_time),
            oracle=oracle_rows, matched_false_alarm_replay={
                p: {k:v for k,v in stats(y,d,reference_time).items() if k!="logged_seconds"}
                for p,d in matched_fa_replay(y,votes,folds).items()},
            test_group_counts=counts, best_case_zero_harm_upper=certified,
            support=support, robust_minimum_margin=robust_minimums, robust_feasible_folds={str(m):robust_counts[str(m)] for m in MARGINS},
            complementarity=complementarity(y,votes,groups,draws,rng),
            dependence=repeat_dependence(root,family))
    minimum = int(np.ceil(np.log(ALPHA/2)/np.log1p(-.02)))
    # Each stratum targets 90% power so simultaneous passage is at least 80% by union bound.
    sample_sizes = {}
    for harm in (0., .005, .01):
        for n in range(minimum, 10001):
            cutoff = int(binom.ppf(ALPHA/2, n, .02))-1
            if binom.cdf(cutoff,n,.02) <= ALPHA/2 and binom.cdf(cutoff,n,harm) >= .90:
                sample_sizes[str(harm)] = n
                break
    return dict(power_90_percent_sample_size_per_class=sample_sizes,
                pool=POOL,margins=MARGINS,matched_fa_cap=MATCHED_FA_CAP, bootstrap_draws=draws,
                alpha=ALPHA, zero_harm_two_point_min_independent_per_class=minimum,
                natural_errors=sorted(NATURAL), families=results)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=root/"data")
    parser.add_argument("--output",type=Path,default=root/"results/tables/verifier_headroom.json")
    parser.add_argument("--bootstrap",type=int,default=5000)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    args.output.write_text(json.dumps(audit(args.data_dir,args.bootstrap),indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
