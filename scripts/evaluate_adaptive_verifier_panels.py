"""Optimize verdict-conditioned acquisition from complete paired verifier replays."""

import argparse
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from evaluate_quality_constrained_latency import (
    MARGIN, MAX_CALLS, NAMES, choose, measures, options,
)
from evaluate_rcmv import FAMILIES, NATURAL, POOL, load, weights

ACCEPT, REJECT = -1, -2
POLICIES = (*NAMES, "adaptive_independent", "adaptive_joint", "adaptive_group_guarded", "adaptive_portfolio_guarded")


class HistoryProgram:
    """Linear program on partial assignments, with flows conditional on compatibility.

    A path's action probabilities are shared by all complete verdict vectors
    compatible with its history. Collapsing different call orders into the same
    partial assignment preserves their aggregate reach probability for each vector.
    """

    def __init__(self, n_verifiers, horizon):
        self.states = [tuple(zip(subset, outcomes))
                       for depth in range(horizon+1)
                       for subset in combinations(range(n_verifiers), depth)
                       for outcomes in product((0, 1), repeat=depth)]
        self.state_id = {state: i for i, state in enumerate(self.states)}
        self.actions = []
        self.edges = {}
        rows, columns, coefficients = [], [], []
        for i, state in enumerate(self.states):
            available = set(range(n_verifiers)) - {model for model, _ in state}
            for action in sorted(available if len(state) < horizon else ()):
                self.actions.append((i, action))
                j = len(self.actions)-1
                children = tuple(self.state_id[tuple(sorted((*state,(action,vote))))]
                                 for vote in (0,1))
                self.edges[j] = children
                rows.extend((i,*children))
                columns.extend((j,j,j))
                coefficients.extend((1,-1,-1))
            if state:
                for action in (ACCEPT, REJECT):
                    self.actions.append((i, action))
                    rows.append(i)
                    columns.append(len(self.actions)-1)
                    coefficients.append(1)
        self.flow = coo_matrix((coefficients,(rows,columns)),
                               shape=(len(self.states),len(self.actions))).tocsr()
        self.supply = np.zeros(len(self.states))
        self.supply[0] = 1
        self.parents = np.array([i for i,_ in self.actions])
        self.action_types = np.array([action for _,action in self.actions])

    def compatible(self, votes):
        return np.column_stack([
            np.all(votes[:,[m for m,_ in s]] == [z for _,z in s],axis=1)
            if s else np.ones(len(votes), dtype=bool) for s in self.states
        ])

    def fit(self, y, votes, seconds, target, independent=False, guards=(),
            *, empirical_constraints=False, min_support=1, allow_infeasible=False,
            class_average_time=False):
        mask = self.compatible(votes).astype(float)
        catch, fa = (mask[y==label].mean(axis=0) for label in (1,0))
        cost = mask.T @ seconds / len(y)
        if independent or class_average_time:
            class_mass = np.stack((catch, fa))
        if independent:
            # Product-of-marginals control, calculated separately for each class.
            marginals = [votes[y==label].mean(axis=0) for label in (1,0)]
            class_mass = np.array([
                [np.prod([p[m] if z else 1-p[m] for m,z in s]) for s in self.states]
                for p in marginals
            ])
            if not empirical_constraints:
                catch,fa = class_mass
        if independent or class_average_time:
            class_time = [seconds[y==label].mean(axis=0) for label in (1,0)]
            cost = sum(class_mass[i,:,None]*class_time[i]*np.mean(y==label)
                       for i,label in enumerate((1,0)))
        reject = self.action_types==REJECT
        acquire = self.action_types>=0
        risk = np.stack([-catch[self.parents]*reject,fa[self.parents]*reject])
        limits = [-target[0],target[1]]
        for subset, reference, fa_slack in guards:
            # The deterministic comparator is feasible in every training subset.
            error, clean = subset & (y==1), subset & (y==0)
            error_reject = mask[error].mean(axis=0)[self.parents]*reject
            clean_reject = mask[clean].mean(axis=0)[self.parents]*reject
            risk = np.vstack([risk,-error_reject,clean_reject])
            limits.extend((-reference[error].mean()+MARGIN/2, reference[clean].mean()+fa_slack))
        objective = np.zeros(len(self.actions))
        objective[acquire] = cost[self.parents[acquire],self.action_types[acquire]]
        bounds=(0,None)
        if not independent or empirical_constraints:
            seen=mask.sum(axis=0)>=min_support
            majority=[REJECT if 2*sum(z for _,z in h)>len(h) else ACCEPT for h in self.states]
            bounds=[(0,None) if seen[h] or action==majority[h] else (0,0)
                    for h,action in self.actions]
        result = linprog(objective,A_ub=risk,b_ub=limits,
                         A_eq=self.flow,b_eq=self.supply,bounds=bounds,method="highs")
        if not result.success:
            if result.status==2 and (independent or allow_infeasible):
                return None
            raise RuntimeError(result.message)
        reached = np.bincount(self.parents,weights=result.x,minlength=len(self.states))
        return np.divide(result.x,reached[self.parents],out=np.zeros_like(result.x),
                         where=reached[self.parents]>0)

    def replay(self, policy, votes, seconds, *, support_count=None, min_support=1, diagnostics=None):
        reach = np.zeros((len(votes),len(self.states)))
        reach[:,0] = 1
        output = np.zeros((3,len(votes)))
        terminal_mass = np.zeros(len(votes))
        fallback = np.zeros(len(votes))
        support = None if support_count is None else support_count >= min_support
        # An unseen state under the training mixture can still occur in held-out
        # replay. Use the majority of its acquired verdicts with ties accepted.
        seen = np.bincount(self.parents, weights=policy, minlength=len(self.states)) > 0
        for j,(parent,action) in enumerate(self.actions):
            if action in (ACCEPT,REJECT) and policy[j]==0:
                if action==ACCEPT and not seen[parent]:
                    state = self.states[parent]
                    fallback += reach[:,parent]
                    output[0] += reach[:,parent]*(2*sum(z for _,z in state)>len(state))
                    terminal_mass += reach[:,parent]
                continue
            mass = reach[:,parent]*policy[j]
            if action<0:
                if support is not None and not support[parent]:
                    fallback += mass
                output[0] += mass*(action==REJECT)
                terminal_mass += mass
            else:
                output[1] += mass
                output[2] += mass*seconds[:,action]
                left,right = self.edges[j]
                reach[:,left] += mass*(votes[:,action]==0)
                reach[:,right] += mass*(votes[:,action]==1)
        if not np.allclose(terminal_mass,1):
            raise ArithmeticError("Replay did not terminate with probability one")
        if diagnostics is not None:
            if support is None:
                raise ValueError("Training support is needed for fallback diagnostics")
            diagnostics["unseen"] = reach[:,support_count == 0].sum(axis=1)
            diagnostics["fallback_reject"] = np.zeros(len(votes))
            for parent,state in enumerate(self.states):
                if (not seen[parent] or not support[parent]) and 2*sum(z for _,z in state)>len(state):
                    diagnostics["fallback_reject"] += reach[:,parent]
        return output,fallback


def evaluate(root, draws):
    rng = np.random.default_rng(20261214)
    program = HistoryProgram(len(POOL),MAX_CALLS)
    family_measures, diagnostics = {}, {}
    for family in FAMILIES:
        y,votes,seconds,groups,folds = load(root,family)
        output=np.zeros((3,len(y),len(POLICIES)))
        details=[]
        for fold in np.unique(folds):
            train=folds!=fold
            specs,ref,candidates=options(votes,seconds,train)
            selected=choose(candidates,y,train,specs,ref)
            prepared=candidates @ selected
            training=prepared[0,train]
            target=(max(training[y[train]==1,0].mean(),training[y[train]==1,2].mean()),
                    training[y[train]==0,0].mean())
            output[:,~train,:len(NAMES)]=prepared[:,~train]
            notes={}
            train_folds=folds[train]
            guards={
                name:[(train_folds==inner,training[:,NAMES.index(baseline)],slack)
                      for inner in np.unique(train_folds)]
                for name,baseline,slack in (
                    ("adaptive_group_guarded","constrained_fixed",0.),
                    ("adaptive_portfolio_guarded","catch_priority_mixture",MARGIN/2),
                )
            }
            for name in POLICIES[len(NAMES):]:
                independent=name=="adaptive_independent"
                policy=program.fit(y[train],votes[train],seconds[train],target,independent,
                                   guards.get(name,()))
                if policy is None:
                    output[:,~train,POLICIES.index(name)]=prepared[:,~train,NAMES.index("catch_priority_mixture")]
                    notes[name]={"infeasible":True}
                    continue
                out, fallback = program.replay(policy,votes[~train],seconds[~train])
                output[:,~train,POLICIES.index(name)]=out
                train_out,_=program.replay(policy,votes[train],seconds[train])
                catch=train_out[0,y[train]==1].mean()
                fa=train_out[0,y[train]==0].mean()
                if not independent and (catch < target[0]-1e-7 or fa > target[1]+1e-7):
                    raise ArithmeticError("Joint policy violated fitted quality targets")
                notes[name]={"training_catch":float(catch),"training_fa":float(fa),
                             "fallback_fraction":float(fallback.mean()),
                             "initial_randomized_choices":int(np.count_nonzero(policy[program.parents==0]>1e-8))}
            details.append({"fold":int(fold),"catch_target":float(target[0]),
                            "fa_target":float(target[1]),"policies":notes})
        family_measures[family]=measures(y,output,np.vstack([np.ones(len(y)),weights(groups,draws,rng)]))
        diagnostics[family]=details
    keys=("catch","false_alarm","balanced_accuracy","mean_calls","summed_logged_seconds")
    results={}
    for subset, families in (("all",FAMILIES),("natural",NATURAL)):
        m=np.mean([family_measures[f] for f in families],axis=0)
        comparisons={}
        for name in POLICIES[len(NAMES):]:
            i=POLICIES.index(name)
            for baseline in (*NAMES,"adaptive_independent","adaptive_joint","adaptive_group_guarded"):
                if name==baseline:
                    continue
                j=POLICIES.index(baseline)
                diff=m[:,i]-m[:,j]
                speed=1-m[:,i,-1]/m[:,j,-1]
                record={k:{"difference":float(diff[0,z]),
                           "ci95":np.quantile(diff[1:,z],[.025,.975]).tolist()} for z,k in enumerate(keys)}
                record["relative_time_saved"]={"difference":float(speed[0]),
                                               "ci95":np.quantile(speed[1:],[.025,.975]).tolist()}
                record["within_directional_quality_margins"] = (
                    record["catch"]["ci95"][0]>=-MARGIN and record["false_alarm"]["ci95"][1]<=MARGIN)
                comparisons[name+"_vs_"+baseline]=record
        results[subset]={"macro":{p:dict(zip(keys,m[0,i].tolist())) for i,p in enumerate(POLICIES)},
                         "comparisons":comparisons}
    return dict(results,states=len(program.states),state_actions=len(program.actions),
                verifier_pool=POOL,max_calls=MAX_CALLS,draws=draws,diagnostics=diagnostics,
                families={f:{p:dict(zip(keys,m[0,i].tolist())) for i,p in enumerate(POLICIES)}
                          for f,m in family_measures.items()})


def main():
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=root/"data")
    parser.add_argument("--output",type=Path,default=root/"results/tables/adaptive_verifier_panels.json")
    parser.add_argument("--bootstrap",type=int,default=5000)
    args=parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    result=evaluate(args.data_dir,args.bootstrap)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
