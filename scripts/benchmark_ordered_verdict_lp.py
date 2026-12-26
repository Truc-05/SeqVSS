"""Compare exact ordered and set-state LPs on the same synthetic calibration problems."""

import argparse
from itertools import permutations, product
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix

from evaluate_adaptive_verifier_panels import ACCEPT, REJECT, HistoryProgram


class OrderedHistoryProgram(HistoryProgram):
    """Same coefficient and solver routines as the set LP; retain each call order."""

    def __init__(self,n_verifiers,horizon):
        self.states=[tuple(zip(order,verdicts))
                     for depth in range(horizon+1)
                     for order in permutations(range(n_verifiers),depth)
                     for verdicts in product((0,1),repeat=depth)]
        self.state_id={s:i for i,s in enumerate(self.states)}
        self.actions=[]
        self.edges={}
        rows,cols,values=[],[],[]
        for parent,state in enumerate(self.states):
            for action in range(n_verifiers) if len(state)<horizon else ():
                if action in {m for m,_ in state}:
                    continue
                self.actions.append((parent,action))
                column=len(self.actions)-1
                children=tuple(self.state_id[(*state,(action,vote))] for vote in (0,1))
                self.edges[column]=children
                rows.extend((parent,*children))
                cols.extend((column,column,column))
                values.extend((1,-1,-1))
            if state:
                for action in (ACCEPT,REJECT):
                    self.actions.append((parent,action))
                    rows.append(parent)
                    cols.append(len(self.actions)-1)
                    values.append(1)
        self.flow=coo_matrix((values,(rows,cols)),shape=(len(self.states),len(self.actions))).tocsr()
        self.supply=np.zeros(len(self.states))
        self.supply[0]=1
        self.parents=np.array([i for i,_ in self.actions])
        self.action_types=np.array([a for _,a in self.actions])


def worker(representation, depth):
    rng=np.random.default_rng(614)
    y=np.repeat((0,1),(75,150))
    difficulty=rng.normal(0,.22,(len(y),1))
    p=np.clip(.25+.45*y[:,None]+difficulty+np.linspace(-.1,.1,6),.02,.98)
    votes=(rng.random((len(y),6))<p).astype(int)
    seconds=rng.lognormal(-.5,.4,(len(y),6))
    targets=(votes[y==1,0].mean(),votes[y==0,0].mean())
    before=perf_counter()
    lp=(OrderedHistoryProgram if representation=="ordered" else HistoryProgram)(6,depth)
    built=perf_counter()
    policy=lp.fit(y,votes,seconds,targets)
    finish=perf_counter()
    out,_=lp.replay(policy,votes,seconds)
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=="darwin" else 1024)
    return dict(states=len(lp.states),variables=len(lp.actions),graph_s=built-before,fit_s=finish-built,
                rss_mib=rss,objective=float(out[2].mean()))


def main():
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker",nargs=2)
    parser.add_argument("--output",type=Path,default=root/"results/tables/ordered_verdict_lp_benchmark.json")
    args=parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args.worker[0],int(args.worker[1]))))
        return
    rows=[]
    for depth in (2,3,4):
        results={}
        for name in ("ordered","set"):
            trials=[json.loads(subprocess.check_output(
                [sys.executable,__file__,"--worker",name,str(depth)],text=True)) for _ in range(3)]
            aggregate=dict(trials[0])
            for key in ("graph_s","fit_s","rss_mib"):
                aggregate[key]=float(np.median([row[key] for row in trials]))
            results[name]=aggregate
        if abs(results["ordered"]["objective"]-results["set"]["objective"])>1e-8:
            raise ArithmeticError("The representations reached different objectives")
        rows.append(dict(horizon=depth,**results))
    args.output.write_text(json.dumps(dict(items=225,platform=platform.platform(),rows=rows),indent=2)+"\n")


if __name__=="__main__":
    main()
