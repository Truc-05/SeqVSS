"""Measure state growth, CPU fit time, and isolated worker peak RSS."""

import argparse
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np

from evaluate_adaptive_verifier_panels import HistoryProgram


CASES = ((6,2),(6,3),(6,4),(8,3),(8,4),(10,3),(10,4))


def worker(m,d):
    rng = np.random.default_rng(614)
    n = 225
    y = np.repeat((0,1),(75,150))
    difficulty = rng.normal(0,.22,(n,1))
    probability = np.clip(.25 + .45*y[:,None] + difficulty + np.linspace(-.1,.1,m),.02,.98)
    votes = (rng.random((n,m)) < probability).astype(int)
    seconds = rng.lognormal(-.5,.4,(n,m))
    before = perf_counter()
    lp = HistoryProgram(m,d)
    built = perf_counter()
    lp.fit(y,votes,seconds,(votes[y==1,0].mean(),votes[y==0,0].mean()))
    end = perf_counter()
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform=="darwin" else 1024)
    return dict(verifiers=m,horizon=d,states=len(lp.states),variables=len(lp.actions),
                graph_seconds=built-before, fit_seconds=end-built,peak_rss_mib=rss_mib)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker",nargs=2,type=int)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.worker:
        print(json.dumps(worker(*args.worker)))
        return
    rows = []
    for m,d in CASES:
        trials = [json.loads(subprocess.check_output(
            [sys.executable,__file__,"--worker",str(m),str(d)],text=True)) for _ in range(3)]
        row=dict(trials[0])
        for k in ("graph_seconds","fit_seconds","peak_rss_mib"):
            row[k]=float(np.median([trial[k] for trial in trials]))
        rows.append(row)
    args.output.write_text(json.dumps(dict(platform=platform.platform(),items=225,
        trials_per_cell=3,notes="Synthetic correlated verdicts; peak RSS includes process baseline.",rows=rows),indent=2)+"\n")


if __name__=="__main__":
    main()
