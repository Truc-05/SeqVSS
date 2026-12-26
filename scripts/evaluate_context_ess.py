"""Fit paired same-checkpoint effective sample sizes for the MAST context comparison."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from theory.betabinom_mixture import _fit_betabinom


MODES = ("3.1", "3.2", "3.3")
DEPTH = 50


def archived_counts(data, mode):
    records = {}
    for context in ("truncate", "evidence"):
        directory = data / "raw_cascade_runs" / f"mast__{mode.replace('.', '_')}__ctx_{context}"
        path, = directory.glob("*__same_model__same_model.jsonl")
        with path.open() as stream:
            rows = [row for line in stream if (row := json.loads(line))["ground_truth_is_error"]]
        multiplicity = Counter(row["item_id"] for row in rows)
        records[context] = {row["item_id"]: sorted(row["gates"], key=lambda g: g["gate_index"])
                            for row in rows if multiplicity[row["item_id"]] == 1}

    counts = []
    for item in sorted(records["truncate"].keys() & records["evidence"].keys()):
        pair = [records[context][item] for context in ("truncate", "evidence")]
        schedule = [[(g["gate_index"], g["seed"], g["verifier_id"]) for g in gates] for gates in pair]
        if len(schedule[0]) != DEPTH or schedule[0] != schedule[1]:
            raise ValueError(f"Unmatched repeated-call schedule: {mode}/{item}")
        if any(type(g["accepted"]) is not bool or g["verifier_id"] != "qwen7b"
               for gates in pair for g in gates):
            raise ValueError(f"Invalid Qwen repeat record: {mode}/{item}")
        counts.append([sum(g["accepted"] for g in gates) for gates in pair])
    return counts


def effective_size(misses):
    trials = np.full(len(misses), DEPTH)
    if np.all(misses == DEPTH) or np.all(misses == 0):
        # At a degenerate rate the ICC is unidentified. Exclude the draw.
        return np.nan
    fit = _fit_betabinom(misses, trials, float(np.clip(misses.mean() / DEPTH, .01, .99)))
    if not fit.converged:
        raise ArithmeticError("Beta-binomial fit failed to converge")
    return DEPTH / (1 + (DEPTH - 1) / (1 + fit.params["concentration"]))


def evaluate(counts, draws):
    rng = np.random.default_rng(501428)
    result = {}
    for mode in MODES:
        pair = np.array(counts[mode])
        full = [effective_size(vector) for vector in pair.T]
        differences = []
        for ix in rng.integers(len(pair), size=(draws, len(pair))):
            before, after = pair[ix].T
            if np.array_equal(before, after):
                if 0 < before.sum() < DEPTH * len(before):
                    differences.append(0.)
                continue
            difference = effective_size(after) - effective_size(before)
            if np.isfinite(difference):
                differences.append(difference)
        result[mode] = {
            "items": len(pair), "truncate": full[0], "evidence": full[1],
            "difference": full[1] - full[0],
            "ci95": np.quantile(differences, [.025, .975]).tolist(),
            "defined_draws": len(differences),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results/tables/context_ess.json")
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    derived = args.data_dir / "replay_inputs" / "context-ess-counts.json"
    counts = (json.loads(derived.read_text()) if derived.is_file() else
              {mode: archived_counts(args.data_dir, mode) for mode in MODES})
    report = {"draws": args.bootstrap, "results": evaluate(counts, args.bootstrap)}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
