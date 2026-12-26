"""Compare raw-utility and Brier-based rankings in a shared binary OR replay."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit_cave import bootstrap_differences
from evaluate_cmv_second_call import FAMILIES, MODELS, POOL, RATIOS, heldout, load


def crossfit_brier(y, candidates, accepted, folds, eligible):
    """Estimate Brier risk using conditional cell means and a fit-slice fallback."""
    losses = np.zeros(candidates.shape[1])
    for fold in np.unique(folds[eligible]):
        fit = eligible & (folds != fold) & accepted
        validation = eligible & (folds == fold) & accepted
        if not fit.any():
            raise ValueError("No first-call accepts in the model-fit split")
        fallback = y[fit].mean()
        for i in range(candidates.shape[1]):
            verdicts = candidates[:, i]
            for vote in (0, 1):
                cell = fit & (verdicts == vote)
                risk = y[cell].mean() if cell.any() else fallback
                losses[i] += np.square(y[validation & (verdicts == vote)]-risk).sum()
    return losses / np.count_nonzero(eligible & accepted)


def compare(root):
    data = {name: load(root, name) for name in FAMILIES}
    draws = 5000
    rng = np.random.default_rng(20261214)
    output = {
        "protocol": "One common OR follow-up after initial accept; match verifier pool and call count.",
        "scope": "Restricted Brier-based ranker of the next verifier, without learned fusion or specialist routing.",
        "paired_bootstrap_draws": draws,
        "families": list(data),
        "results": {},
    }
    for rho in RATIOS:
        families = {}
        resampled = []
        for family, item in data.items():
            y, x, latency, groups, folds = item
            first = x[:, 0].astype(bool)
            indices = [POOL.index(model) for model in MODELS]
            candidates = x[:, indices]
            cmv, calls, cmv_latency = heldout(item, rho)
            assert np.array_equal(calls["cmv"], ~first)
            brier = first.copy()
            brier_latency = np.zeros(len(y))
            for fold in np.unique(folds):
                fit = folds != fold
                test = ~fit
                choice = int(crossfit_brier(y, candidates, ~first, folds, fit).argmin())
                brier[test] |= candidates[test, choice].astype(bool)
                brier_latency[test] = latency[test, indices[choice]]*(~first[test])
            predictions = {"cmv": cmv["cmv"], "brier": brier}
            families[family] = {
                model: {
                    "utility": float(z[y == 1].mean()-rho*z[y == 0].mean()),
                    "additional_call_rate": float((~first).mean()),
                    "additional_logged_seconds": float(seconds.mean()),
                }
                for (model, z), seconds in zip(predictions.items(), (cmv_latency["cmv"], brier_latency))
            }
            samples = bootstrap_differences((y,None,None,None,groups,None,None), (predictions,),
                                             rho, [("cmv","brier")], draws, rng)
            resampled.append(samples["cmv","brier"])
        macro = {
            model: {metric: float(np.mean([entry[model][metric] for entry in families.values()]))
                    for metric in ("utility", "additional_call_rate", "additional_logged_seconds")}
            for model in ("cmv", "brier")
        }
        output["results"][str(rho)] = {
            "macro": macro, "families": families,
            "cmv_minus_brier": {
                "utility": macro["cmv"]["utility"]-macro["brier"]["utility"],
                "ci95": np.quantile(np.mean(resampled, axis=0), [.025, .975]).tolist(),
            },
        }
    return output


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results/tables/cmv_brier_ranking.json")
    args = parser.parse_args()
    args.output.write_text(json.dumps(compare(args.data_dir), indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
