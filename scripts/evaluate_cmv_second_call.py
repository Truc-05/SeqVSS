"""Compare residual-catch and CMV rankings after the first logged Qwen call."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit_cave import bootstrap_differences
from evaluate_rcmv import FAMILIES, POOL, load, weights


MODELS = ("llama31", "mistral7b", "mistral_small_24b")
POLICIES = ("cmv", "catch_first", "fixed24", "cmv_stop", "cmv_stop_catch_guard", "stop")
RATIOS = (.25, .5, 1., 2.)
DRAWS = 5000
CATCH_LOSS_CAP = .02


def heldout(data, rho):
    y, verdicts, latency, _, folds = data
    anchor = verdicts[:, 0].astype(bool)
    indices = [POOL.index(model) for model in MODELS]
    incremental_rejects = ~anchor[:, None] & verdicts[:, indices].astype(bool)
    predictions = {name: anchor.copy() for name in POLICIES}
    calls = {name: np.zeros(len(y), dtype=bool) for name in POLICIES}
    seconds = {name: np.zeros(len(y)) for name in POLICIES}
    for fold in np.unique(folds):
        test = folds == fold
        learn = ~test
        catch = incremental_rejects[learn & (y == 1)].mean(axis=0)
        alarm = incremental_rejects[learn & (y == 0)].mean(axis=0)
        gain = catch-rho*alarm
        best_cmv = gain.argmax()
        selected = {"cmv": best_cmv, "catch_first": catch.argmax(), "fixed24": 2}
        if gain[best_cmv] > 0:
            selected["cmv_stop"] = best_cmv
        if gain[best_cmv] > 0 or catch[best_cmv] > CATCH_LOSS_CAP:
            selected["cmv_stop_catch_guard"] = best_cmv
        for name, i in selected.items():
            predictions[name][test] |= incremental_rejects[test, i]
            calls[name][test] = ~anchor[test]
            seconds[name][test] = latency[test, indices[i]]*calls[name][test]
    assert np.array_equal(calls["cmv"], calls["catch_first"])
    assert np.array_equal(calls["cmv"], calls["fixed24"])
    return predictions, calls, seconds


def evaluate(data_dir):
    data = {family: load(data_dir, family) for family in FAMILIES}
    rng = np.random.default_rng(20261214)
    resource_rng = np.random.default_rng(20261215)
    contrasts = [(a, b) for a, b in (("cmv", "catch_first"), ("cmv", "fixed24"),
                                     ("cmv", "stop"), ("cmv_stop", "stop"), ("cmv_stop", "cmv"))]
    result = {}
    for rho in RATIOS:
        entries = {}
        resamples = {pair: [] for pair in contrasts}
        resource_resamples = []
        for family, dataset in data.items():
            y, _, latency, groups, _ = dataset
            predictions, calls, seconds = heldout(dataset, rho)
            entries[family] = {}
            for name, decisions in predictions.items():
                c, f = (float(decisions[y == cls].mean()) for cls in (1, 0))
                entries[family][name] = dict(catch=c, false_alarm=f, utility=c-rho*f,
                                             additional_call_rate=float(calls[name].mean()),
                                             mean_calls=float(1+calls[name].mean()),
                                             extra_logged_seconds=float(seconds[name].mean()),
                                             summed_logged_seconds=float((latency[:, 0]+seconds[name]).mean()))
            stats = bootstrap_differences((y, None, None, None, groups, None, None), (predictions,),
                                           rho, contrasts, DRAWS, rng)
            for pair, values in stats.items():
                resamples[pair].append(values)
            assert np.all(calls["cmv_stop"] <= calls["cmv"])
            assert np.all(seconds["cmv_stop"] <= seconds["cmv"])
            w = weights(groups, DRAWS, resource_rng)
            resources = np.column_stack([
                calls["cmv"], calls["cmv_stop"], seconds["cmv"], seconds["cmv_stop"], latency[:, 0],
            ])
            resource_resamples.append((w @ resources)/w.sum(axis=1, keepdims=True))
        macro = {k: {metric: float(np.mean([row[k][metric] for row in entries.values()]))
                     for metric in next(iter(entries.values()))[k]} for k in POLICIES}
        forced, stopping = macro["cmv"], macro["cmv_stop"]
        call_saved = forced["additional_call_rate"]-stopping["additional_call_rate"]
        seconds_saved = forced["summed_logged_seconds"]-stopping["summed_logged_seconds"]
        f_calls, s_calls, f_seconds, s_seconds, anchor_seconds = np.mean(resource_resamples, axis=0).T
        point_and_sim = {
            "second_calls_saved_per_item": (call_saved, f_calls-s_calls),
            "relative_second_calls_saved": (call_saved/forced["additional_call_rate"],
                                            (f_calls-s_calls)/f_calls),
            "relative_total_calls_saved": (call_saved/forced["mean_calls"], (f_calls-s_calls)/(1+f_calls)),
            "summed_logged_seconds_saved_per_item": (seconds_saved, f_seconds-s_seconds),
            "relative_summed_logged_seconds_saved": (
                seconds_saved/forced["summed_logged_seconds"], (f_seconds-s_seconds)/(f_seconds+anchor_seconds)),
        }
        result[str(rho)] = {
            "families": entries, "macro": macro,
            "calibration_catch_loss_cap": CATCH_LOSS_CAP,
            "leave_one_family_out": {
                name: {
                    "utility_change": float(np.mean([
                        v["cmv_stop"]["utility"]-v["cmv"]["utility"] for f,v in entries.items() if f != name
                    ])),
                    "seconds_saved_per_item": float(np.mean([
                        v["cmv"]["summed_logged_seconds"]-v["cmv_stop"]["summed_logged_seconds"]
                        for f,v in entries.items() if f != name
                    ])),
                } for name in entries
            },
            "resources_saved_by_stopping": {
                metric: {"value": value, "ci95": np.quantile(sim, [.025, .975]).tolist()}
                for metric, (value, sim) in point_and_sim.items()
            },
            "contrasts": {f"{a}_minus_{b}": {
                "difference": macro[a]["utility"]-macro[b]["utility"],
                "ci95": np.quantile(np.mean(boots, axis=0), [.025, .975]).tolist()
            } for (a, b), boots in resamples.items()},
        }
    return result


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=root / "data")
    parser.add_argument("--output", type=Path, default=root / "results/tables/cmv_second_call.json")
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(args.data_dir), indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
