"""Audit first-call routing on the six frozen cross-family logs."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json
import re

import numpy as np


FAMILIES = {
    "ARC": "mcqa__arc", "MMLU": "mcqa__mmlu", "CSQA": "mcqa__csqa",
    "TruthfulQA": "mcqa__truthfulqa", "GSM8K": "gsm8k__gsm8k", "MBPP": "mbpp__mbpp",
}
NATURAL = {
    "GSM8K": ("gsm8k", "idx", "question", "solution"),
    "MBPP": ("mbpp", "task_id", "text", "code"),
}
MODELS = ("qwen7b", "llama31", "mistral7b")
COST_RATIOS = (0.25, 0.5, 1.0, 2.0)
N_FOLDS = 5


def json_lines(path):
    with path.open() as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def fingerprint(text):
    """Conservatively group whitespace-equivalent texts without exporting them."""
    return sha256(" ".join(text.split()).encode()).digest()


def group_questions(questions, text):
    parents = {question: question for question in questions}

    def representative(question):
        while parents[question] != question:
            question = parents[question]
        return question

    for col in (0, 1):
        by_text = {}
        for question, pair in text.items():
            key = fingerprint(pair[col])
            prior = by_text.setdefault(key, question)
            group_a = representative(question)
            group_b = representative(prior)
            parents[max(group_a, group_b)] = min(group_a, group_b)
    return np.array([representative(question) for question in questions])


def text_inputs(data_dir, family, questions):
    dataset, index, problem, answer = NATURAL[family]
    prefix = dataset.upper()
    cache = {}
    for row in json_lines(data_dir / "processed" / f"{dataset}_solutions.jsonl"):
        key = f"{prefix}#{row['split']}_{row[index]}"
        if key in questions and row.get("parsed"):
            if key in cache:
                raise ValueError(f"Ambiguous cached input for {key}")
            cache[key] = row[problem], row[answer], int(row["is_error"])
    if set(cache) != set(questions):
        raise ValueError(f"Missing cache input(s) for {family}")
    return cache


def fold_id(question):
    return int.from_bytes(sha256(question.encode()).digest()[:8], "big") % N_FOLDS


def load_family(data_dir, family):
    directory = data_dir / "raw_cascade_runs" / f"{FAMILIES[family]}__ctx_truncate"
    path, = directory.glob("*__cross_family_3__cross_family_3.jsonl")
    questions, labels, calls = [], [], []
    seen = set()
    for row in json_lines(path):
        item_id = row["item_id"]
        question, variant = item_id.rsplit("#", 1)
        label = row["ground_truth_is_error"]
        if item_id in seen or variant != ("err" if label else "ok"):
            raise ValueError(f"Duplicate or inconsistent replay ID {item_id}")
        seen.add(item_id)
        gates = [min((g for g in row["gates"] if g["verifier_id"] == model),
                     key=lambda g: g["gate_index"]) for model in MODELS]
        if any(type(gate["accepted"]) is not bool for gate in gates):
            raise ValueError(f"Non-binary first verdict for {item_id}")
        questions.append(question)
        labels.append(int(label))
        calls.append([int(not gate["accepted"]) for gate in gates])

    features = None
    groups = np.array(questions)
    if family in NATURAL:
        cache = text_inputs(data_dir, family, questions)
        if any(cache[q][2] != y for q, y in zip(questions, labels)):
            raise ValueError(f"Cache label mismatch for {family}")
        groups = group_questions(questions, cache)
        features = np.array([
            np.log1p([len(problem.split()), len(re.findall(r"\w+|[^\w\s]", answer)),
                      len(answer.splitlines())])
            for problem, answer, _ in (cache[question] for question in questions)
        ])
    verdicts = np.asarray(calls)
    return (np.asarray(labels), verdicts[:, 0], verdicts[:, 1:],
            np.array([fold_id(group) for group in groups]), groups, features,
            len(set(questions)))


def estimate_likelihood(y, h, z, train):
    """Estimate P(anchor verdict | class) and P(candidate reject | class, anchor)."""
    base = np.zeros((2, z.shape[1]))
    history = np.zeros((2, 2, z.shape[1]))
    anchor = np.zeros((2, 2))
    for cls in (0, 1):
        known = train & (y == cls)
        anchor[cls] = (np.bincount(h[known], minlength=2) + 1) / (sum(known) + 2)
        base[cls] = (z[known].sum(axis=0) + 1) / (sum(known) + 2)
        for past in (0, 1):
            cell = known & (h == past)
            history[past, cls] = (z[cell].sum(axis=0) + 10 * base[cls]) / (sum(cell) + 10)
    return anchor, base, history


def design(features, train):
    center = features[train].mean(axis=0)
    scale = np.maximum(features[train].std(axis=0), 1e-8)
    return np.clip((features - center) / scale, -4, 4)


def logistic_residual(matrix, outcomes, offset, train, penalty=10.0):
    """Small ridge logistic correction with an unmodified probability at x=0."""
    weight = np.zeros(matrix.shape[1])
    x = matrix[train]
    for _ in range(25):
        logits = offset[train] + np.einsum("ij,j->i", x, weight)
        pred = 1 / (1 + np.exp(-np.clip(logits, -30, 30)))
        gradient = np.einsum("ij,i->j", x, pred - outcomes[train]) + penalty * weight
        hessian = np.einsum("ij,ik,i->jk", x, x, pred * (1 - pred)) + penalty * np.eye(len(weight))
        step = np.linalg.solve(hessian, gradient)
        weight -= step
        if np.max(abs(step)) < 1e-8:
            break
    return 1 / (1 + np.exp(-np.clip(offset + np.einsum("ij,j->i", matrix, weight), -30, 30)))


def feature_likelihoods(y, h, z, history, features, train):
    xh = np.column_stack([features, features * (2 * h[:, None] - 1)])
    variants = {"text_main": history[h].copy(), "text_interaction": history[h].copy()}
    for key, matrix in (("text_main", features), ("text_interaction", xh)):
        for cls in (0, 1):
            for a in range(z.shape[1]):
                start = history[h, cls, a]
                offset = np.log(start / (1 - start))
                variants[key][:, cls, a] = logistic_residual(
                    matrix, z[:, a], offset, train & (y == cls)
                )
    return variants


def joint(risk, likelihood):
    """Array axes are item, class, candidate, verdict."""
    return risk[:, :, None, None] * np.stack([1 - likelihood, likelihood], axis=-1)


def realized_reward(y, decision, rho):
    return np.where(y == 1, decision, -rho * decision)


def utility(y, decision, rho, axis=0):
    return np.take(decision, np.flatnonzero(y == 1), axis=axis).mean(axis=axis) - (
        rho * np.take(decision, np.flatnonzero(y == 0), axis=axis).mean(axis=axis)
    )


def choose_lowest(scores):
    """Treat numerically equal action values as ties and prefer the first candidate."""
    return (scores <= scores.min(axis=1, keepdims=True) + 1e-12).argmax(axis=1)


def replay(data, rho, fusion_rule="bayes", *, for_selective=False):
    y, h, z, folds, _, text, _ = data
    rows = np.arange(len(y))
    policies = ["static", "anchor_only", "standalone", "history", "direct",
                "random", "oracle"]
    likelihoods = ["standalone", "history"]
    if text is not None:
        policies += ["text_main", "text_interaction", "direct_text"]
        likelihoods += ["text_main", "text_interaction"]
    decisions = {name: np.zeros(len(y)) for name in policies}
    choices = {name: np.zeros(len(y), dtype=int) for name in policies}
    prediction = {name: np.zeros_like(z, dtype=float) for name in likelihoods}
    counterfactual = np.zeros_like(z)
    reactive = np.zeros_like(z, dtype=bool)
    if for_selective:
        call_values = {name: np.zeros(len(y)) for name in likelihoods}
        call_values["direct_gain"] = np.zeros(len(y))
        if text is not None:
            call_values["direct_text_gain"] = np.zeros(len(y))
    for fold in range(N_FOLDS):
        held = folds == fold
        train = ~held
        anchor, base, history = estimate_likelihood(y, h, z, train)
        risk = anchor[:, h].T
        risk /= risk.sum(axis=1, keepdims=True)
        stop_decision = h == 1 if fusion_rule == "or" else risk[:, 1] > rho * risk[:, 0]
        probabilities = {"standalone": np.broadcast_to(base, history[h].shape), "history": history[h]}
        if text is not None:
            features = design(text, train)
            probabilities.update(feature_likelihoods(y, h, z, history, features, train))

        bayes_joint = joint(risk, probabilities["history"])
        fusion = bayes_joint[:, 1] > rho * bayes_joint[:, 0]
        if fusion_rule == "or":
            fusion = np.broadcast_to((h[:, None, None] == 1) | np.array([False, True]), fusion.shape)
        realized = np.take_along_axis(fusion, z[:, :, None], axis=2).squeeze(2)
        counterfactual[held] = realized[held]
        reactive[held] = fusion[held, :, 0] != fusion[held, :, 1]

        for name, probs in probabilities.items():
            distribution = joint(risk, probs)
            losses = np.where(fusion, rho * distribution[:, 0], distribution[:, 1])
            totals = losses.sum(axis=2)
            choices[name][held] = choose_lowest(totals[held])
            decisions[name][held] = realized[rows, choices[name]][held]
            if for_selective:
                stop_loss = np.where(stop_decision, rho * risk[:, 0], risk[:, 1])
                call_values[name][held] = (stop_loss - totals[rows, choices[name]])[held]
            prediction[name][held] = probs[rows, y][held]

        reward = realized_reward(y[:, None], realized, rho)
        best_static = np.argmax(utility(y[train], realized[train], rho))
        choices["static"][held] = best_static
        decisions["static"][held] = realized[held, best_static]
        choices["oracle"][held] = np.argmax(reward[held], axis=1)
        decisions["oracle"][held] = realized[rows, choices["oracle"]][held]
        decisions["random"][held] = realized[held].mean(axis=1)
        decisions["anchor_only"][held] = stop_decision[held]

        # Fit direct value to realized reward under exactly the same terminal rule.
        # Inverse prevalence makes its objective balanced utility.
        train_weights = 0.5 / np.bincount(y[train], minlength=2)[y[train]] * train.sum()
        base_x = np.column_stack([np.ones(len(h)), 2 * h - 1])
        designs = {"direct": base_x}
        if text is not None:
            designs["direct_text"] = np.column_stack([base_x, features, features * base_x[:, 1, None]])
        for name, x in designs.items():
            xw = x[train] * train_weights[:, None]
            coef = np.linalg.solve(np.einsum("ij,ik->jk", xw, x[train]) + np.diag([1e-5] + [10.] * (x.shape[1]-1)),
                                   np.einsum("ij,ik->jk", xw, reward[train]))
            scores = np.einsum("ij,jk->ik", x, coef)
            choices[name][held] = choose_lowest(-scores[held])
            decisions[name][held] = realized[rows, choices[name]][held]
            if for_selective:
                gain = reward - realized_reward(y, stop_decision, rho)[:, None]
                penalty = np.diag([1e-5] + [10.] * (x.shape[1] - 1))
                gram = np.einsum("ij,ik->jk", xw, x[train]) + penalty
                coef = np.linalg.solve(gram, np.einsum("ij,ik->jk", xw, gain[train]))
                estimates = np.einsum("ij,jk->ik", x, coef)
                best = choose_lowest(-estimates)
                policy = name + "_gain"
                if policy not in decisions:
                    decisions[policy] = np.zeros(len(y))
                decisions[policy][held] = realized[rows, best][held]
                call_values[policy][held] = estimates[rows, best][held]
    result = (decisions, choices, prediction, counterfactual, reactive)
    return (*result, call_values) if for_selective else result


def calibration(z, probabilities):
    bins = np.minimum((probabilities * 10).astype(int), 9)
    return sum(abs((probabilities[mask] - z[mask]).sum()) for mask in (bins == i for i in range(10))) / z.size


def prediction_metrics(z, probability):
    truth_prob = np.where(z, probability, 1 - probability)
    return {"log_loss": -np.log(truth_prob).mean(), "brier": ((probability - z) ** 2).mean(),
            "ece": calibration(z, probability)}


def summarize(data, rho, output):
    y, h, z, _, groups, _, questions = data
    decisions, choices, predictions, counterfactual, reactive = output
    same_side = ~reactive
    changed = choices["standalone"] != choices["history"]
    gain = realized_reward(y, decisions["history"], rho) - realized_reward(y, decisions["standalone"], rho)
    nll0 = -np.log(np.where(z, predictions["standalone"], 1 - predictions["standalone"]))
    nll1 = -np.log(np.where(z, predictions["history"], 1 - predictions["history"]))
    improved = nll1.mean(axis=1) < nll0.mean(axis=1) - 1e-12
    fixed = utility(y, counterfactual, rho)
    return {
        "best_fixed_hindsight_utility": float(max(fixed)),
        "items": len(y), "questions": questions, "clusters": len(np.unique(groups)),
        "policy_utility": {k: float(utility(y, d, rho)) for k, d in decisions.items()},
        "candidate_prediction": {k: prediction_metrics(z, prob) for k, prob in predictions.items()},
        "raw_verdict_disagreement": float(np.mean(z[:, 0] != z[:, 1])),
        "terminal_disagreement": float(np.mean(counterfactual[:, 0] != counterfactual[:, 1])),
        "anchor_accept_terminal_disagreement": float(np.mean((counterfactual[:, 0] != counterfactual[:, 1])[h == 0])),
        "anchor_reject_terminal_disagreement": float(np.mean((counterfactual[:, 0] != counterfactual[:, 1])[h == 1])),
        "only_llama_correct": int(np.sum((counterfactual[:, 0] == y) & (counterfactual[:, 1] != y))),
        "only_mistral_correct": int(np.sum((counterfactual[:, 1] == y) & (counterfactual[:, 0] != y))),
        "same_side_candidate_fraction": float(same_side.mean()),
        "same_side_prediction_improvement_fraction": float(np.mean((nll1 < nll0 - 1e-12)[same_side])) if same_side.any() else None,
        "routing_switches": int(changed.sum()),
        "switches_better": int((changed & (gain > 0)).sum()),
        "switches_worse": int((changed & (gain < 0)).sum()),
        "switches_unchanged_loss": int((changed & (gain == 0)).sum()),
        "prediction_improved_routing_worsened": int((improved & (gain < 0)).sum()),
    }


def bootstrap_differences(data, output, rho, contrasts, replicates, rng):
    """Pair policies within each question cluster and keep family macro weights fixed."""
    y, _, _, _, groups, _, _ = data
    decisions = output[0]
    _, cluster = np.unique(groups, return_inverse=True)
    n = cluster.max() + 1
    counts = rng.multinomial(n, np.full(n, 1 / n), size=replicates)
    by_class = np.stack([np.bincount(cluster, y == label, minlength=n) for label in (0, 1)])
    denom = np.einsum("ij,kj->ik", counts, by_class)
    if (denom == 0).any():
        raise ValueError("Bootstrap sample missing a class")
    measurements = {}
    for better, worse in contrasts:
        if better not in decisions or worse not in decisions:
            continue
        delta = decisions[better].astype(float) - decisions[worse]
        by_delta = np.stack([np.bincount(cluster, delta * (y == label), minlength=n) for label in (0, 1)])
        rates = np.einsum("ij,kj->ik", counts, by_delta) / denom
        measurements[(better, worse)] = rates[:, 1] - rho * rates[:, 0]
    return measurements


def audit(data_dir, replicates):
    rng = np.random.default_rng(20261214)
    data = {name: load_family(data_dir, name) for name in FAMILIES}
    contrasts = [
        ("history", "standalone"), ("oracle", "static"), ("oracle", "anchor_only"),
        ("direct", "static"),
        ("direct", "history"), ("text_main", "history"), ("text_interaction", "history"),
        ("text_interaction", "text_main"), ("direct_text", "direct"),
        ("text_interaction", "direct_text"),
    ]
    report = {"candidates": MODELS, "bootstrap_replicates": replicates, "regimes": {}}
    for rho in COST_RATIOS:
        family_metrics = {}
        resampled = defaultdict(list)
        for family, dataset in data.items():
            predictions = replay(dataset, rho)
            family_metrics[family] = summarize(dataset, rho, predictions)
            for contrast, values in bootstrap_differences(
                dataset, predictions, rho, contrasts, replicates, rng
            ).items():
                resampled[contrast].append((family, values))

        summary = {}
        for (better, worse), distributions in resampled.items():
            contributing = [family for family, _ in distributions]
            estimates = [family_metrics[f]["policy_utility"] for f in contributing]
            boot = np.mean([values for _, values in distributions], axis=0)
            summary[f"{better}_minus_{worse}"] = {
                "families": contributing,
                "estimate": np.mean([row[better] - row[worse] for row in estimates]),
                "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
            }
        report["regimes"][str(rho)] = {"families": family_metrics, "contrasts": summary}
    sensitivity = {}
    for family, dataset in data.items():
        alternate = replay(dataset, 1.0, fusion_rule="or")
        y, _, _, _, _, _, _ = dataset
        decisions, _, _, counterfactual, _ = alternate
        sensitivity[family] = {
            "policy_utility": {name: float(utility(y, decision, 1.0)) for name, decision in decisions.items()},
            "best_fixed_hindsight_utility": float(max(utility(y, counterfactual, 1.0))),
        }
    report["or_fusion_sensitivity_at_rho_1"] = sensitivity
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    repo = Path(__file__).resolve().parents[1]
    parser.add_argument("--data-dir", type=Path, default=repo / "data")
    parser.add_argument("--output", type=Path, default=repo / "results" / "tables" / "cave_audit.json")
    parser.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    report = audit(args.data_dir, args.bootstrap)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
