"""Risk-constrained replay on the six paired first-call verifier datasets."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, kron, vstack

from audit_cave import FAMILIES, MODELS, NATURAL, fold_id, group_questions, json_lines, text_inputs


RUNS = {"cross_family_3": MODELS, "same_family": ("llama32_3b",),
        "same_model_gemma": ("gemma2_9b",), "same_model_mistral24b": ("mistral_small_24b",)}
POOL = tuple(m for models in RUNS.values() for m in models)
RHOS = (.5, 1., 2.)
ALPHAS = (.10, .20, .30)
BUDGETS = (1.25, 1.50, 1.75)
STOP = -1
PRICE = .10
POLICIES = [(STOP, STOP, STOP)] + [
    (anchor, accept, reject)
    for anchor in range(len(POOL))
    for accept, reject in product([STOP, *(m for m in range(len(POOL)) if m != anchor)], repeat=2)
]
INDEX = {policy: i for i, policy in enumerate(POLICIES)}
SINGLES = [INDEX[a, STOP, STOP] for a in range(len(POOL))]
STATIC = [i for i, (_, b, c) in enumerate(POLICIES) if b == c or STOP in (b, c)]
NAMES = ("single", "cost_aware_ges", "constrained_ges", "static", "adaptive",
         "risk_static", "risk_adaptive", "r_cmv")
CONTRASTS = (("r_cmv", "risk_static"), ("r_cmv", "constrained_ges"),
             ("r_cmv", "cost_aware_ges"), ("adaptive", "static"),
             ("risk_adaptive", "risk_static"), ("r_cmv", "risk_adaptive"))


def load(root, family):
    derived = root / "replay_inputs" / f"first-calls-{family}.npz"
    if derived.is_file():
        with np.load(derived, allow_pickle=False) as data:
            if tuple(data["pool"]) != POOL:
                raise ValueError(f"Verifier ordering differs in {derived}")
            return tuple(data[key] for key in ("labels", "votes", "seconds", "groups", "folds"))
    folder = root / "raw_cascade_runs" / f"{FAMILIES[family]}__ctx_truncate"
    records = []
    for mode, models in RUNS.items():
        path, = folder.glob(f"*__{mode}__{mode}.jsonl")
        found = {}
        for row in json_lines(path):
            key, label = row["item_id"], row["ground_truth_is_error"]
            if key in found or type(label) is not bool or key.rsplit("#", 1)[1] != ("err" if label else "ok"):
                raise ValueError(f"{path}: invalid replay item {key}")
            first = [min((g for g in row["gates"] if g["verifier_id"] == m),
                         key=lambda g: g["gate_index"]) for m in models]
            if any(type(g["accepted"]) is not bool or not np.isfinite(g["latency_seconds"])
                   or g["latency_seconds"] <= 0 for g in first):
                raise ValueError(f"{path}: invalid first verdict or latency for {key}")
            found[key] = label, [not g["accepted"] for g in first], [g["latency_seconds"] for g in first]
        records.append(found)
    if any(a.keys() != records[0].keys() for a in records):
        raise ValueError(f"{family}: mismatched verifier coverage")
    y, x, latency, questions = [], [], [], []
    for key in records[0]:
        parts = [r[key] for r in records]
        if len({p[0] for p in parts}) != 1:
            raise ValueError(f"{family}: label mismatch for {key}")
        y.append(int(parts[0][0]))
        x.append([vote for _, votes, _ in parts for vote in votes])
        latency.append([t for _, _, times in parts for t in times])
        questions.append(key.rsplit("#", 1)[0])
    groups = np.array(questions)
    if family in NATURAL:
        cache = text_inputs(root, family, questions)
        if any(cache[q][2] != label for q, label in zip(questions, y)):
            raise ValueError(f"{family}: solver cache label mismatch")
        groups = group_questions(questions, cache)
    return np.array(y), np.array(x, dtype=int), np.array(latency), groups, np.array([fold_id(g) for g in groups])


def terminal(y, x, train, rho, fusion):
    """Supply every selector with the same calibration-fitted terminal rule."""
    stop = np.tile([False, True], (len(POOL), 1))
    pair = np.broadcast_to(np.logical_or.outer([False, True], [False, True]),
                           (len(POOL), len(POOL), 2, 2)).copy()
    if fusion == "or":
        return stop, pair
    class_masks = [train & (y == i) for i in range(2)]
    for a, h in product(range(len(POOL)), range(2)):
        past = x[:, a] == h
        p = [(np.count_nonzero(k & past)+1)/(k.sum()+2) for k in class_masks]
        stop[a, h] = p[1] > rho*p[0]
        for b, z in product(range(len(POOL)), range(2)):
            event = past & (x[:, b] == z)
            p = [(np.count_nonzero(k & event)+1)/(k.sum()+4) for k in class_masks]
            pair[a, b, h, z] = p[1] > rho*p[0]
    return stop, pair


def potential(x, seconds, rule):
    """Replay each predeclared policy. Skip a call if neither reply can change the stop verdict."""
    stop, pair = rule
    out = np.zeros((3, len(x), len(POLICIES)))
    decisions, calls, latency = out
    for i, (a, b, c) in enumerate(POLICIES[1:], 1):
        h = x[:, a]
        decisions[:, i] = stop[a, h]
        calls[:, i] = 1
        latency[:, i] = seconds[:, a]
        for past, candidate in enumerate((b, c)):
            if candidate != STOP and np.any(pair[a, candidate, past] != stop[a, past]):
                match = h == past
                decisions[match, i] = pair[a, candidate, past, x[match, candidate]]
                calls[match, i] += 1
                latency[match, i] += seconds[match, candidate]
    return out


def weights(groups, n, rng):
    _, inv = np.unique(groups, return_inverse=True)
    size = inv.max()+1
    return rng.multinomial(size, np.full(size, 1/size), size=n)[:, inv].astype(float)


def rates(y, outputs, w=None):
    decision, calls, latency = outputs
    if w is None:
        return np.stack((decision[y == 1].mean(axis=0), decision[y == 0].mean(axis=0),
                         calls.mean(axis=0), latency.mean(axis=0)))
    e, f = w[:, y == 1], w[:, y == 0]
    return np.stack((e @ decision[y == 1]/e.sum(axis=1, keepdims=True),
                     f @ decision[y == 0]/f.sum(axis=1, keepdims=True),
                     (w @ calls)/w.sum(axis=1, keepdims=True),
                     (w @ latency)/w.sum(axis=1, keepdims=True)))


def conservative(point, boot, rho, clean_groups):
    """Joint exploratory bands for constraints and the penalized utility increment."""
    center = np.vstack([-point[0], point[1], point[2], point[0]-rho*point[1]-PRICE*point[2]])
    draws = np.stack([-boot[0], boot[1], boot[2], boot[0]-rho*boot[1]-PRICE*boot[2]])
    scale = np.maximum(draws.std(axis=1), 1e-12)
    standardized = (draws-center[:, None])/scale[:, None]
    standardized[3] = np.abs(standardized[3])
    radius = np.quantile(standardized.max(axis=(0, 2)), .95)*scale
    upper = center + radius
    result = point.copy()
    result[:3] = upper[:3]*np.array([-1, 1, 1])[:, None]
    # An empirical zero must not get a zero risk margin. The group-level
    # zero-event bound is a conservative floor for this bootstrap screen.
    no_observed_fa = point[1] == 0
    zero_event = -np.expm1(np.log(.05/len(POLICIES))/clean_groups)
    result[1, no_observed_fa] = np.maximum(result[1, no_observed_fa], zero_event)
    result[:, 0] = 0
    lower_j, upper_j = center[3]-radius[3], upper[3].copy()
    lower_j[0] = upper_j[0] = 0
    return result, lower_j, upper_j


def choose(metrics, choices, alpha, budget):
    r, fa, calls, _ = metrics[:, choices]
    problem = linprog(-r, A_ub=[fa, calls], b_ub=[alpha, budget],
                      A_eq=np.ones((1, len(choices))), b_eq=[1], bounds=(0, 1), method="highs")
    if not problem.success:
        raise RuntimeError(problem.message)
    mixture = np.zeros(len(POLICIES))
    mixture[choices] = problem.x
    return mixture


def greedy(train, rho, price):
    catch, fa, calls, _ = train
    score = catch-rho*fa-price*calls
    a = max(range(len(POOL)), key=lambda i: score[SINGLES[i]])
    second = [INDEX[a, b, b] for b in range(len(POOL)) if b != a]
    return max([0, SINGLES[a], *second], key=lambda i: score[i])


def oracle(y, test, alpha, budget):
    """Label-aware upper bound, allowed to pick a policy separately for each item."""
    # Merge identical outcomes at the cheapest number of calls; at most two outcomes per item.
    decisions, calls, _ = test
    price = np.column_stack([
        np.where(decisions == verdict, calls, np.inf).min(axis=1) for verdict in (0, 1)
    ])
    n = len(y)
    rejected = np.tile([0, 1], n)
    cap = [alpha, budget]
    cost = price.ravel()
    available = np.isfinite(cost)
    upper = vstack((kron(eye(n), np.ones(2)),
                    csr_matrix((rejected*np.repeat(y == 0, 2)/np.count_nonzero(y == 0))[None]),
                    csr_matrix((np.where(available, cost, 0)/n)[None])), format="csr")
    result = linprog(-rejected*np.repeat(y == 1, 2)/np.count_nonzero(y == 1),
                     A_ub=upper, b_ub=np.r_[np.ones(n), cap],
                     A_eq=kron(eye(n), np.ones(2)), b_eq=np.ones(n),
                     bounds=list(zip(np.zeros(2*n), available.astype(float))), method="highs")
    if result.status == 2:
        return None
    if not result.success:
        raise RuntimeError(result.message)
    return -result.fun


def replay(data, rho, fusion, draws, rng):
    y, x, latency, groups, folds = data
    settings = list(product(ALPHAS, BUDGETS))
    outcomes = {d: np.zeros((3, len(y), len(NAMES))) for d in settings}
    upper, sizes = [], []
    for fold in np.unique(folds):
        held = folds == fold
        learn = ~held
        inner = np.zeros((3, learn.sum(), len(POLICIES)))
        for fold_inner in np.unique(folds[learn]):
            val = folds[learn] == fold_inner
            rules = terminal(y, x, learn & (folds != fold_inner), rho, fusion)
            inner[:, val] = potential(x[learn][val], latency[learn][val], rules)
        test = potential(x[held], latency[held], terminal(y, x, learn, rho, fusion))
        train = rates(y[learn], inner)
        boot = rates(y[learn], inner, weights(groups[learn], draws, rng))
        robust, lower_j, upper_j = conservative(train, boot, rho, len(set(groups[learn & (y == 0)])))
        ges = np.zeros(len(POLICIES))
        ges[greedy(train, rho, PRICE)] = 1
        frontier = sorted({0, *SINGLES, *(greedy(train, rho, p) for p in (0., PRICE, .25, .5, 1.))})
        if rho == 1:
            bound = oracle(y[held], test, .20, 1.50)
            if bound is None:
                raise RuntimeError("Unrestricted oracle must be feasible via accept without a call")
            upper.append(bound)
            sizes.append(int(y[held].sum()))
        for alpha, budget in settings:
            risk_static = choose(robust, STATIC, alpha, budget)
            risk_adaptive = choose(robust, list(range(len(POLICIES))), alpha, budget)
            # The wider class must show a supported increase in total utility
            # before replacing the robust static option.
            supported = lower_j @ risk_adaptive > upper_j @ risk_static + 1e-9
            mixture = np.column_stack([
                choose(train, [0, *SINGLES], alpha, budget),
                ges,
                choose(train, frontier, alpha, budget),
                choose(train, STATIC, alpha, budget),
                choose(train, list(range(len(POLICIES))), alpha, budget),
                risk_static, risk_adaptive, risk_adaptive if supported else risk_static,
            ])
            outcomes[alpha, budget][:, held] = test @ mixture
    return outcomes, float(np.average(upper, weights=sizes)) if sizes else None


def summary(point, boot, alpha, budget, rho):
    p, sim = point.mean(axis=0), boot.mean(axis=0)
    u, u_sim = p[0]-rho*p[1], sim[0]-rho*sim[1]
    j, j_sim = u-PRICE*p[2], u_sim-PRICE*sim[2]
    policies = {
        name: {**dict(zip(("catch", "fa", "expected_calls", "summed_logged_seconds"), p[:, i].tolist())),
               "utility": float(u[i]), "net_utility": float(j[i]),
               "fa_ci95": np.quantile(sim[1, :, i], [.025, .975]).tolist(),
               "families_fa_over_cap": int(np.sum(point[:, 1, i] > alpha+1e-9)),
               "families_calls_over_cap": int(np.sum(point[:, 2, i] > budget+1e-9))}
        for i, name in enumerate(NAMES)
    }
    contrasts = {}
    for left, right in CONTRASTS:
        a, b = NAMES.index(left), NAMES.index(right)
        contrasts[f"{left}_minus_{right}"] = {
            key: {"difference": float(est[a]-est[b]), "ci95": np.quantile(dist[:, a]-dist[:, b], [.025, .975]).tolist()}
            for key, est, dist in (("catch", p[0], sim[0]), ("utility", u, u_sim), ("net_utility", j, j_sim))
        }
    return {"policies": policies, "contrasts": contrasts}


def evaluate(root, calibration_draws, bootstrap_draws):
    rng = np.random.default_rng(20261214)
    data = [load(root, f) for f in FAMILIES]
    groups = [tuple(range(len(data))), tuple(i for i, f in enumerate(FAMILIES) if f in NATURAL)]
    for data_set in data:
        for fold in np.unique(data_set[4]):
            if len(set(data_set[0][data_set[4] == fold])) != 2:
                raise ValueError("Each outer fold must contain both labels")
    resample = [weights(d[3], bootstrap_draws, rng) for d in data]
    report = {"models": POOL, "items": dict(zip(FAMILIES, [len(d[0]) for d in data])),
              "alphas": ALPHAS, "budgets": BUDGETS, "rho": RHOS,
              "calibration_draws": calibration_draws, "paired_draws": bootstrap_draws, "results": {}}
    for fusion, rho in product(("or", "bayes"), RHOS):
        runs = [replay(d, rho, fusion, calibration_draws, rng) for d in data]
        regime = report["results"][f"{fusion}:{rho}"] = {}
        for alpha, budget in product(ALPHAS, BUDGETS):
            policies = [r[0][alpha, budget] for r in runs]
            point = np.stack([rates(d[0], p) for d, p in zip(data, policies)])
            boot = np.stack([rates(d[0], p, w) for d, p, w in zip(data, policies, resample)])
            entry = regime[f"{alpha}:{budget}"] = {}
            for name, indices in zip(("all", "natural"), groups):
                ix = list(indices)
                entry[name] = summary(point[ix], boot[ix], alpha, budget, rho)
                if rho == 1 and (alpha, budget) == (.20, 1.50):
                    entry[name]["label_aware_oracle_catch"] = float(np.mean([runs[i][1] for i in ix]))
        print(f"Finished {fusion} at rho={rho}", flush=True)
    return report


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=root / "data")
    parser.add_argument("--output", type=Path, default=root / "results/tables/rcmv_feasibility.json")
    parser.add_argument("--calibration-draws", type=int, default=300)
    parser.add_argument("--paired-draws", type=int, default=5000)
    args = parser.parse_args()
    if min(args.calibration_draws, args.paired_draws) < 2:
        parser.error("Use at least two bootstrap draws")
    result = evaluate(args.data_dir, args.calibration_draws, args.paired_draws)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
