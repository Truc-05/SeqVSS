# R-CMV feasibility on existing verifier logs

The replay uses 1,350 items across ARC, MMLU, CSQA, TruthfulQA, GSM8K, and MBPP. Each item has paired first verdicts from Qwen2.5-7B, Llama-3.1-8B, Mistral-7B, Llama-3.2-3B, Gemma-2-9B, and Mistral-Small-24B. Extra checkpoints come from separate runs joined on item IDs with label agreement. Gemma-2-9B is also the solver for the two natural-error datasets. The manuscript comparison uses checkpoint summaries and is a separate experiment.

Five outer folds group questions and duplicate natural-error texts. With Bayes fusion, inner held-out predictions score policies for calibration and the shared terminal rule is refit on all outer training questions. The OR replay uses a common fixed rule. A policy can accept without calling or use up to two distinct verifiers. Constrained selectors can randomize over policies to meet a common calibration ceiling. The static comparator enumerates first and second verifiers, including when to call a fixed second verifier after the first verdict. The adaptive comparator can choose a different second verifier for each first verdict. The conservative variants apply simultaneous calibration bootstrap bands to catches, false alarms, and calls. R-CMV switches from the conservative static policy when the estimated gain in penalized utility clears the simultaneous uncertainty screen.

## Main operating point

Balanced error costs, false-alarm ceiling 0.20, expected-call ceiling 1.50, and shared Bayes fusion. Rates weight the six families equally.

| Policy | Catch | False alarms | Expected calls | Utility | Families over FA ceiling |
|---|---:|---:|---:|---:|---:|
| Cost-aware GES | 0.819 | 0.276 | 1.108 | 0.543 | 5/6 |
| Constrained GES | 0.708 | 0.220 | 1.123 | 0.487 | 6/6 |
| Exhaustive static, point estimates | 0.730 | 0.224 | 1.479 | 0.506 | 6/6 |
| Adaptive, point estimates | 0.739 | 0.233 | 1.490 | 0.506 | 6/6 |
| Conservative static | 0.479 | 0.120 | 1.178 | 0.359 | 0/6 |
| Conservative adaptive before increment screen | 0.477 | 0.140 | 1.244 | 0.337 | 0/6 |
| R-CMV | 0.479 | 0.120 | 1.178 | 0.359 | 0/6 |

The adaptive point-estimate policy differs from its static counterpart by -0.0002 utility, paired question-cluster bootstrap 95% interval [-0.0093, 0.0087]. Conservative adaptive utility falls by 0.0218 relative to conservative static, interval [-0.0348, -0.0096]. The screen retains the conservative static option in all 54 settings formed by two fusion rules, three false-alarm weights, three false-alarm ceilings, and three expected-call ceilings. In this replay, R-CMV meets both observed ceilings in each family at all settings. The bootstrap bands are exploratory and these held-out rates do not certify population risk or a serving budget.

Under OR, a second verifier cannot change a reject. A controller seeing only the first binary verdict thus has one branch on which choosing a second verifier can change the decision. The static short-circuit comparator represents those choices. Under Bayes fusion both branches can matter, but the wider policy class gives no reliable utility improvement here.

## Headroom and observable features

A per-item oracle reaches catch 0.978 under shared Bayes fusion at the main ceilings. It sees the label and all paired verdicts before choosing the first verifier, so the ceiling is loose. The feature experiment fixes the first verifier to Qwen and assigns 1.50 calls in expectation to each operational policy. The oracle may use fewer calls. At balanced costs, GSM8K and MBPP average:

| Shared fusion | Static, accept first | Direct gain, verdict only | Direct gain, verdict plus text | Qwen-anchored oracle |
|---|---:|---:|---:|---:|
| OR | 0.448 | 0.448 | 0.397 | 0.840 |
| Bayes | 0.448 | 0.448 | 0.412 | 0.660 |

The feature replay compares utility at the common call quota without imposing a false-alarm ceiling. Features are visible question length, proposed answer length according to a simple local tokenizer, line count, numeric span count, and their interactions with the first verdict. Under OR, the text model changes utility by -0.051 relative to the verdict-only router with a paired interval of [-0.094, -0.009]. Under Bayes the change is -0.036 with interval [-0.073, 0.002]. In a separate oracle with the 0.20 false-alarm ceiling, two MBPP folds are infeasible when starting with Qwen and using these terminal rules, even with labels and paired verdicts available.

The oracle shows headroom. The observed verdict and answer-shape features do not provide reliable access to it, and uncertainty screening yields no win over a similarly conservative static policy. The logs lack token counts and include no verifier responses beyond the available parsed verdicts. Summed logged single-call durations are descriptive. End-to-end latency, matched token budgets, and transfer to a new solver need paired data. The local model cache lacks the full six-verifier pool. This feasibility result does not establish a manuscript contribution for R-CMV.

## Reproduction

Run the Python scripts from the repository root in an environment with NumPy and SciPy.

- scripts/evaluate_rcmv.py writes results/tables/rcmv_feasibility.json.
- scripts/probe_rcmv_features.py writes results/tables/rcmv_predictability.json.

The reported intervals use 5,000 paired question-cluster bootstrap draws and hold the fitted outer-fold policies fixed.
