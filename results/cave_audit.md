# CAVE feasibility audit

This exploratory audit replays the first logged Qwen2.5-7B verdict and one of the first logged Llama-3.1-8B or Mistral-7B verdicts on 1,350 existing items. The six families contribute 225 items each. All two-call policies consume exactly one additional verifier call. The one-call Qwen baseline is reported separately. The paper and its reported results remain as they were before the audit.

## Decision headroom at balanced costs

| Family | Qwen only | Static second verifier | Best fixed in hindsight | Direct router | Label-aware oracle |
|---|---:|---:|---:|---:|---:|
| ARC | .680 | .680 | .680 | .680 | .707 |
| MMLU | .447 | .360 | .420 | .400 | .587 |
| CSQA | .593 | .547 | .593 | .547 | .600 |
| TruthfulQA | .200 | .460 | .460 | .460 | .667 |
| GSM8K | .307 | .253 | .307 | .253 | .307 |
| MBPP | .380 | .347 | .367 | .347 | .380 |
| Six-family macro | .434 | .441 | .471 | .448 | .541 |
| GSM8K and MBPP macro | .343 | .300 | .337 | .300 | .343 |

Static selection picks a single second verifier per family and fold using only training data. The hindsight fixed reference chooses a verifier per family using evaluation labels. The oracle chooses per item with access to the true label and both unobserved verdicts. It bounds this two-candidate decision problem under the shared terminal rule. Both hindsight references are diagnostics.

At balanced costs, the oracle exceeds the train-selected static policy by **+.100** with a paired question-clustered 95% interval of **[+.075, +.126]**. Against the hindsight fixed reference, its point gain is **+.070**. Direct routing from family and Qwen's verdict improves on the train-selected static policy by **+.007** with interval **[−.004, +.018]**. At the family level, the candidates' raw verdicts disagree on 33.5% of items on average, while their final decisions differ on 11.4%.

Fusion changes the actionable headroom. At balanced costs on GSM8K and MBPP, the oracle under the shared Bayes rule reaches .343, matching one-call Qwen. Under fixed OR, the natural-error oracle reaches .453, while the held-out static and direct routers both score .237. This preserves a potential opportunity under OR, with a sizable gap between available and predicted gains.

## Better verdict prediction and routing

| False-alarm weight | History minus standalone utility | Paired 95% interval |
|---:|---:|---:|
| .25 | −.003 | [−.007, +.001] |
| .50 | +.008 | [−.003, +.019] |
| 1.00 | −.031 | [−.047, −.016] |
| 2.00 | −.008 | [−.029, +.011] |

At balanced costs the history predictor improves macro candidate log loss from .545 to .531, Brier score from .181 to .175, and ten-bin ECE from .051 to .045. ECE is descriptive and varies across families. The learned shared fusion rule stays on the same side of its decision threshold for either possible verdict in **73.4%** of item–candidate pairs. Utility can stay unchanged in those cells even when predicted probabilities improve.

Of 140 candidate switches, 4 improve realized loss, 25 worsen it, and 111 leave it unchanged. CSQA contributes 12 of the 25 harmful switches. None of the 25 harmful switches also improves the item's average candidate log loss in this rerun. The observed mismatch is between the aggregate predictive metric and decision utility.

The manuscript replay reproduces .464 versus .431 and 12.2% switching with its original folds and tie handling. The stricter audit groups three whitespace-equivalent MBPP answers in one fold and uses a 1e-12 numerical tolerance for action-value ties. This gives .462 versus .431 and 10.4% switching; the other four MCQA utility values and both likelihood scores remain consistent with the earlier result to three decimals.

The cost sweep separates distinct balanced-utility objectives. Under the implied cost model, prevalence and the false-alarm-to-miss cost ratio combine into the effective false-alarm weight. This replay has no independently sampled deployment population with which to test a prevalence shift.

## Can observed features predict useful complementarity?

The two natural-error families have local prompts and proposed answers. The audit uses log-scaled question length, candidate answer token count from a local tokenizer based on words and punctuation, and candidate answer line count. Fitting uses the labeled development portion of each fold and only the same inference-visible features for both learned routers. Gold answers, parsed correctness, test outcomes, IDs, and candidate verdicts are excluded from router inputs.

| GSM8K and MBPP macro at balanced costs | Utility |
|---|---:|
| History likelihood | .300 |
| History likelihood + text main effects | .310 |
| History likelihood + text main effects and anchor–text interaction | .323 |
| Direct action-value router with the same text and anchor features | .333 |
| One-call Qwen | .343 |
| Two-call label-aware oracle with the shared Bayes rule | .343 |

The anchor–text interaction raises utility by **+.013** over text main effects alone, interval **[−.004, +.036]**, and scores **−.010** relative to the direct text router, interval **[−.027, .000]**. It also loses .050 to the direct text router at weight .50, interval **[−.086, −.013]**. These simple features offer some predictive signal but give no clear utility advantage to the likelihood-interaction architecture. The result is limited to two families and these length-based features.

## Scope and next experiment

- The main comparison fixes learned Bayes fusion across all two-call policies within each fold. The OR sensitivity fixes OR fusion instead. All predictions are question-grouped out of fold. Natural-error variants with whitespace-equivalent question or proposed answer text share a fold. The checked-in MCQA verdict logs expose source IDs without full prompts or proposed answers, so MCQA uses source-ID grouping and anchor-only features.
- The intervals use 5,000 paired cluster resamples within each family and average the families equally. They condition on the out-of-fold predictions and do not refit models in each resample. These are exploratory intervals across reused data, without an unseen solver or separately held-out domain.
- Equal call counts do not establish equal latency or token cost. The replay neither measures end-to-end serving costs nor tests utility-calibrated CAVE, checkpoint-summary CMV-SDSE, or compute-matched GES.

The immediate follow-up is an early headroom and predictability screen under multiple terminal rules, allowing stop as a first-class action, on a new natural-error solver split with stronger inference-visible features. Use the direct router as the benchmark to beat before committing to a more complex conditional interaction.

Reproduce from the repository root with `python scripts/audit_cave.py` in an environment with NumPy. Per-family, per-regime metrics are in `results/tables/cave_audit.json`.

## Follow-up: allow stopping and match budgets

The selective replay keeps the same six families and first verdicts. Each router ranks the held-out items under a fixed expected call quota per family and fold. At the cutoff, the calculation integrates uniform randomization between tied scores. The direct router learns training-set utility gain; likelihood routers score their candidate under shared fusion. No evaluation label is used by a deployable scorer. The cap oracle alone sees the label and both verdicts, and only spends calls with positive realized gain. Under the OR sensitivity, stopping returns the raw Qwen verdict, so adding a call after a Qwen reject cannot change the decision.

At balanced costs and 1.5 expected calls, the six-family utility is .446 for the standalone likelihood, .418 for the history-conditioned likelihood, .427 for direct gain, and .441 for accept-first allocation of a training-selected verifier. The history–standalone paired difference is −.028 [−.049, −.006]. On GSM8K and MBPP, the Bayes-fusion capped oracle reaches .350 versus .343 for stopping after Qwen. Fixed OR creates substantially more oracle headroom, but learned policies in this replay do not exploit it at balanced costs. Results across all quotas and cost ratios are in `results/tables/selective_verification.json`.

The question-grouped checkpoint-summary audit gives a separate result. CMV relative to unpenalized GES at balanced costs is +.002 [−.011, +.016]. GES with the same compute penalty selects the identical set in every fold and cost regime. In this replay, proxy-capped GES and exhaustive static selection under each fold's CMV cap also match its held-out utility. The cap sums median per-checkpoint latency proxies, normalized by the fastest checkpoint in that family. This is a proxy-budget comparison rather than matched end-to-end inference. The per-family results are in `results/tables/checkpoint_selection_audit.json`.

Run `python scripts/audit_selective_verification.py` and `python scripts/audit_checkpoint_selection.py` from the repository root. The latter requires the repository analysis dependencies. These follow-ups are included in the revised empirical framing. None evaluates a new solver: both natural-error caches use Gemma-2-9B and the configured local inference service did not answer.
