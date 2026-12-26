# Dependent verifier execution study

The revised manuscript reports completed evidence for repeated-call dependence, decision-relevant complementarity, and quality-constrained execution. The sequential policy with population risk certification remains a research candidate.

| Review item | Evidence and decision |
| --- | --- |
| E1. Dependence | The six paired benchmark families now have separate miss and false-alarm summaries for repeated calls and paired checkpoint comparisons. The original seven-family effective-evidence result remains. Prompt variation and the separation of latent difficulty from conditional call dependence require a crossed experiment. |
| E2. Complementarity | The report contains all 30 ordered first-call pairs per family with residual denominators and paired question-cluster intervals for increments. Residual and standalone rankings use the same 0.050 calibration cap on new false alarms in a separate held-out replay. They give identical held-out rates in four families and mixed results in GSM8K and MBPP. |
| E3. Sequential baselines | Existing results cover exhaustive fixed orders, fixed full-panel OR, AND and strict majority, exact verdict-dependent ordering, greedy OR, deterministic panel selection and the randomized allocation. The four-checkpoint scheduler saves 1.6% logged time against exhaustive fixed order under strict majority and ties it under OR. This is an ordering control that preserves every terminal verdict. Comparisons with a new sequential policy, Zhu-style judge roles, and BAVAR-inspired acquisition remain open. |
| Robust allocation | Tightening the LP with simultaneous absolute catch and false-alarm bounds makes all 30 family-fold screens infeasible across all four tested margins, through five percentage points. The minimum common slack ranges from 9.0 to 20.7 percentage points, with a median of 15.0. This concerns a specific conservative screen. |
| Oracle gate | Qwen-first clairvoyance saves 58.3% logged time across six families and 65.7% on the two natural-error families when required to preserve the reference verdict on every item. With zero class margins, the corresponding upper bounds are 63.4% and 69.4%. Verdict, label and duration lookahead are unavailable during execution. |
| Certification gate | A conservative paired harm test at a two-percentage-point margin needs at least 183 fresh independent questions per class when no harms are observed. The archived family folds inspected have 6–15 clean and 23–35 error groups. Fold-based results from the reused archive do not provide independent certification. |
| E4. Live deployment | The existing local pilot establishes 19.2% wall-time savings from exact OR execution with identical outcomes. The live randomized allocation saves 36.9% against short-circuit OR and loses 7.1 percentage points of catch, beyond the planned margin. No sequential policy has been locked or measured live. |
| Reproducibility | The replay script and machine-readable JSON are in this workspace. The public benchmark IDs are in the paired raw logs. The existing solver caches support one out-of-pool error source for math and code. A genuinely unseen solver and fresh certification questions remain to be collected. |

## Reproduce the completed comparisons

From CMV-SDSE, using the project Python environment:

```sh
python scripts/audit_verifier_headroom.py --bootstrap 5000
python scripts/evaluate_exact_verifier_scheduling.py --bootstrap 5000
```

The headroom analysis validates one-to-one joins and binary first verdicts through the shared replay loader. It uses the same question groups and fold assignment as the paired panel comparisons. For the full-menu oracle, the static order of each panel is learned from training durations. For the Qwen-first oracle, all orders starting with Qwen are available to the clairvoyant selector. Both report logged durations. The latter defines the bounds quoted in the manuscript.

## Design for an independent follow-up

- Freeze a source-question manifest with disjoint development, calibration, certification and final timing cohorts. Assign normalized duplicates to one group and lock the solver held out for transfer before generating any answers. Select one observation per class and source question for exact binomial certification, or predetermine a cluster-valid analysis for repeated observations from a question.
- Cross prompts within checkpoint and item with fixed prompt IDs, fresh seeds and randomized execution order. Estimate class-specific item effects and residual dependence under explicit modeling assumptions. Keep natural errors distinct from controlled wrong options.
- Use development data to fit history-conditioned verdict distributions and acquisition costs. After observing which histories have support, compare bounded-horizon policies with and without conditioning on prior verdicts, and compare separate risk targets with a weighted-utility policy. Carry the reference and optimized fixed order through every comparison. Match verifier, prompt and feature access for the role-conditioned and history-router controls. Reproductions of external methods require their original assumptions and signals.
- Lock one candidate and its reference before the certification cohort. Under the conservative paired procedure, the criterion is a one-sided 97.5% upper bound of at most 0.020 in each class on reference-correct decisions changed to errors. At 0.005 true harm, the design calculation gives 581 questions per class for at least 90% power in each class. Treat subgroup guarantees as separate claims. A relative certificate alone does not establish that the reference meets an absolute deployment requirement.
- If the candidate passes certification, run the same locked policy on local Ollama against the strongest comparator. Use at least three model families across math, code and knowledge, with prompts and quantizations fixed. Interleave warm runs and measure controlled cold starts separately. Pair by question and record verdicts, calls, prompt and output tokens, elapsed time and errors. Report mean, p50, p95, calibration and loading overhead separately. Test the 20% latency target as a research objective and report savings with paired intervals even if it is missed.

The current gate supports further development on archived data. It does not support a certified or superior live policy claim.

## Matched-pair revision

The matched comparison uses 1,350 shared items and two paired observations per item in every row. Two repeat controls use the same Llama-3.1-8B anchor slots as the corresponding mixed-checkpoint comparisons. Each comparison uses four recorded calls in total to form its two illustrative pairs. The analysis uses the same class-conditional phi estimator for each row. It conditions on the error class and pools across source questions, so correlations can include latent item difficulty. Call positions are those in the archived schedule.

With this design, the Qwen and Mistral follow-ups both yield a mean false-alarm correlation of 0.233 to three decimals. Relative to Qwen, Mistral adds 4.2 percentage points of catch and 19.3 points of false alarms. At equal error costs, Mistral loses 0.152 utility across all six families and 0.057 on math and code. Ignoring compute, Mistral has higher estimated utility only when the false-alarm-to-miss cost weight is below 0.216. This is an exploratory break-even estimate for these two follow-ups, not a portable threshold. Reproduce with `python scripts/evaluate_matched_verifier_pairs.py --bootstrap 5000`.

The extended local runner accepts explicit sample sizes, excludes prior run IDs and normalized duplicate questions, and has a planning mode without inference:

```sh
python scripts/run_live_ollama_quality.py --plan-only \
  --calibration-per-label 24 --heldout-per-label 60 \
  --exclude-run results/tables/ollama_live_quality_latency_calls.jsonl
```

Under the original cache and after excluding the archived and pilot questions, planning finds 1,135 clean GSM8K items and 164 clean MBPP items, with zero fresh error items in either benchmark. The pilot manifest still reproduces exactly. An independent follow-up therefore requires generating new labeled natural errors from a reserved local solver on questions excluded from the old runs. The proposed 24 calibration and 60 held-out questions per label per family is an expanded engineering evaluation, separate from a powered risk certificate.

## Reviewer closeout

- The abstract scopes the effective sample size to erroneous answers. The methods distinguish the repeated-call Beta–Binomial intraclass parameter from the pooled binary correlation on matched pairs.
- The matched-pair table reports conditional follow-up rejects alongside full-class increments. In the clean class, the observed 0.193 Mistral–Qwen gap equals a 0.199 difference in the product of the marginals minus a 0.006 difference in reject covariance. The decomposition describes the observed pairs and is not a causal attribution.
- The replay uses directional non-inferiority comparisons with a 0.020 allowable catch loss and a 0.020 allowable false-alarm increase. The warm pilot reports the catch degradation and verifies identical configured panels, executed call order, individual verdicts and terminal verdicts for mixture and best fixed on all 56 items. The measured 0.038 second difference between those conditions has a paired 95% interval of −0.030 to 0.106 seconds.
- The main figures now show the observed follow-up example and the evaluation workflow. The full historical CMV-SDSE controller remains in the appendix. The context comparison is reported as a control.
- The local reproducibility supplement includes derived paired input arrays, timing logs, scripts, configurations and reference outputs. Fresh extraction reproduced the matched-pair, quality-constrained, exact-ordering and live comparisons. No repository or data were published in this revision.

## Adaptive-policy revision

The new empirical solver optimizes action mass on 233 unordered partial verdict assignments. It uses 770 state–action variables, compared with 2,730 for the corresponding order-preserving expansion. The objective charges logged duration for each acquired call, and separate catch and false-alarm constraints act on terminal decisions. A two-verifier exhaustive enumeration reproduced its exact empirical optimum at four target settings.

The portfolio-guarded policy saves 15.2% versus greedy OR, 4.6% versus exhaustive deterministic selection, and 0.58% versus the strongest catch-priority static allocation while meeting both exploratory margins in held-out replay. On the two natural-error families its savings interval crosses zero. The unguarded policy saves more time against the static allocation and exceeds its false-alarm margin. The new policy has not been timed live or certified on an independent test set. The appendix and reproducibility bundle now document and reproduce both new evaluations from derived inputs.

The matched-pair revision supplies paired intervals for both correlations and conditional rates, an all-candidate comparison conditioned on anchor and task, and a marginal-rate adjustment. The 360-comparison screen found no match within three or five points on both standalone rates. The repeat-order check compares gates 1–10 and 41–50 on identical complete error traces. The submission draft excludes the old theory and topology sections. Their supporting code and archived results are kept in the workspace.

## Matched adaptive controls and independent evaluation

- The guarded occupancy policy and both one-step controls use the same six verifiers, horizon, archive, question folds and empirical quality constraints. The LP saves 0.035% versus the one-step value-of-information mixture (paired 95% CI −0.082% to +0.155%). The one-step CMV mixture reproduces static replay outcomes. The jointly estimated cost objective saves 0.062% versus a product objective when both use the same empirical feasible region and class-average durations. These estimates condition on fitted policies.
- The default guarded joint policy visits no unseen states and uses no majority fallback on 1,350 held-out items. Support thresholds of five and ten yield 0.004% and 0.014% majority fallback, respectively, under expected randomized execution. The threshold-ten policy is slower.
- The frozen Ollama plan contains the two policies, checkpoint tags, code and training-input digests, fallback, and evaluation margins. Plan mode found 1,135 eligible clean GSM8K and 164 clean MBPP items and zero eligible error items in both families. The local model store is missing `llama3.1:8b`, `mistral:7b`, `gemma2:9b` and `mistral-small3.1:24b`. Policy execution and metric calculation were exercised with simulated model replies. There are no new Ollama measurements or independent confirmation results.

## Revision after the 12:11 review

- The beta–binomial ESS is a population-mean design-effect estimand. The new majority analysis uses 1,408 unique complete Qwen2.5-7B records, exact averaging over uniformly random call orders, recorded prefixes, and 5,000 source-question resamples. From 5 to 50 calls, macro catch changes by −0.0020 and utility by −0.0019 while adding 11.55 logged seconds. The GSM8K all-position false-accept trend is +0.008 with 95% CI [−0.005, 0.021].
- The 180-pair decomposition supplies paired cluster intervals for all marginal products and covariance corrections. The correction changes 69 out of 180 held-out ranking choices. Joint ranking versus the marginal-product ranking has an estimated utility change of +0.009 with an interval crossing zero.
- The representation proposition moved into the method, while its proof stays in the appendix. Synthetic solver benchmarks record state growth, fit time and worker RSS. The 240 resampled archives rebuild both calibration and policy selection; the reselected LP versus VOI has a median 0.757% time saving and a central refit range of [0.054%, 2.117%]. This sensitivity result is not independent confirmation and does not replace the original-data estimate of 0.035%.
- Live execution specifications now include frozen three- and six-verifier stages and the same one-step VOI comparator. Both stages were smoke-tested with simulated replies. No fresh, adjudicated errors remain in the local caches for the two specified families, and Llama-3.1-8B and Mistral-7B are absent from the local store. The staged live protocol and unresolved hardware metadata accompany the bundle separately.
