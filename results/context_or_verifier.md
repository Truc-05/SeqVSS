# Change the context or change the verifier?

## Paired replay

MAST 3.1 and 3.2 supply 120 trace–failure-mode pairs with four matched verdicts. Four trace IDs occur under both failure modes, so inference uses 116 unique trace clusters. Each primary pair has 16 matched gate indices and seeds. The same-model Qwen context control for MAST 3.3 has 58 unambiguous trace IDs and 49 matched replay seeds per trace after excluding one duplicated ID. MAST 3.3 has no full Mistral context pair.

The four cells use Qwen2.5-7B and Mistral-7B under the archived truncation and evidence-preserving compression conditions. The compression changes which parts of the original trace enter the prompt. The archived logs do not provide the rendered prompts, so the comparison cannot verify that the added context actually includes the evidence needed on a specific trace. Different verifier pools were run separately. For Mistral with evidence-preserving context, the primary uses the same-model run. The sensitivity uses the diverse-pool run on its eight matched seeds per trace. These two sources are not interchangeable.

## Four-cell comparison

Primary macro averages over MAST 3.1 and 3.2 at balanced costs.

| Verifier and context | Catch | False alarms | Utility |
|---|---:|---:|---:|
| Qwen, truncated | 0.056 | 0.073 | -0.017 |
| Qwen, evidence-preserving | 0.043 | 0.041 | 0.002 |
| Mistral, truncated | 0.317 | 0.395 | -0.078 |
| Mistral, evidence-preserving | 0.297 | 0.364 | -0.067 |

Changing Qwen context moves utility by +0.020 with a paired trace-cluster 95% interval of [-0.026, 0.076]. Its catch changes by -0.013 and its false-alarm rate by -0.033. Under the same seed, changing Qwen context catches none of the 1,208 trace–seed blocks that Qwen misses with truncation in these two failure modes. The blocks are repeated probes within traces. Switching to Mistral with the truncated context raises catch by 0.261 and false alarms by 0.322. The difference-in-differences in balanced utility is -0.009, interval [-0.087, 0.067]. MAST 3.3 alone shows a Qwen context utility change of +0.023, interval [-0.023, 0.070].

## Can an action selector improve the decision?

The replay starts with the truncated Qwen verdict and uses shared OR fusion. Four subsequent actions are available: repeat Qwen under truncation, use the evidence-preserving Qwen verdict, switch to Mistral under truncation, and switch to Mistral with evidence-preserving context. The repeat arm uses the next recorded Qwen seed. Cost-aware greedy selection and the fixed-action comparator receive all four options. The adaptive router predicts realized utility gain using system and benchmark names from the task brief and only calls after a Qwen accept. Each fixed-depth policy receives an expected quota of 1.50 calls per trace–seed block. The constrained policies can spend less by stopping. Their mixtures are selected on calibration with a false-alarm ceiling of 0.20. The adaptive mixture uses inner trace-grouped predictions for calibration.

| Primary held-out result | Static comparator | Adaptive | Paired difference and 95% interval |
|---|---:|---:|---:|
| Balanced costs, fixed call quota vs cost-aware greedy | -0.011 | -0.112 | -0.101 [-0.201, -0.006] |
| Balanced costs, constrained mixture | -0.016 | -0.016 | 0.000 [0.000, 0.000] |
| Miss-sensitive, constrained mixture | 0.108 | 0.129 | +0.021 [-0.001, 0.044] |
| Miss-sensitive, constrained mixture, leave one MAS out | 0.109 | 0.109 | 0.000 [0.000, 0.000] |

At balanced costs the constrained policies both use 1.50 calls in expectation with macro false-alarm rate 0.165. At false-alarm weight 0.25 the primary trace-grouped constrained policies have false-alarm rates 0.165 and 0.193. The alternate Mistral source gives a positive trace-grouped gain of +0.025 [0.002, 0.050] at this cost weight and reverses under leave-one-MAS-out to -0.004 [-0.008, -0.0002]. This sensitivity does not support a general win. It uses eight seeds per trace instead of sixteen and replaces the Mistral evidence-preserving verdict source.

The label-aware oracle reaches balanced utility 0.292 versus -0.017 for stopping after Qwen in the primary trace-grouped replay. It knows the true label and all possible second verdicts. The deployable router does not access this information and has only coarse metadata to guide the choice.

## Interpretation and reproduction

The paired controls show distinct catch and false-alarm effects, but the available context intervention does not produce a supported balanced-cost win. Evidence retrieval targeted to the actual missing step would be a different intervention. It needs raw trace text, inference-visible evidence-gap signals, and fresh paired calls across context conditions. The local verdict logs provide neither exact prompt lengths nor separate context retrieval times. Summed logged call durations describe these runs and do not establish matched token or end-to-end latency. The public raw trace file was unavailable in the local cache, and the attempted retrieval could not resolve the Hugging Face host.

Run scripts/probe_context_or_verifier.py using Python with NumPy and SciPy to reproduce results/tables/context_or_verifier.json. The intervals use 5,000 bootstrap draws over paired trace IDs, retain equal failure-mode weights, and hold fitted policies fixed.
