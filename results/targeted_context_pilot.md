# Targeted context on solver-held-out MAST

The pilot uses the public MAST snapshot with SHA-256 d636ac63dfc1c6af2d312e862f4b7d383b62d3898d431ccd0e7a79d21d85406f. It studies annotation 3.2, no or incomplete verification, within MetaGPT. A deterministic hash selects eight annotated failures and eight controls per solver. Previously logged trace IDs and duplicate transcripts are excluded. The development split uses GPT-4o traces and the test split uses Claude traces.

Every prompt keeps the same head and tail plus a 900-character additional window. The baseline keeps the next contiguous window after the head, the placebo chooses a reproducible nonoverlapping middle window, and the target window maximizes a fixed lexical score for verification activity and observed outcomes. The score uses raw trace text without annotations. All variants have the same character count within each trace. Actual token counts are recorded separately. A targeted window need not contain the evidence that determines the label.

Qwen2.5-7B and Gemma 3 4B run locally. Six arms supply the initial Qwen call, a repeat with a different seed, random-window and targeted-window Qwen calls, and baseline-window and targeted-window Gemma calls. Each condition uses one recorded seed. Generation is constrained to a short verdict, without tools or external transfer. The runner records the model digest, label, verdict, prompt and completion tokens, and duration. The output omits trace bodies. The replay retains the anchor decision after an undecided second call. An undecided anchor excludes its trace from paired policy comparisons.

Operational policies use shared OR fusion and prioritize initially accepted answers for the second-call quota. The static and greedy baselines both have access to the same five follow-up actions. Greedy selection penalizes expected tokens estimated on development. The router learns class-balanced realized utility gain using visible trace length and lexical evidence scores. It fixes the regularization and training/test split before evaluating Claude traces. These policies share a call cap; the report separates tokens and logged durations to avoid treating call matching as token or latency matching. The label-aware oracle is an upper bound for the observed verdicts, not a deployable policy.

## Results on the held-out solver

All 192 scheduled calls returned a parseable verdict. The Claude split contains eight traces with the target failure and eight controls.

| Verifier and window | Failures caught | False alarms | Mean input plus output tokens |
|---|---:|---:|---:|
| Qwen baseline | 0/8 | 0/8 | 854.0 |
| Qwen repeat | 0/8 | 0/8 | 854.0 |
| Qwen random | 0/8 | 0/8 | 855.7 |
| Qwen targeted | 0/8 | 0/8 | 837.6 |
| Gemma baseline | 0/8 | 0/8 | 978.4 |
| Gemma targeted | 0/8 | 1/8 | 952.3 |

The development cases yielded two catches for Gemma with its baseline window and zero for the other arms. Both greedy and static selectors therefore choose that Gemma action. On Claude traces the greedy baseline and context router both return utility 0.000 at 1.50 expected calls. They average 1,343 and 1,348 tokens, respectively. The label-aware oracle also has utility 0.000 because none of the five actions can repair any of the eight observed first-call misses. Degenerate paired bootstrap intervals at zero reflect identical observed decisions in this sample.

The targeted windows contain more lines pairing verification terms with outcome terms than the placebo windows across the 32 traces, 74 versus 60. This manipulation check counts lexical cues. It does not establish that the windows include decisive evidence. The held-out pool has no observed rescue for a policy to allocate, and this small pilot does not certify a false-alarm ceiling or validate the keyword rule on other models. The manuscript remains unchanged.

## Reproduction

Use the public MAST dataset file and a local Ollama endpoint exposing the two model tags. Run the two scripts from the repository root with NumPy installed.

    python scripts/run_targeted_context_pilot.py --dataset /path/to/MAD_full_dataset.json --output results/tables/targeted_context_pilot_calls.jsonl
    python scripts/analyze_targeted_context_pilot.py --dataset /path/to/MAD_full_dataset.json --calls results/tables/targeted_context_pilot_calls.jsonl --output results/tables/targeted_context_pilot.json

[Public MAST dataset](https://huggingface.co/datasets/mcemri/MAST-Data/tree/main)

## Follow-up with checkpoints from the original paper

This local-only rerun uses Qwen2.5-7B and Llama-3.2-3B, both listed in the original configuration and present in the local Ollama cache. It uses the paper's MAST 3.2 system prompt, task brief, structured verdict schema and decoding settings. The three window variants remain the experimental intervention. The run selects four labeled failures and four controls from each of the existing Qwen and CodeLlama MetaGPT trace groups. Qwen-tagged traces are used for development and CodeLlama-tagged traces for held-out scoring. These are dataset provenance tags. Both verdict models run on the loopback Ollama instance with its cloud mode disabled.

All 96 scheduled calls returned a binary verdict. On the eight held-out traces, changing the context window catches zero of four labeled failures with either verifier. Repeating Qwen with the baseline window catches two of four failures and flags two of four controls. At 1.50 expected calls, the context router and cost-aware GES both reach utility -0.250 and an observed false-alarm rate of 0.250. The small held-out group gives an exploratory check, with one verdict changing a class rate by 0.250.

    python scripts/run_targeted_context_pilot.py --profile original-ollama --per-label 4 --dataset /path/to/MAD_full_dataset.json --output results/tables/targeted_context_original_ollama_calls.jsonl
    python scripts/analyze_targeted_context_pilot.py --dataset /path/to/MAD_full_dataset.json --calls results/tables/targeted_context_original_ollama_calls.jsonl --output results/tables/targeted_context_original_ollama.json
