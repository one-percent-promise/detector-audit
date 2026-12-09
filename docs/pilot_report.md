# Pilot report (E0), 2026-11-16

Machine: Apple M1 Pro, 16 GB unified memory, macOS, PyTorch 2.15.0 with the MPS backend,
transformers 5.23.0. Raw numbers are in `results/tables/pilot.json` and
`results/tables/check_official.json`.

The pilot used only the 300 set-aside PERSUADE essays and 209 pilot RAID AI texts. Every
decision below is an engineering decision. None depends on the score of any audit text.

## 1. Our scorer matches the official detector code

On 20 pilot texts, with the Qwen2.5-0.5B pair in fp32 on CPU where full logits fit in memory:

| Check | Max absolute difference |
|---|---|
| Fast-DetectGPT, ours vs official `get_sampling_discrepancy_analytic` | 1.2e-5 |
| Binoculars, ours vs official `compute_score` formulas | 1.1e-4 |
| Batched vs one text at a time, both detectors | 8e-6 |

The Binoculars gap comes from the official `perplexity` function, whose cross entropy over
transposed logits loses fp32 precision across the 152k-token vocabulary. Against a float64
reference our value was off by 7e-5 and the official one by 2.1e-4. That float64 check was run
interactively, and its output was not saved. We added this note on 2026-12-08.

## 2. fp16 on MPS is accurate enough

On 30 pilot texts, fp16 on MPS against an fp32 CPU reference that loads the models one at
a time:

| Detector | Max abs diff | Score SD | Rank correlation |
|---|---|---|---|
| Fast-DetectGPT | 0.009 | 2.06 | 1.000 |
| Binoculars | 0.0006 | 0.120 | 1.000 |

No non-finite score appeared. Computing the LM head in fp32 did not consistently reduce the
gap, so the head stays in fp16 and only the softmax statistics run in fp32. We added the word
"consistently" on 2026-12-07, as decision log entry 19 records.

## 3. Throughput and memory

| Token budget per batch | Tokens/s | s per essay | MPS driver memory |
|---|---|---|---|
| 2048 | 448 | 0.83 | 9.9 GB |
| 4096 | 407 | 0.92 | 9.9 GB |
| 8192 | 426 | 0.88 | 9.9 GB |

We use 2048. On the full pilot sets the rate was 359 tokens/s, lower because RAID AI texts
are shorter and pad less efficiently.

## 4. Direction check

AUROC of the 209 RAID AI pilot texts against the 300 pilot essays is 0.84 for both
detectors, so higher scores do mean more AI-like.

## 5. Projection and the model decision

| Set | Tokens after truncation | Projected hours |
|---|---|---|
| RAID human | 4,351,887 | 3.4 |
| Liang TOEFL and Hewlett | 48,553 | 0.04 |
| RAID AI | 171,337 | 0.13 |
| PERSUADE audit | 10,397,816 | 8.0 |

The prespecified rule was to switch to the 0.5B pair if the first three rows exceed 5 h.
They project to 3.5 h, so the 1.5B pair stays. The whole run is about 11.5 h.
