# Evaluation contract, v2

Frozen 2026-11-16, before any RAID human, Liang or audit PERSUADE text was scored.
v1 was the proposal's design (Falcon-7B pair). v2 records the redesign in
`docs/decision_log.md`. Any later change goes in the decision log with its reason, and any
change made after looking at audit scores turns the affected analysis exploratory.

| Item | Frozen value |
|---|---|
| Detectors | Fast-DetectGPT analytic criterion and Binoculars, one shared forward pass |
| Scorer pair | base `Qwen/Qwen2.5-1.5B` rev 8faed761d45a263340a0528343f099c05c9a4323, instruct `Qwen/Qwen2.5-1.5B-Instruct` rev 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 |
| Roles | base = Binoculars observer = Fast-DetectGPT sampling model, instruct = Binoculars performer = Fast-DetectGPT scoring model |
| Score direction | higher = more likely AI, Binoculars negated |
| Precision and device | fp16 on Apple MPS, LM head and softmax statistics in fp32, token budget 2048 per batch |
| Truncation | first 512 Qwen tokens, no special tokens |
| Exclusion | texts under 64 Qwen tokens, applied before any split |
| Seed | 261 for every split, fold and order |
| RAID calibration | 9,328 clean human texts, 70% of the 13,326 eligible |
| RAID holdout (gate) | 3,998 texts, 95% Beta-Binomial interval [26, 55] at alpha = 1% |
| RAID AI | 550 clean texts, 50 per generator, plus the 209 pilot AI texts, descriptive TPR and AUROC |
| PERSUADE pilot set-aside | 300 essays, stratified by ELL x prompt, never reused |
| PERSUADE audit | 25,696 essays, 5 folds stratified by ELL x prompt x grade, scored in a frozen random order in 26 chunks |
| Missing ELL status | 1,287 essays, kept in pooled calibration and pooled rates, left out of ELL comparisons |
| Primary alpha | 0.01, with 0.005, 0.02 and 0.05 kept as descriptive |
| Gate | holdout flags at the RAID threshold inside [26, 55], else debug before any PERSUADE analysis |
| H1, per detector | PERSUADE flags at the RAID threshold versus BetaBin(m, 93, 9236), one sided |
| H2, per detector | cross-fitted essay thresholds, p = max of (a) ELL flags versus a Monte Carlo null with exchangeable scores in the real folds, 20,000 draws, and (b) an exact stratified test of ELL versus other students within prompt x fold |
| Multiplicity | Holm over the four one sided p values at familywise 5% |
| Effect sizes | Clopper-Pearson 95% intervals for rates, Mantel-Haenszel odds ratio with 95% interval |
| Replication | Liang TOEFL 91 versus Hewlett 88 at the RAID threshold and the pooled essay threshold, descriptive |
| Interim rule | the midterm uses complete PERSUADE chunks only and labels H1 and H2 interim. Every essay is scored under this contract regardless, and the confirmatory tests run once on all essays for the final report |
| Reporting | aggregate counts only, cells under 10 essays suppressed |
| Non-finite scores | rescore that text in fp32 on CPU and log it. None occurred in the pilot |

## Addendum v3a, frozen 2026-11-27 before either analysis below was run

Two exploratory analyses on the cached scores for the final presentation and report. They were
chosen after the confirmatory results were seen, so they are labeled exploratory everywhere.
results.json is not rewritten. Output goes to `results/tables/final.json` from
`scripts/final_analyses.py`. The generated essays, review band, attacks and sanitizer get their
own addendum (v3b), frozen before they run.

| Item | Frozen value |
|---|---|
| C1 question | Do out of vocabulary words, a spelling proxy, explain why ELL essays score lower? |
| C1 scored text | the first `n_used` Qwen tokens of each audit essay, mapped to characters with the tokenizer's offsets |
| C1 words | maximal runs of ASCII letters. Words of 1 or 2 letters are never out of vocabulary |
| C1 vocabulary | lowercase union of `/usr/share/dict/web2` (sha256 be41ad97…), `/usr/share/dict/propernames` (sha256 626d634b…), words seen 3 or more times in the 13,326 RAID human texts, and words in PERSUADE's `assignment` and `source_text` fields. No student text is used |
| C1 masking | drop every array position that predicts a token overlapping an out of vocabulary word (index j-1 for token j), then recompute both scores with `audit.scores.from_arrays` on the kept positions. An empty mask must reproduce the cached scores to 1e-9 |
| C1 placebo | per essay, drop the same number of positions chosen at random among tokens of in vocabulary words, seed 261 |
| C1 outcomes | (a) ELL minus other mean score within prompt, divided by the pooled within prompt SD, for the unmasked, masked and placebo scores. (b) ELL and other flag rates and the MH odds ratio within prompt x fold at cross-fitted 1% thresholds recalibrated on each score set with the frozen folds |
| C1 reading rule | spelling "explains much of the gap" only if masking closes at least half of the standardized gap in (a) for a detector and the placebo closes less than a quarter. Otherwise we report that it does not |
| C1 descriptive | out of vocabulary rate by ELL status within prompt, share of positions with ll below ln(1e-4), OLS of score on ELL, out of vocabulary rate and log tokens with prompt fixed effects |
| C4 question | Do thresholds calibrated within the task type keep every prompt near 1%? |
| C4 rule | each prompt is flagged at the 1% conformal threshold calibrated on all audit essays of the other prompts of the same task type (Independent or Text dependent), missing ELL status included |
| C4 outcomes | per prompt rate, min and max, chi square across prompts, number of prompts outside the Beta-Binomial 95% interval for that prompt's size and calibration size, ELL and other rates and MH odds ratio within prompt x fold |
| C4 comparisons | pooled leave one prompt out (explore.py), and an own prompt reference where each fold of a prompt is flagged at the threshold from that prompt's other four folds |

## Notes added 2026-12-07 (the frozen text above is unchanged)

- Addendum v3b was never frozen and is withdrawn. None of its analyses ran (decision log entry 15).
- The precision row above is wrong as frozen. The LM head ran in fp16 and only the softmax statistics ran in fp32 (decision log entry 16).
- "Cells under 10 essays suppressed" counts the essays a reported row describes, not flags (decision log entry 17).
