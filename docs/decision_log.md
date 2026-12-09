# Decision log

Every change to the proposal's design, with the date and the reason. Decisions marked
"engineering" were made without looking at any audit score.

## 2026-11-16

1. **Scorer pair (redesign, engineering).** The proposal's Falcon-7B and Falcon-7B-Instruct
   pair needs about 28 GB in bf16. No GPU was available, and the only machine is an Apple
   M1 Pro with 16 GB of unified memory. The proposal's stated fallback (GPT-Neo-2.7B
   Fast-DetectGPT, drop Binoculars) loses half the study. Instead we keep both detectors and
   the shared forward pass with a smaller base and instruct pair that shares one tokenizer:
   `Qwen/Qwen2.5-1.5B` (rev 8faed761) and `Qwen/Qwen2.5-1.5B-Instruct` (rev 989aa798),
   chosen before any scoring. Role assignment is the same as the official Falcon defaults:
   base = Binoculars observer = Fast-DetectGPT sampling model, instruct = Binoculars
   performer = Fast-DetectGPT scoring model.
   Fallback fixed in advance: the Qwen2.5-0.5B pair (same tokenizer) if the pilot projects
   more than 5 h for RAID human, Liang and RAID AI.
2. **Consequences of 1.** Binoculars' shipped threshold was tuned for bf16 Falcon-7B and no
   longer applies, so that descriptive check is dropped. Truncation is now 512 Qwen tokens,
   and the minimum length is 64 Qwen tokens. Results describe the Qwen versions of the two
   detectors only.
3. **Design numbers recomputed (engineering).** 45 RAID human texts, all in the reviews
   domain, are under 64 tokens and excluded before the split, leaving 13,326. Calibration
   n = 9,328, holdout 3,998, k = 9,236, Beta(93, 9236), gate interval [26, 55]. No PERSUADE
   essay is excluded. After the 300 pilot essays the audit set is 25,696 essays (2,216 ELL,
   22,193 other, 1,287 missing ELL status). H1 needs 331 flags at the strictest Holm level
   if every essay is scored. See `results/tables/design.json`.
4. **Missing ELL status (prespecified).** Essays with missing ELL status stay in every pooled
   calibration and pooled rate, and are left out of ELL versus other comparisons.
5. **H2(a) null (prespecified change).** The proposal compared ELL flags with
   Bin(n_ELL, 0.01). That ignores the randomness of the cross-fitted thresholds. We use a
   Monte Carlo null with exchangeable scores in the real fold structure (20,000 draws) and
   report the binomial p value for reference.
6. **Interim analysis rule (prespecified).** PERSUADE essays are scored in a frozen random
   order in 26 chunks of about 1,000. The midterm report analyzes complete chunks only, which
   form a random subset, and labels H1 and H2 as interim. Every essay will be scored under
   the identical configuration whatever the interim result, and the confirmatory tests are
   run once on the full set for the final report.
7. **Formula cross-check.** On 20 pilot texts (Qwen2.5-0.5B pair, fp32, CPU) our
   Fast-DetectGPT matches the official `get_sampling_discrepancy_analytic` to 1.2e-5.
   Binoculars differs by up to 1.1e-4. The per-position terms match exactly, and the gap comes
   from the official `perplexity` call, whose cross entropy on transposed logits loses fp32
   precision over the 152k vocabulary. Against a float64 reference our value is off by
   7e-5 and the official one by 2.1e-4, so we keep ours. Batched and unbatched scores agree to
   1e-5. See `results/tables/check_official.json`.
8. **Memory fix during the core run (engineering).** The first launch thrashed swap on the
   16 GB machine. We lowered the positions per fp32 statistics chunk from 512 to 128 and now
   release cached GPU buffers after every saved part. Chunking along positions does not
   change the math, and 96 pilot essays rescored this way match the cached pilot scores to
   3e-5. MPS memory fell from 9.9 GB to 7.7 GB at the same speed. The 264 RAID texts scored
   before the restart are kept.
9. **Gate outcome and debug (run before any PERSUADE result was opened).** At the RAID
   threshold the 3,998 holdout texts gave 27 Fast-DetectGPT flags (pass, interval [26, 55])
   and 25 Binoculars flags (fail by one, on the low side). Both counts are below the expected
   39.9, so the threshold is conservative on this holdout rather than lenient. As the
   contract requires, we debugged first. No fault found:
   - cached scores recompute exactly from the stored per-token arrays;
   - the threshold leaves exactly 92 calibration texts above it, as designed (k = 9,236);
   - every domain is split 29 to 31% into the holdout, and texts from both run ids split in
     proportion;
   - the holdout sits slightly lower across the whole score range, not only in the tail
     (KS p = 0.13 and 0.16, Mann-Whitney p = 0.07 and 0.06), which is what an unlucky
     random split looks like;
   - in 5,000 random re-splits of the same 13,326 texts, 4.0% (Fast-DetectGPT) and 2.2%
     (Binoculars) give a count this low, consistent with the beta binomial tail (4.2% and
     2.0%).
   RAID human holds 96 groups of exact duplicate texts under different ids (195 rows, in
   news, poetry and reddit). They do not explain the shortfall: at most one copy per split
   sits above the threshold, and dropping repeats gives 25 flags for both detectors.
   Decision: keep the prespecified split and thresholds, proceed to the PERSUADE analysis,
   and report the Binoculars gate failure as a negative result. Re-splitting until the gate
   passes would be a post hoc choice. Details: `results/tables/gate.json` and
   `results/tables/gate_diagnostics.json` (from `scripts/gate_diagnostics.py`).
10. **No interim look (timing, decided before any PERSUADE result was opened).** The midterm
    report is due Sunday Nov 22, and scoring of all 26 PERSUADE chunks is projected to finish
    early on Nov 17. Under rule 6 the midterm analyzes complete chunks, which will then be
    all of them, so we skip the interim look entirely. `scripts/analyze.py` is run once on
    all 25,696 audit essays, and that run is the confirmatory analysis. The final report
    reuses it unchanged and adds the fixes, generated essays and attacks.

## 2026-11-17

11. **Confirmatory run and one descriptive addition.** Scoring finished at 04:06 with all 26
    PERSUADE chunks complete and no non-finite score. `scripts/analyze.py` ran once on all
    25,696 audit essays. Neither hypothesis is supported for either detector (all Holm adjusted
    p = 1.00). Afterward we added one descriptive output, ELL versus other flag rates at
    cross-fitted thresholds for every alpha in the grid (`by_ell_alpha_grid`), to see whether
    the ELL pattern depends on the 1% tail. Rerunning the script reproduced every earlier
    output exactly, and the new key is labeled descriptive in the report.

12. **Exploratory checks for the midterm report.** The report had room left, so we ran
    `scripts/explore.py` on the cached scores. It reads the essay score view that analyze.py
    writes, plus the holistic score, grade and task type from the processed manifest, and
    writes `results/tables/exploratory.json`. We chose these checks after seeing the
    confirmatory results, so under the contract they are exploratory, and the report labels
    them that way. They are the holistic score check and three fixes named in the proposal:
    length-bin thresholds, leave one prompt out, and separate ELL thresholds (reference only).
    The script asserts that its pooled flags equal the confirmatory ones. `results.json` was
    not rewritten and is byte-identical to the confirmatory run. The main new finding is that
    the flag rate varies widely by prompt (0% to 4.36% under leave one prompt out, chi square
    p < 1e-30), with opinion prompts flagged about three times as often as prompts built on a
    source text.

## 2026-11-27

13. **Final phase, analyses for the presentation (exploratory, frozen first).** The talk is on
    Dec 1 and the final report on Dec 11. Before running anything new we re-verified the
    confirmatory results: rerunning analyze.py, explore.py, gate_diagnostics.py and
    make_figure.py from the caches reproduced every table byte for byte and every figure pixel
    for pixel, the 10 unit tests pass, and an independent recompute that does not import
    `audit` matched 43 of 43 headline numbers. We then froze addendum v3a of the evaluation
    contract for two exploratory analyses on the cached scores: C1, whether out of vocabulary
    words explain the lower ELL scores (masking test with a placebo and a reading rule fixed
    in advance), and C4, task type thresholds as a fix for the prompt spread. Both are
    exploratory because they were chosen after the confirmatory results were seen.

14. **Outcomes of addendum v3a (exploratory).** `scripts/final_analyses.py` wrote
    `results/tables/final.json`; results.json and exploratory.json are unchanged byte for byte.
    - C4 task thresholds. Calibrating on the other prompts of the same task type does not
      remove the prompt spread: single prompts still range 0% to 2.84% (Fast-DetectGPT) and
      0.05% to 3.67% (Binoculars), with 8 prompts outside their Beta-Binomial 95% interval for
      each detector. Calibrating on the other folds of the same prompt keeps every prompt
      between 0.87% and 1.06% and between 0.85% and 1.14%, with none outside, while ELL
      students are still flagged less (11 and 12 ELL flags, MH odds ratios 0.46 and 0.49).
      It does not remove the Binoculars length effect (shortest third 1.46%). The pooled
      leave one prompt out rows reproduce explore.py exactly.
    - C1 spelling. ELL essays have more out of vocabulary words (mean 2.1% of words against
      1.5%). Masking them closes 44% (Fast-DetectGPT) and 45% (Binoculars) of the standardized
      within prompt score gap, while the placebo closes none (-1% and -2%). The frozen reading
      rule needed at least half, so it is not met: spelling explains part of the gap, not
      most of it. With the words masked, ELL students are still flagged less (14 and 13 ELL
      flags, odds ratios 0.54 and 0.51). The empty mask reproduced every cached score exactly.
    - Added after the frozen run, descriptive only: flag rates by length third for each C4
      threshold scheme, so the fixes table can show the short essay column.

## 2026-12-07

15. **Final scope, decided before any new result existed.** The final report is due Dec 11, and
    the team chose to finish with the analyses already run rather than start new ones. These
    planned items were not run, and no code was written for them: the review band and the
    generated essays it needs, the RAID evasion attacks and the sanitizer, source overlap on the
    text dependent prompts, the conditional logistic model and stratified rank test from our
    original project plan, flag rates for other demographic groups, and the Falcon-7B rerun, for which no GPU
    became available. Addendum v3b was never frozen and is withdrawn. A side effect is that we
    have no true positive rate on essays. The only detection power we measured is on RAID AI
    text at the web threshold (365 of 759 for Fast-DetectGPT and 395 of 759 for Binoculars,
    `results.json` `tpr_raid_ai`). The confirmatory results, the midterm exploratory checks
    and addendum v3a are unchanged.

16. **PERSUADE license and two errata.**
    - The official PERSUADE 2.0 repository changed its stated license from CC BY-NC-SA 4.0 to
      CC BY 4.0 on 2026-10-27 (README commit 5bdbad1, https://github.com/scrosseye/persuade_corpus_2.0).
      That was after our Oct 21 data check, so our proposal, midterm and README still named the
      old license. The data and the per essay scores stay out of this repository anyway,
      because the essays were written by students, most of them minors, and carry demographic
      labels.
    - Erratum to contract v2. The contract row "LM head and softmax statistics in fp32" is
      wrong as frozen. Every recorded run used `head_fp32: false` (see `results/runs/*.json`),
      so the LM head ran in fp16 and its logits were cast to fp32 before the softmax
      statistics, as `docs/pilot_report.md` section 2 records. Nothing is rerun. The scorer
      docstring now says the same.
    - Erratum to entry 13. The suite now has 14 unit tests: the 10 in `tests/test_stats.py`
      that entry 13 counted, plus the 4 in `tests/test_mechanism.py` added with addendum v3a.

17. **Reading of the small cell rule.** The rule "cells under 10 essays suppressed" applies to the
    number of essays that a reported row describes. Flag counts under 10 are shown, and the
    headline H2 result itself is 9 ELL flags. Three small groups can be recovered by
    subtraction from rows we publish: essays with missing ELL status on Exploring Venus (6) and
    on "A Cowboy Who Rode the Waves" (4), and ELL students with a holistic score of 6 (4). We
    keep the confirmatory and exploratory tables as they are rather than rewrite them. Those
    groups carry no identifiers, and anyone with the public corpus can count them directly.

18. **Release checks after an outside audit, no result changed.**
    - A fourth small group can be recovered by subtraction: essays with missing ELL status and
      a holistic score of 1, 4 essays, from the `by_rater_score` rows of `exploratory.json`.
      Entry 17's reading covers it too, so four groups in all can be recovered this way.
    - The tail figure, `results/figures/score_tails.*`, drew each curve through every text's
      exact score, so the sorted scores of single essays could be read out of the vector PDF.
      `scripts/make_figure.py` now evaluates every curve on a fixed grid of 400 score values,
      and the two PERSUADE curves stop where fewer than 10 essays remain above a score, the
      same rule as the tables. The other two figures and every table are unchanged.
    - `scripts/report_numbers.py` writes `results/tables/report_numbers.json` with two
      descriptive counts that the final report cites: the size of each same prompt calibration
      set, 924 to 1,714 essays, and the shortest audit essay, 158 tokens.
    - The repository now carries an MIT license for the team's own code. The three copied
      upstream functions keep their own licenses.
    - "Our original project plan" in entry 15 is the planning document behind our proposal,
      which is not in this repository. Entry 15 supersedes the plans in entries 10 and 13 to
      add generated essays and attacks.
    - `tests/test_stats.py` now also checks the realized design numbers: k = 9,236,
      Beta(93, 9236), the gate interval of 26 to 55, and H1 critical counts of 331 and 310.

## 2026-12-08

19. **Final audit before submission, no result changed.**
    - The tail figure from entry 18 could still place single essays. A reader can recover its
      grid of 400 scores from the RAID curve. Neighboring grid points often differed by one
      essay, and a thinned version we tried next still put single essays inside one grid step,
      under 1% of the group's score SD. Entry 18 therefore overstated what its fix did.
      `scripts/make_figure.py` now microaggregates each essay curve. Every drawn point is the
      mean score of a block of 10 essays in score order, so no drawn point rests on fewer than
      10 essays. The x range comes only from RAID quantiles and these block means. The figure
      looks almost the same, though the ELL curve now reaches a little lower. Every table is
      unchanged.
    - The score density figure, `results/figures/score_densities.*`, was in no report, and the
      tails of its smoothed curves could be traced to single essays. We removed it and the code
      that drew it.
    - The earlier tail figure, which drew every text's exact score, stayed reachable in the
      history of this repository after entry 18. We therefore deleted the repository and
      republished it at the same address as a single release commit with no earlier history.
      The team keeps a private copy of that history.
    - Each published essay threshold in `results/tables/results.json`, the cross fitted
      `tau_crossfit` and the pooled `tau_persuade_pooled`, is an order statistic and so equals
      the score of one essay. The median score of other students in `score_quantiles` also
      equals one essay's score. The shortest audit essay, 158 tokens, and the longest, 2,029
      tokens, are single essays as well. None of these values comes with an essay id or text,
      and the README now says so.
    - `within_prompt_gap` in `scripts/final_analyses.py` computes the C1 standardized gap as the
      ELL coefficient from a least squares fit with prompt fixed effects, divided by the
      residual standard deviation. This is our implementation of the addendum's gap, the ELL
      minus other mean within prompt divided by the pooled within prompt SD. The same estimator
      is applied to all three score sets, so the share of the gap closed compares like with like.
    - The pilot run record `results/runs/20261116-181331-qwen2.5-1.5b_float16-pilot.json` logs
      `token_budget: 4096`, the config value at launch. The pilot scored its full sets at the
      2048 budget its own sweep chose, which `results/tables/pilot.json` records as
      `chosen_token_budget` and `scripts/pilot.py` then uses. The config was set to 2048 before
      the core run.
    - The `code_hash` in each run record hashes `src/` and `scripts/` as they were at run time,
      before this repository existed. Scripts were added and edited later, so these hashes match
      no commit. The code at run time cannot be rebuilt byte for byte. Between our first
      private commit on 2026-11-27 and this release, `src/` changed only in docstrings.
    - Nine audit essays on Phones and driving with missing ELL status form five pairs that are
      identical or differ only in whitespace or one character, since one essay belongs to two
      pairs. These essays enter thresholds and pooled rates but no ELL comparison, so their
      effect is negligible.
    - The float64 comparison in entry 7, also given in section 1 of `docs/pilot_report.md`,
      comes from an interactive check whose output was not saved. So do the 3e-5 rescoring
      match and the 7.7 GB memory figure in entry 8. The final report cites none of them.
    - To describe the fp32 head check more exactly, we changed "did not reduce" to "did not
      consistently reduce" in section 2 of `docs/pilot_report.md` on 2026-12-07 and in the
      `src/audit/scorer.py` docstring on 2026-12-08. The pilot report now notes the change.
