# Does the One Percent Promise Hold for Student Writers?

Code and results for a DSC 261 Responsible Data Science project at UC San Diego, Fall 2026.
We test whether a split conformal threshold that should flag at most 1% of human writing keeps
that promise on real student essays. The threshold is set for two zero shot AI text detectors,
Fast-DetectGPT and Binoculars, on human web text from RAID. We then audit it on 25,696 essays
from PERSUADE 2.0, overall and for English language learners, or ELL students.

Apart from the figures we cite from other papers, every number in our final report comes from
the result files in `results/` or from `configs/base.yaml`. The analysis scripts below rebuild
the analysis tables from the score caches and the processed data. The chart data behind our
slides is rebuilt by `scripts/chart_data.py`.

## Results

Confirmatory tests, frozen before any audit essay was scored and run once on every audit essay,
are in `results/tables/results.json`.

| Test | Fast-DetectGPT | Binoculars |
|---|---|---|
| Gate, held out RAID flags against a 95% interval of 26 to 55 | 27, pass | 25, one below the interval |
| H1, essays flagged at the RAID web threshold, 331 needed at the strictest Holm level | 142, or 0.55% | 47, or 0.18% |
| H2, ELL essays flagged at the cross fitted essay thresholds, 95% of null draws give 14 to 31 | 9, or 0.41% | 10, or 0.45% |
| Other students flagged at the essay thresholds | 1.06% | 1.06% |
| Mantel-Haenszel odds ratio, ELL against classmates within prompt and fold | 0.38, 95% CI 0.19 to 0.75 | 0.57, 95% CI 0.30 to 1.09 |
| Holm adjusted p value | 1.00 for H1 and for H2 | 1.00 for H1 and for H2 |

Neither hypothesis is supported for either detector. The promise held overall, and ELL students
were flagged no more often than their classmates. Our one sided tests were built to find harm,
so the reverse gap is descriptive. It is clear for Fast-DetectGPT and weak for Binoculars,
whose interval includes 1. Decision log entry 9 explains why we kept the frozen split after the
Binoculars gate missed by one flag.

Exploratory analyses were chosen after the confirmatory results were seen. They are in
`results/tables/exploratory.json` and `results/tables/final.json`.

- **Prompts.** When each prompt is flagged at a threshold calibrated on the other 14, single
  prompts range from 0% to 3.17% for Fast-DetectGPT and 4.36% for Binoculars. Thresholds from
  prompts of the same task type still reach 2.84% and 3.67%. Only thresholds calibrated on
  other essays from the same prompt keep every prompt near 1%, between 0.85% and 1.14%.
- **Length.** At the essay thresholds Binoculars flags 1.85% of the shortest third of essays and
  0.30% of the longest. This is descriptive. Every text is scored on at most its first 512
  tokens, and 36% of essays are cut there.
- **Spelling.** Removing the tokens of unknown words, a spelling proxy, closes 44% and 45% of the
  within prompt ELL score gap, while removing the same number of tokens from known words closes
  none. Our rule fixed in advance needed at least half, so spelling explains part of the gap but
  not most of it.
- **Essay quality.** Comparing essays with the same holistic score leaves the odds ratios at
  0.44 and 0.50.
- **Group thresholds.** Separate thresholds for ELL students would raise ELL flags to 22.

## Not done

These analyses were planned but not run, and no code for them is in this repository. Decision
log entry 15 records the decision, made on Dec 7 before any new result existed.

- A human review band and the AI written essays needed to test it. We therefore have no true
  positive rate on essays. At the web threshold the detectors flag 48% and 52% of 759 RAID AI
  texts, which is the only detection power we measured.
- The RAID evasion attacks and a sanitizer against character level attacks.
- Source overlap on the prompts built on an article.
- The conditional logistic model and the stratified rank test from our original plan.
- Flag rates for demographic groups other than ELL status.
- A rerun with the published Falcon-7B pair, which needs a GPU we did not have.

## What to read first

1. `docs/decision_log.md` lists every change from the proposal and why we made it. The largest
   is that we had no GPU, so the Falcon-7B pair of about 28 GB became the Qwen2.5-1.5B base and
   instruct pair, which runs on a 16 GB laptop.
2. `docs/evaluation_contract.md` is the frozen design, with addenda and dated notes for every
   later change.
3. `docs/pilot_report.md` covers the checks before the long run. Run with the smaller
   Qwen2.5-0.5B pair, our scorer matches the official detector code to about 1.1e-4. On 30
   pilot texts, fp16 on MPS ranks texts exactly as fp32 on CPU does.

We first published this repository on Dec 7, 2026, after the work was done, so the freeze dates
in the contract and the decision log are our own records. We republished it as a single commit
on Dec 8, 2026, for the reason in decision log entry 19. Our midterm report, submitted in
November 2026, already described the frozen contract and the confirmatory run.

## Layout

| Path | What it holds |
|---|---|
| `configs/base.yaml` | seeds, model ids and revisions, truncation, design constants |
| `src/audit/data.py` | loaders for RAID, PERSUADE 2.0, the Liang TOEFL essays and the Hewlett essays |
| `src/audit/scorer.py` | one shared forward pass of a base and instruct pair, per token statistics |
| `src/audit/scores.py` | Fast-DetectGPT and Binoculars scores from the cached per token arrays |
| `src/audit/stats.py` | conformal threshold, Beta-Binomial gate and H1 null, cross fitting, exact stratified test, Holm |
| `src/audit/mechanism.py` | helpers for the spelling masking test |
| `src/audit/run.py` | resumable parquet cache and run metadata |
| `scripts/prepare_data.py` | exclusions, splits, folds, pilot set aside, scoring order, design numbers |
| `scripts/official_reference.py` | three functions copied unchanged from the official detector code |
| `scripts/check_official.py` | cross check of our scorer against those functions |
| `scripts/pilot.py` | pilot run with precision drift, speed and memory |
| `scripts/score.py`, `scripts/run_all.sh` | the core scoring run |
| `scripts/analyze.py` | gate, H1, H2, Holm and descriptive tables, with `--gate-only` for the RAID side alone |
| `scripts/gate_diagnostics.py` | the debugging checks behind the gate decision |
| `scripts/explore.py` | midterm exploratory checks |
| `scripts/final_analyses.py` | final exploratory checks, task type thresholds and the spelling test |
| `scripts/make_figure.py` | report figures |
| `scripts/chart_data.py` | chart data for the slides |
| `scripts/report_numbers.py` | two descriptive counts the final report cites |
| `checks/independent_recompute.py` | recomputes 43 headline numbers without importing our package |
| `tests/` | 14 unit tests |
| `results/tables/` | aggregate results as JSON and CSV |
| `results/figures/` | report figures as PDF and PNG |
| `results/runs/` | metadata and logs of the pilot, the core scoring run and the confirmatory analysis |
| `docs/` | the evaluation contract, the decision log and the pilot report |
| `LICENSE` | MIT license for our own code |
| `LICENSES/` | license texts for the copied upstream code |

## Reproduce

The scripts run as written on a Mac with Apple silicon. Scoring uses Apple MPS, and
`scripts/pilot.py` calls `torch.mps` directly. `scripts/run_all.sh` uses `caffeinate`, and the
spelling test reads the macOS word lists `/usr/share/dict/web2` and
`/usr/share/dict/propernames`, whose hashes are recorded in `final.json`. On a CUDA machine set
`scoring.device: cuda` in `configs/base.yaml` and drop `caffeinate` from `run_all.sh`. Then skip
the memory lines in `pilot.py` and supply the same two word lists. Any change to the scoring
setup changes the detector, so calibration and audit texts must be rescored together under one
configuration.

The data is not in this repository. The essays in PERSUADE 2.0 were written by students, most of
them minors, and carry demographic labels. The data and the per essay scores therefore stay
local.
Download the four sources, about 880 MB in all, into `data/raw/` and check them against the
hashes below. The RAID file alone is about 800 MB. The models are downloaded on first use at the
revisions pinned in `configs/base.yaml`. `check_official.py` fetches the Qwen2.5-0.5B pair and
`pilot.py` the Qwen2.5-1.5B pair, about 8 GB together. After that `run_all.sh` runs offline.

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p data/raw
curl -L -o data/raw/liang.parquet "https://huggingface.co/datasets/WxWx/ChatGPT-Detector-Bias/resolve/6a0aabebf53fbe97682ab41f6421e9665649ef6b/DetectionTest/test/0000.parquet"
curl -L -o data/raw/hewlett.json "https://raw.githubusercontent.com/Weixin-Liang/ChatGPT-Detector-Bias/8cc05ff4543557161c0874d553f10bbc9ee4cc26/Data_and_Results/Human_Data/HewlettStudentEssay_real_88/data.json"
curl -L -o data/raw/persuade.csv "https://drive.usercontent.google.com/download?id=10U558k6ocLeIRIwapDH-IqXjq0neK1R7&export=download"
curl -L -o data/raw/raid_train_none.csv "https://dataset.raid-bench.xyz/train_none.csv"
shasum -a 256 data/raw/*
# 6145e4e8bf36b780624626b31a783d7ca97696e1e14ae6d13c083b79da2f042d  data/raw/hewlett.json
# 7e88225001debe0ac5007677afc6d5c96e485eaf5575abc6ba84ab86fa53c12e  data/raw/liang.parquet
# a28abb40eae9075191ae58627132172a576bc21fed7595c76d8318d927b5024d  data/raw/persuade.csv
# c5467bca6fc7f5c728c676450c7f84ce401df6c6ccc6d82c47e3b5f3c6d6fce4  data/raw/raid_train_none.csv

.venv/bin/python -I -m pytest -q tests
HF_HUB_OFFLINE=0 .venv/bin/python -I scripts/prepare_data.py   # first run downloads the tokenizer
.venv/bin/python -I scripts/check_official.py                    # downloads the 0.5B pair
.venv/bin/python -I scripts/pilot.py                             # downloads the 1.5B pair
bash scripts/run_all.sh                                          # about 9.5 hours on a 16 GB Mac
.venv/bin/python -I scripts/analyze.py --gate-only
.venv/bin/python -I scripts/gate_diagnostics.py
.venv/bin/python -I scripts/analyze.py
.venv/bin/python -I scripts/explore.py
HF_HUB_OFFLINE=1 .venv/bin/python -I scripts/final_analyses.py
.venv/bin/python -I scripts/make_figure.py
.venv/bin/python -I scripts/chart_data.py
.venv/bin/python -I scripts/report_numbers.py
.venv/bin/python -I checks/independent_recompute.py .
```

The Liang and Hewlett links are pinned to fixed commits. Our PERSUADE file is the full essay
level CSV that an earlier version of the corpus README linked. The current README links separate
training and test files instead. If the Google Drive link returns a web page instead of the CSV,
the hash check fails, so check it before going on.

## Hardware and runtime

- An Apple M1 Pro with 16 GB of unified memory, running macOS 26.6.2. We used Python 3.11.4
  with the package versions in `requirements.txt`, and scoring ran in fp16 on MPS.
- The pilot took about half an hour. The core scoring run took 9 hours 33 minutes for about
  39,500 texts, after 264 RAID texts scored in an earlier launch that we stopped to fix memory
  use.
- From the score caches and the processed data, the analysis scripts rebuild every table they
  write in `results/tables/` byte for byte in minutes. Two other files there need more than
  the caches, since `design.json` comes from `prepare_data.py` and `check_official.json` needs
  the 0.5B models. `pilot.json` also differs, because it records timings and memory and cannot
  repeat exactly. Rescoring on other hardware can shift scores slightly, so counts near a
  threshold may move by a few.

## Data use

Reports and this repository contain aggregate statistics only, and they publish no essay text
and no score tied to an essay. Rows that describe fewer than 10 essays are suppressed. Flag
counts under 10 are shown, since the main H2 result is itself 9 flags. Decision log entries 17
and 18 name four small groups that can be recovered by subtraction from published rows. In the
tail figure, each point on an essay curve is the mean score of 10 essays in score order, so no
drawn point rests on fewer than 10 essays. Each published essay threshold is an order statistic
and so equals the score of one essay. The published score quantiles and the shortest and longest
essay lengths also come from one or two essays. None of these values comes with an essay id or
text. Decision log entry 19 covers these points.

PERSUADE 2.0 gives no ELL or grade label for the Phones and driving prompt, which holds 1,155 of
the 1,287 essays with missing ELL status. Its row in `results/tables/by_prompt_*.csv` is
therefore blank, and every ELL comparison uses the other 14 prompts.

## Sources we used

| Source | Where | License | How we use it |
|---|---|---|---|
| PERSUADE 2.0, Crossley et al., Assessing Writing 61, 2024 | https://github.com/scrosseye/persuade_corpus_2.0 | CC BY 4.0, https://creativecommons.org/licenses/by/4.0/, as stated since 2026-10-27 | essays scored locally, only aggregate statistics published |
| RAID, Dugan et al., ACL 2024 | https://github.com/liamdugan/raid | MIT | human texts for calibration and AI texts for detection rates, scored locally |
| TOEFL essays and Hewlett Foundation ASAP essays, as shared by Liang et al., Patterns 2023 | https://github.com/Weixin-Liang/ChatGPT-Detector-Bias | MIT on the Hugging Face dataset card, while the GitHub repository shows an MIT badge without a license file | replication check, aggregate only |
| Qwen2.5-1.5B and Qwen2.5-1.5B-Instruct | https://huggingface.co/Qwen | Apache 2.0 | the scorer pair, at the revisions in `configs/base.yaml` |
| Fast-DetectGPT, Bao et al., ICLR 2024 | https://github.com/baoguangsheng/fast-detect-gpt | MIT | formula reimplemented, one function copied for the cross check |
| Binoculars, Hans et al., ICML 2024 | https://github.com/ahans30/Binoculars | BSD 3-Clause | formula reimplemented, two functions copied for the cross check |

We changed none of the data. We computed statistics from it and publish only those statistics.

## License

Our own code and documentation are under the MIT license in `LICENSE`. The three functions in
`scripts/official_reference.py` are copied unchanged from the official Binoculars and
Fast-DetectGPT code and keep their original licenses, whose full texts are in `LICENSES/`. The
datasets and models keep the licenses listed above.

## Acknowledgments

We used Claude Code to help write and run the scoring and analysis code and to draft our
reports and slides. Every number was checked against the result files.
