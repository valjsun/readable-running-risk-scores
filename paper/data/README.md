# Paper data

Every number the paper uses, read from the committed results files, with the file and commit each one came from. `paper/make_data.py` builds this folder. It runs nothing on the test set and calls no reader or model. Aggregates, feature names and points only: no conversation text from the data. This README holds no results of its own; every number is in a CSV with its source.

## Rebuilding

From the repository root, in the pipeline environment (no data, no API key and no GPU needed):

```bash
python paper/make_data.py
```

Check that the folder is up to date (exits with an error if any generated file would change):

```bash
python paper/make_data.py --check
```

Four kinds of file here are not written by `make_data.py`; it only reads them:

| File | Written by | Needs |
|---|---|---|
| `added_after_test.json` | `python -m pipeline.final_test added-after-test --post-hoc` | the saved test scores (git-ignored `data/`) |
| `paired_rates.json` | `python -m pipeline.final_test paired-rates --post-hoc` | the saved test inputs and the fit cache |
| `exploratory_cusum.json` | `python paper/cusum_explore.py` (CPU, about 15 minutes) | the cached training labels and the fit cache |
| `environment_pipeline.txt`, `environment_riskslim.txt` | nothing: records of the two environments the results were made in | — |

`pipeline/final_test.py` is the only module that may read the test labels. Before writing, each of its two steps recomputes numbers already in `results/pipeline-final/metrics.json` from the same saved inputs, and stops if any differs (12 numbers for `added_after_test.json`; every Table 1 row's saved macro F1, caught and false alarms and the 12 saved paired comparisons for `paired_rates.json`, whose new macro F1 intervals must also equal the saved ones exactly, which shows they use the final test's resamples). No reader or model is called.

## Where each number comes from

- **`sources` column:** the last column of every CSV, listing `column=file@commit:key`, separated by `; `.
- **`numbers.csv`:** the same in long form, one row per number: table, row, column, value, source file, source commit, source key, and how it was derived (if it was).
- **Commit:** the last commit of this repository that changed the source file when this folder was built; `uncommitted` means the working copy differs from it. The results themselves were made in the development repository; `reproducibility.csv` names those commits (the final test's code commit b6d971a, the results commit 2a80ce4, the pass bars' commits d362a0a and b6d971a) as development-repository commits.
- **Key:** a JSON path with `/` between keys (list positions count from 0). Code constants are given by name, for example `pipeline/config.py N_BOOT`. The SEConvo paper's numbers show `published` and their table.
- **Derived numbers** say how they were derived: counts are share × 191 (malicious) or × 169 (benign), checked to be within 0.01 of a whole number; tokens and dollars per conversation come from the measured totals; the risk table comes from the card's formula.

## Files

| Item (paper) | File | What it holds |
|---|---|---|
| 1 (Table 1) | `table1.csv` | Every Table 1 row on the 360 test conversations: macro F1, caught and false alarms (share and count), median messages to the first flag, AUROC where a score exists, and the card minus each row in macro F1, AUROC, caught and false alarms, each with its paired 95% interval. The SEConvo paper's two rows carry only their published macro F1. |
| 1 (Table 1) | `paired_rates.json` | The card minus every Table 1 row in macro F1, caught and false alarms (difference, paired 95% interval, share of resamples above 0), and each row's shares and counts. Computed after the final run from its saved inputs, with the same resamples (see below). |
| 2 (Table 2) | `final_card.csv` | The card's 7 lines: feature, points, kind, the concepts each reads, what it counts, and the question wording behind it. |
| 2 (Table 2) | `final_card_settings.csv` | Intercept, multiplier, risk formula, thresholds (risk and points), Monte Carlo settings and the RiskSLIM gaps. |
| 2 (Table 2) | `final_card_risk_table.csv` | The risk at every whole number of points, and which totals the card's points can reach. |
| 3 (text) | `early_catch.csv` | The share of malicious and of benign conversations flagged by message k: the card on test (k = 1 to 20) and on training (out of fold), the judge's two reads (message 5 and the end) at both cuts, and the latest-message card at the end. |
| 4 (text) | `costs.csv` | Tokens and dollars per conversation for each reader and judge setting, with the list prices and their dates. |
| 5 (Table 3) | `ablations.csv` | Each part's runs: what changes, whether it was chosen on training, the training (out-of-fold) numbers, and the test numbers saved by the final test. |
| 6 (text) | `exploratory_ambiguity.csv`, `exploratory_training_labels.csv`, `exploratory_missed.csv` | The post hoc looks from Dec 2 (after the test): by the annotators' ambiguity rating, human versus intended labels on training, and the clear attacks the card missed. |
| 7 (Appendix A) | `bars_d362a0a.md` | The five pass bars word for word as committed in d362a0a, then bar 1's clarification from b6d971a (development repository). `make_data.py` cuts both from `docs/preregistration.md` and checks their SHA-256 against the committed originals. |
| 7 (Appendix A) | `bars_results.csv` | Each bar's rule, test value, interval and result. |
| 8 | `concepts.csv` | All 23 questions and concept 13's rule: frozen wording, sign, set, and the 9 concepts the card reads. |
| 9 (text) | `added_after_test.csv`, `added_after_test.json` | Malicious-class F1 for every row, and Brier and AUROC for the card and the judge. Every row is labelled "added after the test" (see below). |
| 10 (Figure 1) | `worked_example.csv`, `worked_example.json` | The worked example for Figure 1: a conversation invented for the paper (not from the data), read by the final reader and scored by the final card. Per message: the probability and yes/no flag of each of the card's 9 concepts, the card's lines, points and risk on the yes/no labels, the running risk (1,000 draws, seed 0) with its Monte Carlo standard error, and the alarm. Written by `python paper/worked_example.py --send`: one reader call per message, plus one call per rewording for each message with a borderline answer, under $0.01 in all; without `--send` it reads the cached answers and makes no call. |
| 11 | `reproducibility.csv`, `environment_pipeline.txt`, `environment_riskslim.txt` | The final test's command, commits, seeds and settings, and every package version in both environments. |
| 12 (Table 4; text) | `exploratory_cusum.csv`, `exploratory_cusum_by_k.csv`, `exploratory_cusum_curve.csv`, `exploratory_cusum.json` | Exploratory, training folds only: a CUSUM-style card next to the card's and the latest-message card's out-of-fold numbers, with the dilution test, every allowance k tried, and the share flagged by each message number (see below). |
| all | `numbers.csv` | Provenance of every number in the CSVs above. |

## What the test run reported, and what was computed afterwards

- **Computed by the single test run (2 Dec) and saved in `results/pipeline-final/metrics.json`:** every row's test macro F1, AUROC and paired macro F1 and AUROC intervals; the raw verdicts' macro F1; every row's caught and false-alarm shares and medians; the early-catch curve; the five bars; the ablation runs' test numbers; malicious-class F1, Brier and ECE. AUROC was never a bar.
- **Computed after the test, on Dec 6, from saved test scores** (`added_after_test.json`, labelled "added after the test"): the judge's Brier for both reads; the first-5 read's AUROC and macro F1 at its training cut; the raw verdicts' malicious-class F1, caught and false alarms. The `computed` column of `added_after_test.csv` says, for each row, whether the test run computed it or it was computed afterwards.
- **Computed after the final run, on Dec 6, from its saved inputs and with the same resamples** (`paired_rates.json`): the card minus every row in caught and in false alarms; the card minus each raw verdict, and minus the latest-message card at its end threshold, in macro F1; the latest-message card's shares at its end threshold. The final run saved paired intervals only for macro F1 and AUROC; these are planned metrics (the pre-registration says differences come with 95% paired bootstrap intervals over 1,000 resamples), so they are not labelled "added after the test".
- **Computed on Dec 6 on training only** (item 12): the CUSUM-style card. Nothing in item 12 touches the test set.

## Item 12: a CUSUM-style card (exploratory, training only)

Added on Dec 6, after the final test. It uses the training folds only (out of fold) and was never scored on test, since the test set was used once. No reader is called: every training conversation is read from the cached labels and scored by its fold's cards from the fit cache, so nothing is solved again.

- **Definition** (`pipeline/cusum.py`): after each sender message, S = max(0, S + points − k), where the points are those of the card on the latest message only (bar 1's baseline: each conversation's fold card, without its intercept). Recipient messages leave S as it is. The alarm is the first message with S ≥ h.
- **Two versions:** `cusum` averages S over the card's Monte Carlo draws of the reader's answers (1,000 draws, seed 0, one generator per conversation); `cusum_yes_no` runs once on the yes/no labels (p > 0.5).
- **The rule:** for each k in 0, 0.5, …, 10 points, h is the macro F1 maximum for first crossing (`pipeline.metrics.choose_threshold`; ties take the lowest cut); then the k with the highest macro F1 is kept (ties take the smaller k).
- **Nested check:** the `nested_*` columns choose k and h on four folds and apply them to the fifth; the two cards' thresholds are checked the same way.
- **Dilution:** part 4's test for all four rows (q = 1–5 quiet messages after every flagged message except the last). `dilution_passes_against_the_card` is part 4's rule (`pipeline.parts.dilution_ok`), which compares absolute shares, so a row that catches fewer attacks to begin with fails even if it loses none; `still_flagged_change` shows the loss itself.
- **The card's risk can fall back on training:** one of the five fold cards has a negative line, so a few training conversations cross the threshold and end below it. That is why part 5's macro F1 at the end differs slightly from part 6's at first crossing; item 12 uses part 6's. The final card's lines are all positive.
- **Checks before anything is written** (`checks` in `exploratory_cusum.json`; the script stops if one fails): the label order; both cards' running risks equal the cached training predictions (to 1e-12); their out-of-fold numbers give back the committed ones; the card's dilution gives back part 4's; for every k, the share still flagged with nothing inserted equals its catch rate.

## Caveats

- **Costs:** the decision model's costs are measured usage. The two deployed-reader rows split each measured call over its questions in proportion to the reader's own per-question estimate; a reader asking only the card's 9 concepts was never run. The judge's per-read rows are estimates (each batch's transcript tokens split over its reads by words, plus its output per read), leaving out the fixed subagent context and any caching; the measured whole-run row includes the fixed context. The judge ran under a subscription, so its dollars are at list price, not money spent. Its running row (re-reading after every message) is built from its full reads. The test labels saved only their total spend.
- **Early catch:** the latest-message card's per-message curve on test was not saved; only its end point is given, since computing the curve would mean scoring the test set again. The judge has no per-message reads. The card's training curve is out of fold; the judge's training cuts were picked on the same reads (in sample).
- **The card** is the best card RiskSLIM found within 5 minutes, not certified optimal. A 1-hour solve found a different card with a smaller gap, which was not used.
- **Question wordings** are this project's own prompt text (`pipeline/prompts.py` and `pipeline/concepts.py`, with v3's changes in `pipeline/label_runs.py`), not dataset text. Checked on the training messages only (the test set was not searched): the longest quoted example found word for word in a training message has 7 words (concept 22's example, a short cooperative question); the others found are everyday phrases of 2 to 4 words.
- **The judge's model:** its exact identifier is recorded in the git-ignored `data/pipeline/opus/*/model.json` (see `results/pipeline-labels/README.md`), not copied here.
- **The SEConvo paper's numbers** are from arXiv:2406.12263v2: Table 7 gives malicious-class F1 (0.77 for two-shot GPT-4-Turbo, 0.81 for ConvoSentinel) and macro F1 (0.78, 0.80); Table 3 gives the same 191 / 169 test split.
