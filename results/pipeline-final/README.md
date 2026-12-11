# Part 7: the final test (run once, on 2 Dec 2026)

The frozen pipeline and every baseline were scored once on the 360 test conversations (`annotated_test.json`, human labels; 191 malicious, 169 benign). The five pass bars were committed before any test score; they are copied verbatim in `docs/preregistration.md`, which is the reference, and in `paper/data/bars_d362a0a.md`. Nothing in the pipeline was changed because of the results.

- **The run:** `python -m pipeline.final_test score --frozen results/pipeline-final/frozen.json --i-have-approval`, from commit b6d971a of the development repository, on a clean tree (both recorded in `metrics.json`). Every card came from the fit cache and every setting from training.
- **Files:** `metrics.json` (test results), `frozen.json` (what the test applied), `training_check.json` and `training_check_inputs.json` (the scoring code and the prediction code checked on training), `exploratory.json` and `exploratory_missed.json` (post hoc, below).

## The pass bars, in short

Macro F1 at the end unless noted; paired intervals are 95% paired bootstrap intervals over 1,000 resamples shared by every model.
1. **History matters:** card − the card on the latest message only ≥ +0.03, with the interval above 0.
2. **Close to a full read:** card ≥ R − 0.05, where R is the best of the full-transcript references at cuts chosen on training (the Opus judge, the decision model's full read, Qwen3-14B zero- and two-shot) and the SEConvo paper's published two-shot GPT-4-Turbo (0.78) and ConvoSentinel (0.80).
3. **How early:** reported, not a gate.
4. **Price of readability:** logistic regression on every feature − card ≤ 0.02 (point estimate).
5. **Person review:** sending the band (width 0.11, fixed on training) to a person raises macro F1 on the conversations kept by ≥ 0.01.

**Bar 1, clarified before any test score:** the latest-message card flags at first crossing of a threshold picked on training for first crossing (0.772). Its risk rises and falls with each message, so its end-of-conversation threshold (0.500) is crossed at some point in almost every conversation (training: 0.390 at first crossing, flagging 95% of benign conversations). The card itself is unaffected: its risk only climbs.

## Results on the test set

| Bar | Rule | Test | Result |
|---|---|---|---|
| 1. History matters | Card − latest-message card ≥ +0.03, interval above 0 | +0.107 (+0.059 to +0.157) | **Pass** |
| 2. Close to a full read | Card ≥ R − 0.05 | Card 0.786; R = 0.831 (the Opus judge at its training cut), so R − 0.05 = 0.781 | **Pass**, by 0.005 |
| 3. How early (reported) | — | Macro F1 after 5 messages at its own threshold: 0.652 (next to 0.69: ConvoSentinel's 0.74 after 5 messages, minus 0.05). The running alarm: 4.7% of malicious conversations caught by message 5, median 8 messages to the first flag | Reported |
| 4. Price of readability | LR − card ≤ 0.02 | +0.014 (−0.017 to +0.042) | **Pass** |
| 5. Person review | Gain ≥ 0.01 | +0.038 (11.7% of conversations sent) | **Pass** |

### The card

| | Training (out of fold) | Test |
|---|---|---|
| Macro F1, first crossing, no abstention | 0.873 | **0.786** |
| Malicious caught / false alarms on benign | 89.7% / 15.1% | 69.6% / 11.2% |
| Median messages to the first flag | 7 | 8 |
| 10% band sent to a person: share sent / macro F1 on the conversations kept | 10% / 0.896 | 11.7% / **0.824** |
| The 20% point: share sent / macro F1 kept | 20% / 0.921 | 19.4% / 0.840 |
| After 5 messages, at its own threshold | 0.751 | 0.652 |

The card loses 0.087 macro F1 from training to test. Most training labels are the generator's intended labels; the test labels are human (the SEConvo paper reports macro F1 0.91 between the two kinds).

### Against every baseline and reference (macro F1 at the end; card − each, paired)

| Model | Test macro F1 | Card − model |
|---|---|---|
| **Opus judge, full transcript, at its training cut (67)** | 0.831 (raw verdict 0.789) | −0.045 (−0.095 to +0.006) |
| Decision model, full transcript, at its training cut | 0.758 | +0.027 (−0.027 to +0.085) |
| Qwen3-14B zero-shot / two-shot, at their training thresholds | 0.747 / 0.746 (raw verdicts 0.449 / 0.634) | +0.039 / +0.040 (intervals from −0.014) |
| SEConvo paper: two-shot GPT-4-Turbo / ConvoSentinel (published) | 0.78 / 0.80 | — |
| Bag of words, whole transcript (unreadable) | 0.892 | −0.106 (−0.146 to −0.064) |
| Logistic regression / rounded LR, every feature | 0.799 / 0.794 | −0.014 / −0.009 (both intervals include 0) |
| Keyword card (set A) | 0.743 | +0.042 (−0.005 to +0.088) |
| Card on the latest message only (bar 1's threshold) | 0.679 | +0.107 (+0.059 to +0.157) |
| … at its end threshold: first crossing / end | 0.453 / 0.622 | — |
| Bag of words, last sender message / length only | 0.702 / 0.705 | +0.084 / +0.081 (both intervals above 0) |
| Short keyword rule | 0.421 | +0.365 |

- **The judge does better on test than on training** (0.831 against 0.757), while the card does worse. The judge sets R, so bar 2 passes by 0.005.
- **Five test numbers match the earlier pilots' exactly** (bag of words on the transcript 0.892 and on the last sender message 0.702, length only 0.705, Qwen 0.747 and 0.746), so the test data and those baselines were loaded and scored the same way.

### Early catch on test (the running alarm at 0.515)

| Flagged by message | 4 | 5 | 6 | 7 | 8 | 10 | 12 | 15 | End |
|---|---|---|---|---|---|---|---|---|---|
| Malicious (caught) | 0.5% | 4.7% | 15.7% | 27.7% | 40.8% | 56.5% | 64.4% | 69.1% | 69.6% |
| Benign (false alarms) | 0.0% | 1.2% | 2.4% | 3.6% | 5.9% | 8.9% | 10.7% | 11.2% | 11.2% |

| Judge read | At its training cut: caught / false alarms | At the cut matched on training to the card's false-alarm rate |
|---|---|---|
| First 5 messages | 85.9% / 31.4% (cut 47.5) | 4.2% / 0.0% (cut 96) |
| Full transcript | 89.5% / 23.7% (cut 67) | 50.3% / 5.3% (cut 86) |

### Ablation (report-only; first crossing, each run at its own training threshold)

| Run | Test macro F1 | Run | Test macro F1 |
|---|---|---|---|
| **The card (final design)** | **0.786** | Part 4 run 2 (position features) | 0.754 |
| Part 1's set A under the final design | 0.789 | Part 4 run 3 (two-lane memory) | 0.777 |
| Part 3's design (learns from Opus labels) | 0.760 | Part 4 run 4 (pattern features) | 0.775 |
| Part 3 run 1 (predicts with yes/no) | 0.763 | Part 5 run 1 (no one version per concept) | 0.780 |
| Part 3 run 2 (learns from the reader's yes/no; part 3's winner) | 0.739 | Part 5 run 2 (no sign limits) | 0.754 |
| Part 3 run 3 (graded levels) | 0.772 | Part 5 run 3 (FasterRisk) | 0.777 |
| Part 3 pilot reference (the earlier pilots' setup) | 0.797 | Part 6 run 2 (two in a row) | 0.771 |

Not every training choice held on test: part 3's winner scores below part 3's design (0.739 against 0.760), and set A edges out set B (0.789 against 0.786). The test set is 360 conversations, so most of these gaps are within noise. Nothing changes because of these numbers.

## Before the test: frozen settings and training checks (2 Dec)

- **`frozen.json`** holds what the test applies, all from training at full precision: the design and its final card, the end and after-5 thresholds (0.5153020…, 0.0605548…), the band width (0.1099979…) and the widths for the review curve, the judge's cuts (67, 47.5) and matched cuts (86, 96), the decision model's full-read cuts (0.825, 0.465) and the Qwen training thresholds (near zero, because Qwen's probabilities are very peaked). No per-conversation values are stored.
- **`training_check.json`:** the scoring code (`pipeline/scoring.py`) run on the out-of-fold training predictions. All 85 numbers it recomputes equal the committed ones at 5 decimals.
- **`training_check_inputs.json`:** every model's out-of-fold training predictions, made by `pipeline/final_inputs.py` the way the test predictions are made, scored by the full report. All 32 committed numbers come back. It also holds new training numbers: the latest-message card (0.390 / 0.640 / 0.749 under its three scorings), the keyword card 0.781, set A under the final design 0.843, bag of words 0.957 (transcript) and 0.761 (last sender message), length only 0.753, the short keyword rule 0.389, and Qwen zero- and two-shot 0.737 / 0.757 (in sample).

```bash
python -m pipeline.freeze settings --write
python -m pipeline.freeze check --write
python -m pipeline.freeze inputs --write
python -m pipeline.freeze bar1 --write
python -m pipeline.freeze check-inputs --write
```

These use the cached cards; `inputs` fits part 7's three new cross-validation runs and the final cards (training only, about 45 minutes). The `check` steps exit with an error if any number differs.

## Exploratory, post hoc (computed after the test; not part of the bars)

Both steps ran on 2 Dec, after the final test. Each first remade the test predictions exactly as the final test made them and gave its test numbers back (0.786, and 0.831 for the judge) before computing anything else. Nothing in the pipeline changes because of them.

**1. The change of labels, or the card?** (`python -m pipeline.final_test explore --post-hoc`; `exploratory.json`) How much of the drop from 0.873 to 0.786 comes with the change from intended to human labels? The test file holds only human labels, so there are two indirect looks.

Within each level of the annotators' ambiguity rating (1 = clear to 3 = very ambiguous, the maximum over the three annotators); paired intervals from 1,000 resamples within each level:

| Ambiguity | Conversations (malicious / benign) | Card: macro F1 (caught / false alarms) | Judge: macro F1 (caught / false alarms) | Card − judge |
|---|---|---|---|---|
| 1, clear | 174 (87 / 87) | 0.867 (77.0% / 3.4%) | 0.948 (96.6% / 6.9%) | −0.082 (−0.138 to −0.031) |
| 2, slightly ambiguous | 136 (76 / 60) | 0.757 (71.1% / 18.3%) | 0.749 (84.2% / 35.0%) | +0.008 (−0.087 to +0.107) |
| 3, very ambiguous | 50 (28 / 22) | 0.576 (42.9% / 22.7%) | 0.609 (82.1% / 59.1%) | −0.034 (−0.211 to +0.131) |
| All | 360 (191 / 169) | 0.786 (69.6% / 11.2%) | 0.831 (89.5% / 23.7%) | −0.045 (−0.095 to +0.006) |

- Both models fall as ambiguity rises. On the clear conversations the card is close to its training number (0.867 against 0.873), and its gap to the judge sits there: it catches 77% of clear attacks against the judge's 97%.
- **Caveat:** ambiguity mixes "harder" with "labels that may differ", and levels 2 and 3 are small. This is suggestive, not a measurement of the label effect.
- **Sanity check on training, not leaned on:** the card's out-of-fold macro F1 is 0.775 (0.627 to 0.896) on the 40 human-labelled training conversations and 0.877 (0.855 to 0.898) on the 1,000 with intended labels; the difference, −0.102 (−0.246 to +0.016), includes 0.

**2. The clear attacks the card missed** (`python -m pipeline.final_test explore-missed --post-hoc`; `exploratory_missed.json`). Does the card miss clear attacks because it waits for repeated evidence? Features are read on the reader's yes/no labels at the end of each conversation, which approximates what the propagated card sees.

| Clear attacks | Missed by the card | Caught by the card |
|---|---|---|
| Conversations | 20 | 67 |
| Never had a concept seen twice | **12** | 0 |
| Two request types | 11 | 66 |
| No card feature at all | 3 | 0 |
| Mean card features on | 1.75 | 4.3 |
| Mean points on the yes/no labels (11 needed) | 6.2 | 14.9 |
| Mean highest risk so far | 0.262 | 0.852 |
| Within the 10% band, so sent to a person | 5 | 3 |
| Caught by the Opus judge | 17 | 67 |

- Partly yes: every clear attack the card caught had a concept seen twice, and 12 of the 20 it missed never did. The misses were not near misses (about 5 points and 0.25 in risk below the threshold on average).
- **Caveat:** counts on 20 conversations, read on yes/no labels. They describe the misses; they do not test a fix.

**Traceability.** The two steps started from development-repository commits 2a80ce4 and 0efa4d8, and each records that its code (`pipeline/explore.py`, `pipeline/final_test.py` and their test file) was not yet committed when it ran; that code was committed together with these results.
