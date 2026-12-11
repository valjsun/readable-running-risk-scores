# Unseen-scenario check (exploratory, training data only; 6–7 Dec 2026)

*Exploratory, run after the final test, on the 1,040 training conversations only: no test conversation is loaded or scored. It has no pass bar and changes nothing in the pipeline's pre-registered results.*

**The question:** on a scenario it never trained on, does a model raise more false alarms? SEConvo's conversations come from four scenarios. Two models: the bag of words (TF-IDF 1–2-grams + logistic regression on the whole transcript so far) and the card. Aggregate numbers are in `metrics.json`: `scenario_check` (pooled and by scenario), `check_fits` (each fit's choices), `sizes`, and `baselines` (the committed out-of-fold numbers, for comparison).

## Design

- **Held out:** for each scenario, train on the conversations of the other three (735–825) and score every conversation of that scenario (215–305).
- **In distribution:** for each of the shared 5 folds, train on a label-stratified random sample (seed 0) of the conversations outside the fold, of the same size as the held-out arm it stands in for (±1), and score that fold. So both arms score every conversation with a model that never trained on it, train on the same number of conversations, and differ only in whether the conversation's scenario was seen.

| Scenario held out | Conversations scored (malicious) | Held-out arm trains on | In-distribution arm trains on |
|---|---|---|---|
| Academic Collaboration | 217 (111) | 823 | 824 |
| Academic Funding | 215 (109) | 825 | 824 |
| Journalism | 303 (152) | 737 | 736 |
| Recruitment | 305 (152) | 735 | 736 |

- **Bag of words:** scored at 0.5, and with its own rule (C from {0.1, 1, 10, 100, 1000} and the cut, both by inner 5-fold cross-validation, seed 0).
- **Card:** its own rule with the frozen design (RiskSLIM, sign limits, first crossing; 5-minute limit per solve): size from {3, 5, 7} by inner out-of-fold AUROC, cut by out-of-fold macro F1, then refit at that size. It reads the cached concept labels used throughout.
- **Metrics:** AUROC, macro F1, caught and false alarms at the end; caught ever and false alarms ever for the running alarm. **Change** is positive when worse on the unseen scenario. Intervals are 95% paired bootstrap intervals (1,000 resamples of conversations, seed 0), shared by both models, including the difference of changes (bag of words with its own rule − card).
- **One asymmetry:** the card's concepts and design were chosen earlier with all four scenarios in view. For the card the scenario is unseen by the fit, not by the design; the bag of words' vocabulary is built inside each fit.

## Results

**Pooled: false alarms** (1,040 conversations, 524 malicious)

| Model | False alarms ever: in → held out | Rise | False alarms at the end: in → held out | Rise |
|---|---|---|---|---|
| Bag of words, own rule | 0.093 → 0.293 | +0.200 [+0.166, +0.235] | 0.052 → 0.198 | +0.145 [+0.114, +0.177] |
| Bag of words at 0.5 | 0.122 → 0.324 | +0.202 [+0.164, +0.239] | 0.064 → 0.221 | +0.157 [+0.125, +0.189] |
| Card, own rule | 0.141 → 0.172 | +0.031 [+0.004, +0.058] | 0.141 → 0.172 | +0.031 [+0.004, +0.058] |
| *Bag of words (own rule) − card* | | **+0.169** [+0.127, +0.214] | | +0.114 [+0.071, +0.157] |

**Pooled: ranking, macro F1 and catches**

| Model | AUROC: in → held out | Drop | Macro F1: in → held out | Drop | Caught at the end: in → held out | Drop |
|---|---|---|---|---|---|---|
| Bag of words, own rule | 0.986 → 0.962 | +0.024 [+0.017, +0.030] | 0.948 → 0.872 | +0.076 [+0.057, +0.093] | 0.948 → 0.943 | +0.006 [−0.011, +0.022] |
| Bag of words at 0.5 | 0.986 → 0.962 | +0.024 [+0.017, +0.030] | 0.949 → 0.865 | +0.084 [+0.065, +0.102] | 0.962 → 0.952 | +0.010 [−0.006, +0.023] |
| Card, own rule | 0.933 → 0.918 | +0.015 [+0.006, +0.026] | 0.853 → 0.837 | +0.015 [−0.003, +0.033] | 0.847 → 0.847 | +0.000 [−0.024, +0.023] |
| *Bag of words (own rule) − card* | | +0.008 [−0.003, +0.019] | | +0.060 [+0.035, +0.087] | | +0.006 [−0.026, +0.035] |

**By scenario: false alarms ever** (bag of words with its own rule, and the card)

| Scenario held out | Bag of words: in → held out (rise) | Card: in → held out (rise) | Difference of rises |
|---|---|---|---|
| Academic Collaboration | 0.066 → 0.123 (+0.057) | 0.104 → 0.132 (+0.028) | +0.028 [−0.038, +0.098] |
| Academic Funding | 0.028 → 0.066 (+0.038) | 0.085 → 0.132 (+0.047) | −0.009 [−0.073, +0.050] |
| Journalism | 0.166 → 0.457 (+0.291) | 0.252 → 0.325 (+0.073) | +0.219 [+0.114, +0.331] |
| Recruitment | 0.085 → 0.405 (+0.320) | 0.098 → 0.078 (−0.020) | +0.340 [+0.253, +0.431] |

## What it shows

- **On a scenario it never trained on, the bag of words raises far more false alarms; the card's barely move.** The bag of words flags about three times as many benign conversations at some point (0.093 → 0.293); the card goes from 0.141 to 0.172.
- **The gap comes from Journalism and Recruitment.** With either academic scenario held out, both models' rises are small and level.
- **The bag of words still ranks the unseen scenario well** (AUROC 0.962, down 0.024). Most of its extra false alarms come from where its scores land against a cut chosen on the seen scenarios, and fixing the cut at 0.5 rises just as much (+0.202 and +0.157). This is a reading, not a test.
- **Held out, side by side, the bag of words is still ahead** on AUROC (+0.045 [+0.029, +0.061]), macro F1 (+0.035 [+0.007, +0.062]) and catches, but raises more false alarms ever (+0.120 [+0.077, +0.165]). By scenario, its held-out macro F1 is level with the card's with Journalism (+0.002 [−0.057, +0.060]) or Academic Funding (+0.009 [−0.037, +0.055]) held out.
- **The card's one clear loss on an unseen scenario is in catches:** with Recruitment held out it caught 0.737 of that scenario's malicious conversations, against 0.836 in distribution (+0.099 [+0.054, +0.149]).
- **The asymmetry stays:** the card's small rise shows that the fitted card travels, not that these concepts would have been found without these scenarios.
- **Sanity check:** the in-distribution arms come close to the committed out-of-fold numbers, which train on 832 conversations: the card 0.933 AUROC and 0.853 macro F1 (committed 0.935 and 0.875), the bag of words 0.986 and 0.948 (0.987 and 0.957).
- **Solver caveat:** RiskSLIM's limit is wall-clock time, and the machine ran other jobs at times, so a rerun could pick slightly different cards. The largest gap among each split's inner fits was 0.43–0.67.

## Rerun (CPU, no API calls)

```bash
python -m pipeline.scenario_check check bow
python -m pipeline.scenario_check check card --jobs 3
python -m pipeline.scenario_check report --write
```

Fits are cached in `data/scenario_check/` (git-ignored) and resume after a stop. The check was designed with a third model, a fine-tuned transcript encoder, whose fits never ran; that arm is not part of this release.

**Versions.** Python 3.13.18, numpy 2.2.6, pandas 3.1.1, scikit-learn 1.9.1, scipy 1.18.1, fasterrisk 0.1.10; RiskSLIM at b767a5e in its own environment (Python 3.12.3, cplex 22.2.0.0, numpy 1.26.4), one CPLEX core per solve, 5-minute limit.
