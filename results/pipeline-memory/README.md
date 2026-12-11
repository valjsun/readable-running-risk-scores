# Part 4: memory features (1 Dec 2026)

Training conversations only; decision rules written down before any run. Aggregate numbers are in `metrics.json`. The design entering part 4 is part 3's: the card learns from the reader's yes/no labels and predicts with its probabilities, propagated.

**Outcome:** run 1 replaces the design. It keeps "so far" features plus the info ladder and breadth, and drops the recent windows.
- It beats the design by 0.018 out-of-fold macro F1 (paired bootstrap interval +0.001 to +0.035).
- It passes the dilution test, and its Brier score is lower (0.101 against 0.111).

## Runs (out of fold, end of the conversation)

| Run | Features offered | Size | Macro F1 | AUROC | Brier | ECE | Still flagged: no insertion / mean of 1–5 | Qualifies |
|---|---|---|---|---|---|---|---|---|
| Design | So far + recent windows + ladder and breadth | 5 | 0.857 | 0.924 | 0.111 | 0.036 | 0.849 / 0.845 | — |
| **1** | **So far + ladder and breadth** | 7 | **0.875** | 0.935 | 0.101 | 0.039 | 0.897 / 0.887 | **Yes, the winner** |
| 2 | Design + position features | 7 | 0.865 | 0.936 | 0.102 | 0.028 | 0.857 / 0.771 | No: gain 0.009, dilution fails |
| 3 | Two-lane (rare concepts so far only, common ones windows only) | 7 | 0.802 | 0.875 | 0.143 | 0.023 | 0.964 / 0.947 | No: gain −0.055 |
| 4 | Design + pattern features | 7 | 0.854 | 0.930 | 0.107 | 0.033 | 0.865 / 0.799 | No: gain −0.003, dilution fails |

- **The dilution test** inserts k quiet messages after every flagged message except the last, and counts the share of malicious conversations still flagged. Every k from 1 to 5 is in `metrics.json`.
- **Paired bootstrap intervals for macro F1 against the design:** run 2 +0.009 (−0.011 to +0.028); run 3 −0.055 (−0.082 to −0.028); run 4 −0.003 (−0.020 to +0.015).

## What the runs show
- **Recent windows cost more than they add here.** Dropping them gains 0.018, and the flags survive inserted quiet messages better (88.7% against 84.5%), since "so far" features don't age out.
- **Position features break when quiet messages are inserted,** as expected from the earlier pilots: one inserted message drops run 2 from 85.7% still flagged to 77.1%.
- **Pattern features** fade from two inserted messages on (78% still flagged).
- **Two-lane memory** flags robustly but scores far lower.

## Rerun

```bash
python -m pipeline.parts part4 --jobs 4
```

Caches and versions as in part 3.
