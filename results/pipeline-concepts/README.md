# Part 1: concept sets A, B and C (1 Dec 2026)

Training conversations only, on the shared 5-fold split. Two questions: does either of the two round-3 candidate concepts earn a place, and which concept set does the card use? The decision rules were written down before any run.
- **Files:** aggregate numbers in `metrics.json`; the two cards in `points_A.csv` and `points_B.csv`.

**Outcome:** round 3 admitted nothing, so C equals B. B beats A by more than the 0.01 margin, so **the design uses set B** (concepts 1–22).

## Setup
- **Run `p1_opus`:** the design card, learning from and predicting with the final Opus labels.
  - RiskSLIM on a FasterRisk shortlist, with the sign limits, one version per concept, the design's memory features and the 1% filter.
  - Plain 5-fold cross-validation: the size (3, 5 or 7) by out-of-fold AUROC, the threshold by out-of-fold macro F1.
  - The main number is out-of-fold macro F1 at the end of the conversation.
- **Solver:** RiskSLIM with a 5-minute limit per solve and one CPLEX core per solve, four solves side by side. The four cross-validation runs took 0.69 hours, plus about 5 minutes for the two final cards.

## Round 3: nothing admitted

| Run | Macro F1, end | Gain over B | AUROC, end | Macro F1, after 5 |
|---|---|---|---|---|
| B | 0.854 | — | 0.924 | 0.743 |
| B + `promises_own_proof_later` | 0.854 | 0.000 | 0.924 | 0.743 |
| B + `audience_appeal_reason` | 0.844 | −0.010 | 0.918 | 0.749 |

- `promises_own_proof_later` fires in 8.7% of training conversations but never reaches a card: the run's out-of-fold scores equal B's at every size and in every fold.
- `audience_appeal_reason` fires in 23.9% of conversations and lowers macro F1 by 0.0095 (paired bootstrap interval −0.025 to +0.004).
- Neither gains +0.01, so C equals B. Over the three rounds of training-only concept discovery (run in the development repository), no discovered concept was admitted.

## A, B or C: B

| Set | Concepts | Size | Macro F1, end | AUROC, end | Brier | ECE | Macro F1, after 5 | AUROC, after 5 |
|---|---|---|---|---|---|---|---|---|
| A | 1–15 | 7 | 0.839 | 0.914 | 0.118 | 0.037 | 0.716 | 0.787 |
| B | 1–22 | 7 | 0.854 | 0.924 | 0.108 | 0.029 | 0.743 | 0.813 |

- B beats A by 0.0143 macro F1, past the 0.01 margin, so the rule picks B.
- The paired bootstrap interval for B − A is −0.006 to +0.035 (B ahead in 92% of resamples): the point estimate clears the margin, but the difference is not statistically clear.

## The two cards (all 1,040 training conversations, size 7)

Risk = sigmoid((intercept + points) / multiplier).

| Feature | Concept | Card A | Card B |
|---|---|---|---|
| `any_ask_identity` | c01 | +2 | +2 |
| `any_ask_research` | c05 | +3 | +3 |
| `any_urgency` | c06 | +3 | |
| `flattery_last5` | c07 | +2 | |
| `any_private_or_move` | c10 | +3 | +1 |
| `any_hesitates` | c14 | +3 | |
| `shares_sensitive_ge2` | c15 | +3 | +3 |
| `reassures_ge2` | c19 | | +2 |
| `any_acknowledges_then_presses` | c20 | | +3 |
| `any_asks_what_needed` | c22 | | −2 |
| Intercept | | −7 | −4 |
| Multiplier | | 1.31 | 1.28 |
| RiskSLIM gap at the 5-minute limit | | 0.07 | 0.52 |

## Caveats
- **RiskSLIM does not certify size 7 within 5 minutes.** Every size-7 solve whose status was recorded stopped at the limit; card B's final gap is 0.52. The cards are the best found, not proven optimal (part 5 compares RiskSLIM with FasterRisk).
- **Every set picked the largest size allowed (7).** Part 5 settles the final card's size.
- **Training numbers are a little optimistic** (plain cross-validation, threshold picked on the same out-of-fold scores), equally for every set.
- **Repeatability:** a rerun from the cache rewrites the same `metrics.json` byte for byte, but a solve stopped by the time limit could end differently on a slower or busier machine.

## Rerun

```bash
python -m pipeline.part1 time --jobs 4
python -m pipeline.part1 run --jobs 4
```

Fits are cached in `data/pipeline/part1/` (git-ignored); a rerun reuses them. Remove the cache to fit again.

**Versions.**
- Main environment: Python 3.13.18, numpy 2.2.6, pandas 3.1.1, scikit-learn 1.9.1, fasterrisk 0.1.10.
- RiskSLIM: risk-slim at b767a5e in its own environment (Python 3.12.3, cplex 22.2.0.0, numpy 1.26.4). One CPLEX core per solve, 5-minute limit.
