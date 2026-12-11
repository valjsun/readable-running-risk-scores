# Part 3: carrying the reader's doubt into the risk (1 Dec 2026)

Training conversations only, on the shared 5-fold split; decision rules written down before any run. Aggregate numbers are in `metrics.json`.

**Outcome:** run 2 replaces the design. The card now learns from the reader's own yes/no labels instead of the Opus labels, and still predicts with the reader's probabilities, propagated over 1,000 draws.
- It beats the design by 0.0115 out-of-fold macro F1, past the 0.01 margin.
- Its Brier score is lower (0.111 against 0.139), so the Brier stop does not apply.

**Setup entering part 3:** set B (part 1), the decision model as the reader, the card learning from the Opus labels and predicting with propagated probabilities, RiskSLIM on a FasterRisk shortlist with the sign limits, one version per concept and the design's memory features.

**Part 1 replayed first.** Part 1's set-B run was solved again into the fit cache; its 15 cards gave part 1's out-of-fold scores exactly. So the step from part 1 to part 3's design measures only the swap from Opus labels to the reader at prediction time: macro F1 0.854 → 0.845, AUROC 0.924 → 0.921.

## Runs (out of fold, end of the conversation unless noted)

| Run | What changes | Size | Macro F1 | AUROC | Brier | ECE | Macro F1, after 5 |
|---|---|---|---|---|---|---|---|
| Design | Learns from Opus labels; predicts with the reader's probabilities, propagated | 7 | 0.845 | 0.921 | 0.139 | 0.132 | 0.726 |
| 1 | Predicts with the reader's yes/no (cut at 0.5) | 7 | 0.823 | 0.901 | 0.149 | 0.123 | 0.714 |
| **2** | **Learns from the reader's yes/no** | 5 | **0.857** | 0.924 | 0.111 | 0.036 | 0.738 |
| 3 | Adds graded levels for the 6 vague concepts | 5 | 0.834 | 0.917 | 0.147 | 0.141 | 0.684 |
| Pilot reference | Learns from and predicts with the reader's yes/no (the earlier pilots' setup; reported only) | 7 | 0.827 | 0.911 | 0.122 | 0.045 | 0.735 |

Paired bootstrap intervals for macro F1 against the design: run 1 −0.022 (−0.035 to −0.009); run 2 +0.012 (−0.013 to +0.037), ahead in 81% of resamples; run 3 −0.011 (−0.034 to +0.014); pilot reference −0.018 (−0.041 to +0.008).

## What the runs show
- **Propagation earns its place.** Predicting from the reader's yes/no (run 1) loses 0.022, with an interval below zero.
- **Learning from the Opus labels is poorly calibrated here** (ECE 0.132). The reader says yes more often than Opus on several concepts (c10: 12.5% of sender messages against 2.1%), so the card sees more yes answers at prediction than in training. Learning from the reader's own labels removes the mismatch (ECE 0.036) and scores 0.012 higher; the interval for that gain includes zero, while the rule's point estimate clears the margin.
- **Graded levels don't help** (run 3, −0.011).
- **The earlier pilots' setup** (pilot reference) is 0.018 below the design; run 2 differs from it only in propagating, and is 0.029 higher.

## Rerun

```bash
python -m pipeline.parts part3 --jobs 4
```

Runs are cached in `data/pipeline/parts/part3/` and cards in `data/pipeline/fits/` (git-ignored); a rerun reuses them and rewrites the same file. Versions as in `results/pipeline-concepts/`.
