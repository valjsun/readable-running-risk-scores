# Part 5: the card (1 Dec 2026)

Training conversations only; decision rules written down before any run. The runs measure the price of each constraint, and the design stays.
- **Files:** aggregate numbers in `metrics.json`; the final card in `points_design_5min.csv`, and its 1-hour version in `points_design_1h.csv`.
- **The design entering part 5** (part 4's choice): set B, read by the decision model; the card learns from the reader's yes/no labels and predicts with its probabilities, propagated; "so far" features plus the ladder and breadth; RiskSLIM on a FasterRisk shortlist, with the sign limits and one version per concept.

## Prices (out of fold, end of the conversation)

| Run | What changes | Size | Macro F1 | AUROC | Brier | ECE | Macro F1, after 5 |
|---|---|---|---|---|---|---|---|
| Design | RiskSLIM, all constraints | 7 | 0.875 | 0.935 | 0.101 | 0.039 | 0.751 |
| 1 | No "one version per concept" | 7 | 0.859 | 0.930 | 0.107 | 0.026 | 0.741 |
| 2 | No sign limits | 7 | 0.862 | 0.935 | 0.103 | 0.027 | 0.744 |
| 3 | FasterRisk instead of RiskSLIM (constraints as run 1) | 7 | 0.869 | 0.938 | 0.100 | 0.034 | 0.749 |
| LR | Logistic regression, real-valued weights, every feature | C 1.0 | 0.905 | 0.967 | 0.072 | 0.039 | 0.798 |
| Rounded LR | LR weights rounded to −5…+5, every feature | C 0.32 | 0.901 | 0.964 | 0.076 | 0.050 | 0.791 |

| Price (paired bootstrap) | Macro F1 | AUROC |
|---|---|---|
| Dropping one version per concept (run 1 − design) | −0.016 (−0.034 to +0.001) | −0.006 (−0.015 to +0.003) |
| Dropping the sign limits (run 2 − design) | −0.013 (−0.031 to +0.003) | −0.001 (−0.009 to +0.008) |
| What RiskSLIM adds over FasterRisk (run 1 − run 3) | −0.011 (−0.025 to +0.004) | −0.009 (−0.017 to −0.001) |
| Readability: LR − design | +0.030 (+0.011 to +0.048) | +0.031 (+0.020 to +0.043) |
| Optimizing points vs rounding: rounded LR − design | +0.026 (+0.006 to +0.045) | +0.029 (+0.018 to +0.040) |

- **The constraints cost nothing measurable; dropping them scores lower,** though both intervals touch zero. Without them each 5-minute RiskSLIM solve searches a larger space and seems to end further from its best card.
- **Within 5 minutes, RiskSLIM does not beat FasterRisk** under the same constraints (FasterRisk ahead by 0.011 macro F1, and by 0.009 AUROC with an interval above zero).
- **The price of readability is about 0.03 macro F1 and 0.03 AUROC** against logistic regression on every feature. Rounded LR keeps most of LR's score, so the price comes mostly from using 7 features, not from integer points.

## The final card, and the 1-hour certificate check

Fit on all 1,040 training conversations at size 7. Risk = sigmoid((intercept + points) / multiplier), with multiplier 1.87 and intercept −10.

| Feature | Concept | 5-minute solve (final) | 1-hour solve |
|---|---|---|---|
| `ask_identity_ge2` | c01 | +3 | |
| `any_ask_research` | c05 | +4 | |
| `ask_research_ge2` | c05 | | +4 |
| `urgency_ge2` | c06 | +5 | +5 |
| `flattery_ge2` | c07 | | +1 |
| `any_private_or_move` | c10 | +2 | +4 |
| `shares_sensitive_ge2` | c15 | +3 | +3 |
| `acknowledges_then_presses_ge2` | c20 | +4 | +5 |
| `info_types_ge2` | ladder and breadth | +4 | +4 |
| RiskSLIM gap | | 0.352 | 0.261 |
| Objective (lower is better) | | 0.34115 | 0.34017 |

- **The card changes with the longer solve:** one feature leaves and one enters, c05 moves from "asked at least once" to "asked twice or more", and two features gain points.
- **Even an hour does not certify the card:** the gap closes only from 0.35 to 0.26, and twelve times the solving time improves the objective by 0.3%.
- **So the 5-minute card is a good card, not a proven best one,** and a longer solve can still swap features. The largest gap among the design's 15 cross-validation fits was 0.68.

## Rerun

```bash
python -m pipeline.parts part5 --jobs 4
```

The 1-hour solve runs in its own thread on one core while the other runs share the rest; its card is cached in `data/pipeline/fits/`. Versions as in `results/pipeline-concepts/`.
