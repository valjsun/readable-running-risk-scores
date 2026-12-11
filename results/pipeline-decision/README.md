# Part 6: the decision (1 Dec 2026; additions on 2 Dec)

Training conversations only, out of fold, with part 5's design and its cached cards. The decision rules were written down before any run; the runs and curves were reported first, and the choices below were made afterwards, the same day, on these training numbers only. Aggregate numbers are in `metrics.json`. The running risk's threshold is 0.515, the out-of-fold macro F1 maximum at the end.

## The choices
- **Alarm:** first crossing (the design).
- **Main number:** no abstention, macro F1 0.873, so the card meets the baselines on equal footing.
- **Second headline:** the pre-planned 10% band, with unsure conversations sent to a person: macro F1 0.896 on the conversations kept (0.921 at 20%).
- **Reported as findings:** the pretend expert and the judge cascade (below). The pretend expert has no test-set version, since no test message has Opus labels.

## The alarm rules

| Run | Macro F1 | Malicious flagged | False alarms on benign | Messages to the first flag (median, malicious) | Deferred | Macro F1 on the conversations kept |
|---|---|---|---|---|---|---|
| Design: first crossing, abstain in the 10% band | 0.873 | 89.7% | 15.1% | 7 | 10% | 0.896 |
| 1: no abstention | 0.873 | 89.7% | 15.1% | 7 | — | — |
| 2: two messages in a row above the threshold | 0.864 | 86.6% | 14.0% | 8 | — | — |

Abstaining changes no flag, only which conversations are handed on. The 10% band is a width of 0.11 around the threshold, on the highest risk so far.

## What happens to unsure conversations (the same unsure set, as the band widens)

| Share sent on | Person reviews it: macro F1 on the conversations kept | Pretend expert: resolved / still deferred / macro F1 decided | Judge cascade: accuracy / macro F1 (all conversations) | Judge cascade: dollars per conversation |
|---|---|---|---|---|
| 0% | 0.873 | — | 0.873 / 0.873 | $0.0033 |
| 5% | 0.883 | 77% / 1.2% / 0.874 | 0.869 / 0.869 | $0.0038 |
| 10% | 0.896 | 84% / 1.6% / 0.875 | 0.866 / 0.866 | $0.0043 |
| 20% | 0.921 | 75% / 4.9% / 0.881 | 0.872 / 0.872 | $0.0052 |
| 30% | 0.935 | 60% / 11.9% / 0.890 | 0.861 / 0.860 | $0.0061 |
| 40% | 0.954 | — | 0.846 / 0.845 | $0.0071 |

- **A person reviewing the unsure conversations** gives the usual Conceptual Safeguards curve.
- **The pretend expert** confirms concepts against the Opus labels. Most unsure conversations leave the band, but macro F1 on the decided ones barely moves (0.873 → 0.875 at 10%). It is optimistic by construction, since it always agrees with the Opus labels.
- **The judge cascade hurts.** The judge at its training cut (67) reaches macro F1 0.757 on its own, below the card, so handing it the unsure conversations lowers accuracy as the band widens, and costs more. The judge's part of the dollars is an estimate.

## Costs per conversation (training conversations, list prices)

| What | Calls or reads | Tokens | Dollars | Source |
|---|---|---|---|---|
| Card's reader: the frozen wording, one call per message | 11.9 calls (142 questions) | 30,518 | $0.0031 | Measured |
| Card's reader: borderline answers asked again, two rewordings | 6.9 calls | 2,755 | $0.0003 | Measured |
| **Card's reader, in all** | | **33,273** | **$0.0033** | Measured |
| Card's reader as deployed: only the card's concepts, every message | 11.9 messages (8 or 1 questions) | 12,704 | $0.0013 | Measured, split by an estimate |
| Card's reader as deployed: only the card's concepts, stopping at the first alarm | 9.6 messages | 10,287 | $0.0010 | Measured, split by an estimate |
| Judge, one full read | 1 read | 1,408 (1,152 in, 256 out) | $0.0097 | Estimate |
| Judge reading the conversation again after every message | 11.9 reads | 10,425 (7,387 in, 3,037 out) | $0.090 | Estimate |

- **Prices:** the decision model at $0.10 per million input tokens (its usage shows no output tokens); the judge at the list price of the Opus model it ran on, $4 per million input and $20 per million output tokens.
- **The card's reader asks one question per concept per message,** one call per message: 20 questions per sender message (set B's 18 sender concepts plus round 3's two candidates, asked in the same pass) and 3 per recipient message. The API counts the framing and the message once per question.
- **The deployed reader asks only what the card reads:** c01–c05, c06, c10 and c20 on sender messages, c15 on recipient messages. Each measured call is split over the questions it asked in proportion to the reader's own per-question estimate; a reader asking only these questions was not run.
- **The judge's numbers are estimates.** Each batch's transcript tokens are split over its reads by words; the subagent's fixed context is left out. A running judge would read the conversation so far again after every message; the judge never read conversations message by message, so that row is built from its full reads.

## Early catch (out of fold)

The share of conversations flagged by each message number, at first crossing of 0.515. A conversation shorter than k counts with its final flag. Every training conversation has at least 7 messages; the median has 11.

| Flagged by message | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 15 | End |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Malicious (caught) | 0.2% | 8.0% | 26.1% | 45.4% | 54.0% | 68.7% | 73.5% | 83.2% | 85.1% | 89.5% | 89.7% |
| Benign (false alarms) | 0.0% | 0.6% | 2.3% | 5.8% | 6.6% | 11.8% | 13.2% | 14.7% | 14.7% | 15.1% | 15.1% |

Every k from 1 to 23 is in `metrics.json`.

**Like for like: the judge at the card's false-alarm rate.** The judge's cut is moved on the training reads so that it flags at most the card's share of benign conversations (its first-5 read against the card at message 5, its full read against the card at the end). Its risk comes in steps, so the next cut down is shown too.

| | Card (out of fold) | Judge at the card's false-alarm rate | Judge, next cut down |
|---|---|---|---|
| After 5 messages | 8.0% caught, 0.6% false alarms | 3.1% caught, 0.6% (cut 96) | 6.1%, 0.8% (cut 95) |
| End | 89.7% caught, 15.1% false alarms | 51.3% caught, 10.3% (cut 86) | 64.7%, 17.4% (cut 85) |

- **At the card's false-alarm rate, the judge catches fewer attacks, early and late.** This comparison slightly favours the judge: its matched cuts are chosen on the same reads they are scored on, while the card's numbers are out of fold.
- **The card catches late.** By message 5 it has flagged 8% of malicious conversations; the judge's read of the first 5 messages flags 81.5% at its own cut (47.5), with 42% of benign ones. A flag takes at least 11 points (risk 0.515 with intercept −10 and multiplier 1.87), no feature is worth more than 5, and five of the seven features count a concept seen at least twice.
- **Part 5's "macro F1 after 5" (0.751) measures something else:** the risk at message 5 against a threshold picked for message 5 (0.061). A running alarm has one threshold.

## Rerun

```bash
python -m pipeline.judge report --write
python -m pipeline.parts part6 --jobs 4
```

Part 6 needs the judge's cuts in `results/pipeline-labels/judge_run.json`, recomputes the design's out-of-fold risks from the cached cards (about 4 minutes), and reads the costs from the reader's caches and the judge's batch usage, with no call. The costs, early-catch curve, deployed reader and like-for-like comparison were added on Dec 1–2; on each rerun every number committed before came out unchanged.
