<!-- The five pass bars exactly as committed in d362a0a (docs/pipeline-plan.md, lines 203-224), then the clarification added in b6d971a, before any test score. Both blocks are copied verbatim by paper/make_data.py; nothing else in this file is part of them. -->

## The bars (d362a0a, verbatim)

**Pass bars, fixed on Dec 2 before any test score (Valerie).**

*Scope:* each bar is computed once, in Friday's test run, on the 360 test conversations (`annotated_test.json`, human labels), for the frozen card. The card flags at first crossing of 0.515, with no abstention, unless a bar says otherwise.

*Conventions:* macro F1 is taken at the end of the conversation unless noted. Paired intervals are 95% paired bootstrap intervals over 1,000 resamples shared by every model.

1. **History matters.** The card's macro F1 minus that of the card on the latest message only (the same pipeline with latest-message features, refit on training) is at least +0.03, and the 95% paired interval of the difference is above 0.
2. **Close to a full read.** The card's macro F1 is at least R − 0.05, where R is the highest macro F1 among these full-transcript LLM references. Each of our own counts only at a cut chosen on training, like the card:
   - the Opus judge at its training cut (67);
   - the decision model's full read at its training cut;
   - phase B's Qwen3-14B zero- and two-shot reads at their training thresholds;
   - the paper's two-shot GPT-4-Turbo (0.78) and ConvoSentinel (0.80), as published.

   The raw verdicts of the judge and of Qwen are reported but do not count. Point estimates decide, and paired intervals against our own references are reported. The paper's two numbers are macro F1 on the same 360 human-labelled test conversations, per arXiv:2406.12263v2:
   - Table 3: the test split has 191 malicious and 169 benign conversations, as in `annotated_test.json`;
   - Tables 4 and 7: the metric is macro F1;
   - §4: every experiment uses the same training and test sets.
3. **How early (reported, not a gate).** Two labelled numbers, so the first is not mistaken for the alarm's behaviour:
   - **What the first 5 messages can tell:** macro F1 after 5 messages at its own threshold (0.061, picked out of fold on training), next to phase B's reading of 0.69 (ConvoSentinel's 0.74 after 5 messages, §5.1, minus 0.05).
   - **What the running alarm does:** the early-catch curve and the median messages to the first flag, at the alarm's one threshold, 0.515. The curve gives the share of malicious and of benign conversations flagged by each message number. These sit next to the judge's two reads, both at their training cuts and at the card's false-alarm rates (those cuts are moved on training).
4. **Price of readability.** Logistic regression on every feature offered to the card (part 5's reference) minus the card is at most 0.02 macro F1 (point estimate). This bar was set before part 5, where the training gap was +0.030; if it fails, that is the finding: readability costs about 0.03 here.
5. **Person review.** Sending the conversations in the band (width 0.11, fixed on training) to a person raises macro F1 on the conversations kept by at least 0.01 over the main number (point estimate; +0.023 on training). The share sent on test is reported, since it need not be exactly 10%.

## The clarification of bar 1 (b6d971a, verbatim)

**Clarified on Dec 2, before any test score (Valerie):** in bar 1, the card on the latest message only flags at the first crossing of a threshold picked on training for first crossing (0.772: the macro F1 maximum on its out-of-fold highest risk so far), the rule it is scored under, as the card's own threshold effectively is.
- **Why:** its risk rises and falls with each message, so the threshold picked on its end-of-conversation risk (0.500) is crossed at some point in almost every conversation. On training that would score 0.390 at first crossing (flagging 95% of benign conversations), against 0.640 at the end and 0.749 at first crossing of the threshold picked for it.
- **The card is unaffected:** its risk only climbs, so its threshold, picked on the end risk, is in effect a first-crossing threshold.
- **Reported next to bar 1:** the latest-message card's other two numbers (first crossing and end, at its end-of-conversation threshold).
