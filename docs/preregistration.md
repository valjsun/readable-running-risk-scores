# Pre-registration: the final test and the five pass bars

This is a frozen copy of the test procedure and the five pass bars, written before any test score. It is Part 7 of the
development repository's plan (`docs/pipeline-plan.md`), copied verbatim as it stood at commit `b6d971a`, with one
line left out where marked.

- **The five pass bars** were committed in `d362a0a` on 2 Dec 2026 at 02:25:48 UTC, before any test score.
- **The clarification of bar 1** (at the end) was committed in `b6d971a` on 2 Dec 2026 at 06:27:56 UTC, also before
  any test score. Nothing else in Part 7 changed between the two commits.
- **The final test** ran once, from code commit `b6d971a` (recorded in `results/pipeline-final/metrics.json`); its
  results were committed in `2a80ce4` on 2 Dec 2026 at 22:29:10 UTC.

The full commit history is in the development repository, available on request. `paper/data/bars_d362a0a.md` holds the
two blocks (the bars and the clarification) on their own; `paper/make_data.py` copies them from this file and checks
them against their recorded hashes. Two words below need a gloss. "Phase B" names an earlier pilot in the development repository, whose
Qwen3-14B full reads serve as references (here, `pipeline/qwen_reference.py`). "Friday" refers to the planned date of the
final test, Friday 4 Dec; the freeze finished early, and the test ran on Wednesday 2 Dec instead, with nothing else changed.

---

## Part 7: Final test and baselines

All choices are made on training data; the final pipeline is then scored once on SEConvo's official 360 test conversations (the paper's test set), planned for Fri Dec 4. The question is how close a readable, read-once pipeline gets to full reads, not whether it beats them.

| Baseline | What it reads | Readable? | What it shows |
| --- | --- | --- | --- |
| Opus LLM judge, full transcript (the paper's prompt wording; verdict plus 0-100 risk) | Everything | No | The ceiling: how close the pipeline gets to a powerful reader. Its reads also serve the part 6 cascade |
| Decision model, full transcript | Everything | No | Same model as our reader: what reading message by message into concepts costs or gains |
| Phase B's Qwen3-14B full reads (zero- and two-shot) | Everything | No | Existing pilot references; per-conversation predictions recovered (ref0, ref2), so differences get paired intervals; the two missing from ref2 are its two-shot training examples, so the test set is complete |
| The paper: two-shot GPT-4-Turbo (0.78), ConvoSentinel (0.80) | Everything | No | Comparison with the paper (reported numbers only) |
| Bag of words, full transcript | Everything | No | Cheap, strong, unreadable reference |
| Card on the latest message only | One message | Yes | Whether memory matters at all |
| Bag of words, last sender message | One message | Partly | The same question, without concepts |
| Length only | Message statistics | Yes | Whether a shortcut does the work |
| Keyword card (part 2's reader baseline) | Each message once | Yes | What the LLM reader adds over keywords |
| Short keyword rule | Each message once | Yes | The simplest floor: flag if any of 10 words appear, with the words picked from training data (strongest bag-of-words weights) |

**Metrics:** macro F1 at the end of the conversation (the main number, the paper's metric); malicious F1, AUROC and calibration; the same after 5 messages; messages until the first flag; tokens read per conversation; the part 6 curves. Differences come with 95% paired bootstrap intervals (1,000 resamples).

**Costs (asked first):** the decision-model full read, under $1 for training and test; the Opus judge through fresh subagents in batches, at the end and after 5 messages, on training and test conversations.

[One line on optional extra testbeds, outside the scope of this paper, is left out of this copy.]

**Decided on Dec 1 (Valerie):**
- The other runs (part 1's set A, parts 3-5's runs, part 6's alarm runs) are also scored on test for the ablation table. This is report-only, and nothing changes because of it.
- No Opus labels for the test messages, so the pretend expert stays a training finding (can cut 3 is cut).

**Approved on Dec 2 (Valerie):**
- **Test labels:** the decision model's labels for the 4,149 test messages, up to $1.50.
- **Full-transcript baseline:** the decision model's reads of the training and test transcripts, under $1 after a dry run, with its cut chosen on training like the judge's.
- **Timing:** both run only after the pass bars are committed, and nothing is scored on test before Friday's run.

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

**Clarified on Dec 2, before any test score (Valerie):** in bar 1, the card on the latest message only flags at the first crossing of a threshold picked on training for first crossing (0.772: the macro F1 maximum on its out-of-fold highest risk so far), the rule it is scored under, as the card's own threshold effectively is.
- **Why:** its risk rises and falls with each message, so the threshold picked on its end-of-conversation risk (0.500) is crossed at some point in almost every conversation. On training that would score 0.390 at first crossing (flagging 95% of benign conversations), against 0.640 at the end and 0.749 at first crossing of the threshold picked for it.
- **The card is unaffected:** its risk only climbs, so its threshold, picked on the end risk, is in effect a first-crossing threshold.
- **Reported next to bar 1:** the latest-message card's other two numbers (first crossing and end, at its end-of-conversation threshold).
