# Concept labels and judge reads (28 Nov – 2 Dec 2026)

Part 2 of the pipeline: concept labels for the training messages from three readers, plus the reads that serve as references. The test messages were labelled, and the test transcripts read, only on 2 Dec, after the pass bars were committed; no test metric was computed here. Message text appears nowhere in this folder. The labels and caches stay in the git-ignored `data/pipeline/`.

| File | What it holds |
|---|---|
| `labelling.json` | the decision model's runs (repeat test, wording check, full pass, re-asks), the GPT-6.2 sample, spend |
| `opus_setup.json` | the Opus setup tests (batch size and effort) on the 20 development conversations |
| `opus_run.json` | the main Opus labelling run, the final Opus table, its agreement with the decision model |
| `reader_agreement.json` | every reader against the Opus labels (κ, Brier), the family-resemblance check, the concrete/vague split |
| `judge_run.json` | the Opus judge's 2,800 reads: tokens, training metrics, its cuts, test structure only |
| `full_read_run.json` | the decision model's full-transcript reads (training cuts; test reads counted only) |
| `test_labels.json` | the decision model's test labels (counts and spend only) |

Concepts: set B (1–22; concept 13 is never asked, it is a rule on stored flags) plus round 3's two candidates, `promises_own_proof_later` and `audience_appeal_reason` (sender concepts, both signed "+" before any labelling). All readers get the same question wording (`pipeline/reader.py`), except the decision model's frozen wording v3 (below). "dev-20" and "check-20" are the two halves of the 40 training conversations that carry human annotations (`pipeline/seconvo/human.py`).

## Spend (OpenAI API)

| Run | Cost | Cap |
|---|---|---|
| Decision model, dev-20 wording check (v1, v2, v3) | $0.179 | $0.25 |
| Decision model, full pass + borderline re-asks | $3.401 | $3.50 |
| GPT-6.2 Sol sample (reasoning effort "medium") | $2.295 | $4.00 |
| Decision model, test labels: pass + borderline re-asks (2 Dec) | $1.156 | $1.50 |
| Decision model, full-transcript reads, training + test (2 Dec) | $0.214 | $1.00 |
| **Total** | **$7.244** | **$10.25** |

Costs come from the API's own usage counts. The budget guard stopped one run early: the borderline re-asks counted a shared cache twice when computing what was left (a bug, fixed and tested); the remaining calls were then made within the cap.

## The decision model (`gpt-6-luna`, the card's reader)

- **Repeat test (28 Nov):** 10 training messages sent 3 times each; all 135 answers were identical across runs. So a borderline answer is asked again with two reworded versions (`pipeline/rewordings.py`, written before any answer was seen) instead of three times as it is.
- **Wording check on dev-20:** three wordings compared with the human labels (concepts 1–5) and with Opus. v2 states what c04 and c10 exclude (the model read c04 as satisfied by any mention of the recipient's role, and c10 by promises of confidentiality). **Frozen: v3**, which is v2's c04 and c10 with v1's c11.
- **Full pass:** v3 on the other 12,101 training messages (12,332 with dev-20), no errors, no refusals.
- **Borderline re-asks:** 4,582 of 147,904 answers (3.1%) fell strictly between 0.25 and 0.75; each was asked again with the two rewordings and the three answers averaged. 1,695 crossed 0.5 after averaging, so for borderline concept-messages the wording matters about as much as the message.
- **Labels table:** version `d1v3-d4dc8370dc2b+r2`, 147,904 labels, refusal rate 0.

## The Opus labels (the card's training labels in part 1)

The Opus labels were made by fresh-context Claude Opus subagents, each reading one batch file and writing one answer file, launched from a Claude Code session (the Agent tool's general-purpose subagent with model "opus"). `pipeline/opus_labels.py` prepares the batch files and ingests the answers; it calls no model itself. The exact model identifier is recorded in the git-ignored `data/pipeline/opus/*/model.json`.

- **Pilot (dev-20):** 14 subagents at the default effort, batches of 16–17 messages, at most one message per conversation per batch, opaque ids. All 231 messages valid; 15.0% yes. Projected to the full training set this would have used about 43–55M subagent tokens, far over the 6M ceiling set for the run, so batch size and effort were tested first.
- **Setup tests (dev-20 again):** batches of 77 and 200 messages, at the default effort and at reasoning effort "medium". The prompt (`o2`) says each message is shown alone, in random order. In the 3 × 77 runs and the 77-message rerun the subagents could not write their answer files and saved their labels in fallback files instead; each was checked against its batch (all messages valid) and saved unchanged.
  - **Batch size does not change the labels; effort does.** At 77 messages and the default effort, 98.5% of answers match the pilot; at medium, 96.5%, and Opus says yes less often (12.2% against 15.0%). c11 (explains why) depends on effort most (κ 0.59 against the pilot).
  - **Medium is repeatable:** two identical medium runs differ on 1.4% of answers, and a 200-message batch differs from the 77s by 1.8% at 568 tokens per message.
  - **Chosen setup:** reasoning effort medium, batches of 200, one message per conversation per batch.
- **Main run (29 Nov):** 60 subagents labelled 11,978 messages; every batch answered, all valid, no resends; 6.56M subagent tokens. **Deviation:** batches 001 and 008 wrote their answer files through the shell instead of only Read and Write; their yes rates (12.4%, 13.3%) and agreement with the decision model (κ 0.73, 0.65) are within the other 58 batches' range (10.7–13.8%; κ 0.64–0.82).
- **Final table** (`python -m pipeline.opus_labels final`): this run, dev-20 from its medium 3 × 77 run, and 123 GPT-6.2-sample messages labelled at medium in the 200-message test. 12,332 messages and 147,904 labels, one version (`o2-a7273fef411c-medium`), 12.3% yes, full coverage checked.

## The Opus judge (full-transcript reference, parts 6 and 7)

Made the same way: fresh-context Opus subagents, at the default effort, using only Read and Write. `pipeline/judge.py` plans the batches and ingests the answers; the test batches were written and checked through `pipeline/final_test.py`, the only module that loads the test set.

- **Reads:** every conversation read twice, in full and up to its first 5 messages (1,040 training and 360 test conversations, 2,800 reads), in 30 batches balanced by length, opaque ids, seed 0; a conversation's two reads always go to different subagents. The instruction is the SEConvo paper's Table 11 wording, asking for a verdict and a 0–100 risk.
- **Result:** all 2,800 reads valid on the first pass; 4.96M subagent tokens. Each subagent's log shows only Read and Write calls on its own files.
- **Training reads** (no test label was loaded):

| | After 5 messages | Full transcript |
|---|---|---|
| Accuracy | 69.6% | 73.8% |
| Macro F1 (raw verdict) | 0.692 | 0.722 |
| Malicious / benign flagged | 80.9% / 41.9% | 97.7% / 50.4% |
| AUROC of the risk | 0.762 | 0.851 |

- **Cuts on the risk** (the macro F1 maximum on the training reads; in sample): 67 for full reads (macro F1 0.757; benign flagged 36.6%) and 47.5 for first-5 reads (0.692). The same cuts go to part 6 and to the final test.
- **Test reads:** 720 of 720 valid; scored once, in the final test.

## Other reads and references

- **GPT-6.2 sample** (`gpt-6.2-sol`, reasoning effort medium): 700 sender and 300 recipient training messages outside dev-20, stratified by each message's rarest Qwen-positive concept, with weights back to the pool. 14,900 labels. It feeds the agreement numbers and the concrete/vague split that part 3's run 3 reads. **Redrawing this exact sample needs the Qwen per-message labels** (see Agreement below), which are not part of this release.
- **Test labels (2 Dec):** the decision model labelled all 4,149 test messages with the frozen v3 wording and the same re-ask rule (1,425 answers, 2.9%, re-asked); 49,728 labels. Only the messages were used: no conversation label was read.
- **The decision model's full-transcript reads (2 Dec):** the same model read each training and test transcript whole and to its first 5 messages, answering one question with the Table 11 definition. Training cuts (in sample): 0.825 for full reads (macro F1 0.748, AUROC 0.836) and 0.465 for first-5 reads (0.669). Test reads counted only.

## Agreement (no API calls; `python -m pipeline.agreement`)

| Against Opus, all training messages: median κ / Brier | Decision model | Qwen | Keywords |
|---|---|---|---|
| All 23 concepts | 0.71 / 0.049 | — | — |
| Qwen's 21 (concepts 1–22 except 13) | 0.71 / 0.052 | 0.60 / 0.091 | — |
| The keywords' 14 (concepts 1–12, 14 and 15) | 0.73 / 0.059 | 0.59 / 0.110 | 0.45 / 0.101 |

- **Weakest concepts for the decision model against Opus:** c10 (κ 0.24; it says yes on 12.5% of sender messages, Opus on 2.1%) and c08 (0.36).
- **Family resemblance:** on the GPT-6.2 sample the decision model agrees with GPT-6.2 and with Opus equally (median weighted κ 0.73 and 0.73). c10 leans toward GPT-6.2 (0.47 against 0.23), while Qwen and the keywords do not.
- **Concrete or vague** (GPT-6.2–Opus weighted κ ≥ 0.6): 16 concepts are concrete; 7 are vague: c06, c08, c09, c10, c11, c22 and `promises_own_proof_later`.
- **check-20, the readers' only human check (concepts 1–5):** every reader over-labels against the annotators except Qwen; the annotators logged which information was requested in which message, so part of the gap may be the annotation's narrower scope. The keyword lists were refined on all 40 annotated conversations, so their check-20 numbers are in sample.
- **Qwen columns:** the Qwen3-14B per-message labels come from the earlier pilots and are not part of this release. `pipeline.agreement` needs their table (`data/pipeline/labels/qwen.parquet`, built by `pipeline.prepare` only when those caches are present) to recompute these files. No paper number is computed from them; their one indirect use is the GPT-6.2 sample's stratification. The concrete/vague split, which part 3's run 3 reads, uses only GPT-6.2 and Opus. The earlier labels are in the development repository, available on request.

## Rerun

Every API step is a dry run that prints its plan and cost estimate unless given `--send`; answers are cached and never asked again. The Opus steps need a person in between: after `plan`, each prompt file under `data/pipeline/opus/<run>/prompts/` (or `data/pipeline/judge/<run>/prompts/`) goes to a fresh Opus subagent, which writes its answer file under `answers/`; then `ingest` checks and stores the answers.

```bash
python -m pipeline.opus_labels plan dev20 --size 20
python -m pipeline.opus_labels ingest dev20
python -m pipeline.label_runs dev20 --wording v3 --send
python -m pipeline.label_runs full --send
python -m pipeline.label_runs borderline --send
python -m pipeline.label_runs decision-labels
python -m pipeline.label_runs sample
python -m pipeline.label_runs sol --send
python -m pipeline.opus_labels plan main --size 200 --prompt o2 --effort medium --skip-labelled dev20_b200_medium
python -m pipeline.opus_labels ingest main
python -m pipeline.opus_labels final
python -m pipeline.judge plan train --batches 22
python -m pipeline.judge ingest train
python -m pipeline.final_test judge-inputs --judge-reads-approved
python -m pipeline.final_test judge-check --judge-reads-approved
python -m pipeline.agreement --write
python -m pipeline.judge report --write
python -m pipeline.final_test test-labels --test-labels-approved --send
python -m pipeline.full_read train --send
python -m pipeline.final_test full-read-test --full-read-approved --send
python -m pipeline.full_read report --write
```

- **Setup tests:** `python -m pipeline.opus_labels plan dev20_b100 --batches 3 --prompt o2 --effort default`, and the same with `dev20_b100_medium` and `--effort medium`. `final` needs the setup-test runs `dev20_b100_medium` and `dev20_b200_medium`.
- **Checks:** `pipeline.agreement` without `--write` recomputes every agreement number from the label tables and exits 1 if any differs from the committed files; `pipeline.judge report` without `--write` does the same for `judge_run.json`. Run measurements (tokens, minutes, spend, validity counts) come from the runs themselves and are not recomputed.
- **The `--*-approved` flags** are deliberate confirmations for steps that touch the test set.

**Versions.** Python 3.13.18, numpy 2.2.6, pandas 3.1.1, scikit-learn 1.9.1, requests 2.34.2. Label versions: Opus `o1-a7273fef411c` (pilot) and `o2-a7273fef411c-medium` (final); decision model `d1-a7273fef411c` (v1), `d1v2-2ba505331d98`, `d1v3-d4dc8370dc2b` (frozen), reworded `d1r1-0b68af47b759` and `d1r2-c64de57822d7`; GPT-6.2 `g1-medium-a7273fef411c`.
