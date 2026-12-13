# Readable running risk scores

Code and results for the course paper *Readable running risk scores* (Valerie J. Sun, DSC 291, UC San Diego, 2026).

**The method.** The task is detection: is a multi-turn pattern, here chat-based social engineering, present in the conversation so far? A language-model reader reads each message once and answers a few yes/no questions about concepts that can be checked in that message alone (does it ask for identity details, push for speed, try to move the conversation somewhere private, …). Memory features summarize how those answers accumulate over the conversation (seen so far, seen at least twice, how many kinds of information were requested). A sparse integer points card, a FasterRisk shortlist refined by RiskSLIM under sign limits, turns them into a calibrated risk, and the reader's probabilities are carried into the risk by Monte Carlo draws. The alarm is the running risk's first crossing of a threshold chosen on training data (with the final card's positive points, the risk only climbs). The testbed is SEConvo; the final card has seven lines and is compared once, on the 360 test conversations, with full-transcript LLM reads and unreadable baselines, under pass bars fixed before any test score.

## What is here

| Path | What it holds |
|---|---|
| `pipeline/` | The pipeline, the baselines, the references and the exploratory checks; each module's docstring says what it does |
| `pipeline/seconvo/` | SEConvo download, parsing, train/test split, keyword flags and human annotations |
| `paper/` | `make_data.py` (the paper's tables and numbers, from the committed results), `cusum_explore.py` (the CUSUM-style check) and `data/` (the numbers, with their provenance) |
| `results/` | One folder per pipeline step: aggregate `metrics.json`, points tables and a short README |
| `docs/preregistration.md` | A frozen copy of the test procedure and the five pass bars, as committed before any test score |
| `tests/` | Unit tests on hand-made toy conversations; tests that need data or RiskSLIM skip without them |

Pipeline steps and their results folders: concept labels and judge reads (`results/pipeline-labels/`), concept sets (`pipeline-concepts/`, part 1), uncertainty (`pipeline-uncertainty/`, part 3), memory (`pipeline-memory/`, part 4), the card (`pipeline-card/`, part 5), the decision (`pipeline-decision/`, part 6), the final test (`pipeline-final/`, part 7) and the unseen-scenario check (`scenario-check/`).

## Setup

**Pipeline environment** (Python 3.13; the results were made with 3.13.18, CPU only):

```bash
uv venv .venv --python 3.13
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python --no-deps fasterrisk==0.1.10
source .venv/bin/activate
```

FasterRisk 0.1.10 is installed without its own pins, which have no Python 3.13 wheels. `pipeline/scorecard.py` patches a bug in its line search (the bounds were read by position in the support instead of by feature index), with a regression test in `tests/test_fasterrisk_fix.py`.

**RiskSLIM environment** (only to fit cards). RiskSLIM needs NumPy 1.x, so it runs in its own Python 3.12 environment, called by `pipeline/card.py` through `pipeline/riskslim_worker.py`. CPLEX comes from PyPI: the free Community Edition, which limits problem size; every card here fits within it. RiskSLIM itself is a source checkout at commit b767a5e:

```bash
git clone https://github.com/ustunb/risk-slim data/riskslim/risk-slim
git -C data/riskslim/risk-slim checkout b767a5e
uv venv data/riskslim/venv --python 3.12
uv pip install --python data/riskslim/venv/bin/python -r requirements-riskslim.txt
(cd data/riskslim/risk-slim/riskslim/loss_functions && ../../../venv/bin/python -c "from setuptools import setup, Extension; from Cython.Build import cythonize; import numpy; setup(name='riskslim_loss_functions', ext_modules=cythonize([Extension(n, [n + '.pyx'], include_dirs=[numpy.get_include()]) for n in ('fast_log_loss', 'lookup_log_loss')], language_level=3), script_args=['build_ext', '--inplace'])")
git -C data/riskslim/risk-slim checkout -- riskslim/loss_functions/fast_log_loss.c riskslim/loss_functions/lookup_log_loss.c
```

The two Cython loss modules are compiled in place against NumPy's headers (RiskSLIM's own build script needs `distutils`, which Python 3.12 removed), and the two regenerated `.c` files are restored. Other locations can be given with `RISKSLIM_PYTHON` and `RISKSLIM_SRC`.

**Keys.** `.env.example` lists the environment variables the code reads (`OPENAI_API_KEY`, `RUNPOD_API_KEY`, and optional overrides). No key is needed to rebuild the paper numbers or to run the tests.

## Data

SEConvo (Zenodo record 12170260, CC-BY-4.0) is downloaded at run time into the git-ignored `data/` and is not redistributed here:

```bash
python -m pipeline.seconvo.download   # data/seconvo/raw/, md5-checked
python -m pipeline.seconvo.load       # parquet tables and the train/test split (360 test conversations)
python -m pipeline.seconvo.flags      # keyword flags for concepts 1-15
python -m pipeline.prepare            # folds, keyword and human-annotation label tables
```

The test set is `annotated_test.json` (191 malicious, 169 benign). The training set is every other file minus near-duplicates of test conversations: 1,040 conversations. Only `pipeline/final_test.py` may load the test labels.

## Reproducing the paper

### 1. Rebuild the paper's numbers from the committed results (no data, no API calls, no GPU)

```bash
python paper/make_data.py --check
```

This reads the committed `results/` and `paper/data/*.json`, rebuilds every CSV in `paper/data/` with the source file, commit and key of every number (`paper/data/numbers.csv`), and fails if any file would change. Without `--check` it rewrites the folder. See `paper/data/README.md`. Run it in a full clone (`git clone` without `--depth`), since each number cites the commit of its source file. A few numbers are read straight from committed results files instead: Appendix B's agreement figures (`results/pipeline-labels/`), Table 4 (`results/pipeline-memory/metrics.json`), Appendix F (`results/scenario-check/metrics.json`) and the review-band counts in Section 5.2 (`card/review_curve` in `results/pipeline-final/metrics.json`).

| Paper | Command | Output |
|---|---|---|
| Table 1: test results, every model on the 360 test conversations with paired intervals | `python paper/make_data.py` | `paper/data/table1.csv` (from `results/pipeline-final/metrics.json` and `paper/data/paired_rates.json`) |
| Table 2: the card (lines, points, settings, risk at each total) | `python paper/make_data.py` | `paper/data/final_card.csv`, `final_card_settings.csv`, `final_card_risk_table.csv` |
| Appendix D: the pre-registered criteria and their results | `python paper/make_data.py` | `paper/data/bars_d362a0a.md` (cut from `docs/preregistration.md`), `bars_results.csv` |
| Table 3 (appendix): the 25 runs, on training and test | `python paper/make_data.py` | `paper/data/ablations.csv` |
| Table 4 (appendix): the harmless-message test | read from the committed results | `results/pipeline-memory/metrics.json`, `runs/*/dilution` (the share of attacks still flagged with 0 to 5 harmless messages inserted after each flagged one; the table's last column is the mean over 1 to 5) |
| Text: early catch by message number | `python paper/make_data.py` | `paper/data/early_catch.csv` |
| Text: costs per conversation | `python paper/make_data.py` | `paper/data/costs.csv` |
| Text: numbers added after the test (malicious-class F1, Brier) | `python paper/make_data.py` | `paper/data/added_after_test.csv` |
| Text: post hoc looks after the test (ambiguity levels, human vs intended labels, missed clear attacks) | `python paper/make_data.py` | `paper/data/exploratory_ambiguity.csv`, `exploratory_training_labels.csv`, `exploratory_missed.csv` |
| Text: the CUSUM-style score (exploratory, training only) | `python paper/make_data.py` | `paper/data/exploratory_cusum.csv`, `exploratory_cusum_by_k.csv`, `exploratory_cusum_curve.csv` |
| Text: the scenario left out of training (exploratory, training only) | read from the committed results | `results/scenario-check/metrics.json` (rerunning it needs the step 2 caches; see its README) |
| Concepts and question wordings; seeds, settings, commits, package versions | `python paper/make_data.py` | `paper/data/concepts.csv`, `reproducibility.csv` |

Figure 1 illustrates the monitor on a conversation invented for the paper; the script that drew it is not part of this release.

### 2. Rerun end to end

Each step caches to the git-ignored `data/` and resumes after a stop; nothing is asked or solved twice. Every API step that costs money is a dry run that prints its plan and cost estimate unless given `--send`, and checks a budget cap before each call. The GPU steps have no such gate: `python -m pipeline.qwen_pod create` starts a paid RunPod pod at once and `qwen_reference run` starts sending right away, so only the watchdog (`qwen_pod watchdog`) stops the pod. The costs below are what the original runs spent (`results/pipeline-labels/README.md`, `paper/data/costs.csv`).

| Step | Commands | Needs | Cost in the original run |
|---|---|---|---|
| Data | the four commands above | internet | free |
| Concept labels from the reader, GPT-6 Luna through the OpenAI Decisions API | `python -m pipeline.label_runs dev20 --wording v3 --send`, `full --send`, `borderline --send`, then `decision-labels` | `OPENAI_API_KEY` | $3.58 for the training messages (about $0.0033 per conversation) |
| Opus training labels and Opus judge reads | `python -m pipeline.opus_labels plan / ingest / final`; `python -m pipeline.judge plan / ingest` | a person running Claude Opus subagents (below) | 6.56M subagent tokens for the main labelling run (plus 2.46M for the pilots and setup tests), 4.96M for the 2,800 judge reads; run under a subscription, so no per-token bill (list-price estimates in `costs.csv`) |
| GPT-6.2 sample (agreement and the concrete/vague split) | `python -m pipeline.label_runs sample`; `... sol --send` | `OPENAI_API_KEY`; the Qwen per-message labels to redraw the same sample (see below) | $2.30 |
| Qwen3-14B full-transcript references | `python -m pipeline.qwen_pod create / wait / watchdog`; `python -m pipeline.qwen_reference run`, then `table` | a GPU server (`RUNPOD_API_KEY` for a RunPod pod, or `QWEN_BASE_URL`) | GPU time: the original Qwen work ran on one L40S at $1.09 per hour, $1.65 in all (it also covered the per-message labels) |
| Cards: parts 1 and 3–6 | `python -m pipeline.part1 time / run --jobs 4`; `python -m pipeline.parts part3 … part6 --jobs 4` | the RiskSLIM environment; CPU | free; about 4.5 hours of run time in all, four solves at a time (part 5 includes one 1-hour solve) |
| Freeze and training checks | `python -m pipeline.freeze settings / check / inputs / bar1 / check-inputs --write` | the caches above | free; about 45 minutes |
| Test labels and full reads (test messages only, no metric) | `python -m pipeline.final_test test-labels --test-labels-approved --send`; `... full-read-test --full-read-approved --send`; `python -m pipeline.full_read train --send` | `OPENAI_API_KEY` | $1.16 test labels; $0.21 full reads (training and test) |
| The final test, once | `python -m pipeline.final_test score --frozen results/pipeline-final/frozen.json --i-have-approval` | everything above; a clean git tree | free |
| Post hoc and paper data | `python -m pipeline.final_test explore / explore-missed / added-after-test / paired-rates --post-hoc`; `python paper/cusum_explore.py`; `python paper/make_data.py` | the saved test inputs | free |
| Unseen-scenario check | `python -m pipeline.scenario_check check bow`; `... check card --jobs 3`; `... report --write` | the RiskSLIM environment | free; the card's 14 fits take 8–21 minutes each (3.7 hours in all), three at a time |

The full sequence of commands for the labels is in `results/pipeline-labels/README.md`, and each results README ends with its own rerun commands. The `--*-approved` and `--i-have-approval` flags are deliberate confirmations for steps that touch the test set or cost money.

**The Opus labels and judge reads were made by Claude Opus subagents, not by an API client in this code.** A person launched fresh-context subagents (the general-purpose subagent with model "opus") from a Claude Code session, one batch file per subagent, each writing one answer file. `pipeline/opus_labels.py` and `pipeline/judge.py` prepare those batch files under `data/pipeline/opus/` and `data/pipeline/judge/` and check and ingest the answers; they call no model. The test batches go through `pipeline/final_test.py` (`judge-inputs`, `judge-check`).

**The Qwen3-14B references need a GPU server.** `pipeline/qwen_pod.py` starts one RunPod pod serving `Qwen/Qwen3-14B` at a pinned revision with vLLM, with a watchdog that stops it after a time cap or when idle; any OpenAI-compatible server with the same model and revision works through `QWEN_BASE_URL`. The two-shot examples are drawn by conversation id from the downloaded data at run time; no conversation text is stored in the code.

**One input is not reproducible from this repository alone:** the Qwen3-14B per-message labels made in the earlier pilots. No paper number is computed from them, but they stratified the GPT-6.2 sample, whose labels set the concrete/vague split used by part 3's run 3 (one ablation row). `pipeline.prepare` builds their table only if those caches are present. The earlier labels are in the development repository, available on request.

## Seeds and versions

- **Seeds:** 0 everywhere: the 5 training folds (fingerprint `b38e3caf581ce051`, pinned in `tests/test_data_labels.py`), the paired bootstrap (1,000 resamples, `default_rng(0)`, shared by every model), the Monte Carlo propagation (1,000 draws per conversation, `default_rng([0, conversation id])`), batch plans and samples. Constants are in `pipeline/config.py`.
- **RiskSLIM** stops at a 5-minute wall-clock limit per solve (one CPLEX core), so a solve on a slower or busier machine could end at a different card, and the numbers that follow from it would differ. The fit cache is data and is not distributed; the final card is recorded in `results/pipeline-card/points_design_5min.csv` and `results/pipeline-final/frozen.json`. The final test loaded every card from the fit cache made on training and solved nothing.
- **Versions:** `requirements.txt` and `requirements-riskslim.txt` pin every package; `paper/data/environment_pipeline.txt` and `environment_riskslim.txt` record the environments the results were made in. Readers: `gpt-6-luna` (frozen wording `d1v3-d4dc8370dc2b`), `gpt-6.2-sol`, Claude Opus subagents (exact identifier recorded in the git-ignored `data/pipeline/opus/*/model.json`), and `Qwen/Qwen3-14B` at revision `40c069824f4251a91eefaf281ebe4c544efd3e18`.

## Tests

```bash
python -m pytest -q
```

The tests use hand-made toy conversations and touch no network: the API clients are tested against a local fake server. Tests that need the downloaded data, the label caches or the RiskSLIM environment skip without them.

## License and data

The code is released under the MIT License (`LICENSE`). SEConvo is CC-BY-4.0 and belongs to its authors (arXiv:2406.12263); it is downloaded at run time and not redistributed. No dataset text appears in this repository. RiskSLIM is used as published. FasterRisk is used with the one patch described under Setup, and its BSD-3-Clause notice is in `THIRD_PARTY_NOTICES.md`.

The full development repository, with the pilots and the complete commit history, is available on request.
