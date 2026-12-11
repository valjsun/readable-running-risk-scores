"""The final test: the frozen pipeline, scored once on SEConvo's 360 test conversations.

This is the only module that loads the test set (pipeline.data.load_test with allow=FINAL_TEST).

    python -m pipeline.final_test score --frozen <frozen run config json> --i-have-approval
    python -m pipeline.final_test judge-inputs --judge-reads-approved
    python -m pipeline.final_test judge-check --judge-reads-approved
    python -m pipeline.final_test test-labels --test-labels-approved [--send]
    python -m pipeline.final_test full-read-test --full-read-approved [--send]
    python -m pipeline.final_test explore --post-hoc
    python -m pipeline.final_test explore-missed --post-hoc
    python -m pipeline.final_test added-after-test --post-hoc
    python -m pipeline.final_test paired-rates --post-hoc

The --*-approved and --i-have-approval flags are deliberate confirmations: each step either spends money or uses
the test set, and refuses to run without its flag.

- score: runs only once every part has been chosen on training data and the pass bars are written down
  (docs/preregistration.md). It applies results/pipeline-final/frozen.json: every card comes from the fit cache
  (never solved again), every setting from training. It runs only from a committed tree and records the commit, so
  every number traces back to the frozen code; aggregates only -> results/pipeline-final/metrics.json.
- judge-inputs / judge-check: on 29 Nov 2026, before any test read, the Opus judge was set to read all 2,800
  transcripts, the 720 test reads included, so the cross-validation and the final test use the same judge
  (pipeline/judge.py). judge-inputs writes the judge's batch files for the test reads; judge-check checks
  the answers' structure. Neither reads the test labels, and no test metric is computed here: the test
  verdicts are scored by `score`.
- test-labels: the decision model's concept labels for the 4,149 test messages (capped at $1.50): the frozen reader
  with the same questions as on training, then the borderline answers asked again with the two rewordings, combined
  into data/pipeline/labels/decision_test.parquet. Only the messages are used.
- full-read-test: the decision model's full-transcript reads of the test conversations (pipeline/full_read.py; under
  $1 with the training reads). Only the transcripts are used.
Both are dry runs without --send, read no test label, and compute no test metric: only `score` does.
- explore: exploratory, post hoc (Dec 2, after the final test; not part of the bars): the card and the Opus judge
  within each level of the annotators' ambiguity rating, and the card on the 40 human-labelled training
  conversations against the 1,000 with intended labels (pipeline/explore.py). It changes nothing in the pipeline.
- explore-missed: exploratory, post hoc (Dec 2): the clear attacks the card missed, against those it caught: how many
  never had a concept seen twice, and how far below the threshold they ended (counts and averages only).
- added-after-test: added after the test, report-only (Dec 6, for the paper), from saved test scores: the Opus
  judge's Brier score for both reads, its first-5 read's AUROC and macro F1 at its training cut, and the raw
  verdicts' F1 on the malicious class, caught and false alarms; no model or reader is run again.
- paired-rates: computed after the final run (Dec 6, for the paper), from its saved inputs and with the same
  resamples: the card minus every Table 1 row in macro F1, caught and false alarms, with 95% paired intervals. The run
  itself saved intervals only for macro F1 and AUROC. These are planned metrics, so they are not labelled "added after
  the test". The committed test numbers must come back first; no reader or model is called.
"""

import argparse
import json
import subprocess
from datetime import date
from pathlib import Path

from pipeline import judge as J
from pipeline.config import ROOT, RunConfig
from pipeline.data import FINAL_TEST, load_test

TEST_JUDGE_RUN = "test"
TEST_JUDGE_BATCHES = 8
TEST_LABELS_CAP = 1.50
TEST_CACHE, TEST_REWORDED_CACHE = "decision_test.jsonl", "decision_test_reworded.jsonl"


RESULTS_FINAL = ROOT / "results" / "pipeline-final"


def git_state(root: Path = ROOT, strict: bool = True) -> dict:
    """The commit a run starts from. The final test runs only from a committed tree (no tracked file changed, no
    untracked code in pipeline/), so every number traces back to the frozen code; strict=False (the post-hoc
    exploration) records the uncommitted paths instead, which then go into the same commit as its results."""
    def git(*a):
        return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True, check=True).stdout

    changed = [ln[3:] for ln in git("status", "--porcelain", "--untracked-files=no").splitlines()]
    untracked = [ln[3:] for ln in git("status", "--porcelain").splitlines()
                 if ln.startswith("?? ") and ln[3:].startswith("pipeline/")]
    if strict and (changed or untracked):
        raise SystemExit("the final test runs only from a committed tree; commit first: "
                         + ", ".join(changed + untracked)[:300])
    out = {"commit": git("rev-parse", "HEAD").strip(), "tree_clean": not (changed or untracked)}
    if not strict:
        out["uncommitted"] = sorted(changed + untracked)
    return out


def score(frozen_path: Path) -> dict:
    """The frozen pipeline and every baseline, scored once on the test conversations: the cards fitted on training
    (from the fit cache) predict the test messages' labels, the text baselines are fitted on training at their
    frozen settings, and the references' test reads are scored at their training cuts (pipeline.scoring)."""
    from pipeline.metrics import to_jsonable
    from pipeline.seconvo.flags import flag_messages
    from pipeline import final_inputs as FI
    from pipeline import labels as L
    from pipeline import scoring as S
    from pipeline.config import LABELS_DIR
    from pipeline.data import load_train
    from pipeline.run_cv import bundle_for

    state = git_state()
    frozen = json.loads(Path(frozen_path).read_text())
    conv, msgs = load_train()
    conv_t, msgs_t = load_test(allow=FINAL_TEST)
    ids_t = [int(c) for c in conv_t.conv_id]
    tables = {"decision": L.read(LABELS_DIR / "decision_test.parquet"), "keywords": L.keywords(flag_messages(msgs_t))}
    preds = {"ablation": {}}
    for name, (role, _, _, cfg) in FI.card_models(RunConfig(**frozen["design"])).items():
        model = FI.final_card(cfg, bundle_for(cfg, conv, msgs, FI.concepts_of(cfg)), frozen["models"][name]["size"])
        if name == "card":
            got = sorted((f, int(round(float(p)))) for f, p in zip(model["card"].features, model["card"].points) if p)
            if got != sorted((p["feature"], p["points"]) for p in frozen["final_card"]["points"]):
                raise SystemExit("the cached final card differs from the frozen one")
        test = bundle_for(cfg, conv_t, msgs_t, FI.concepts_of(cfg), tables={"reader": tables[cfg.reader]})
        (preds["ablation"] if role == "ablation" else preds)[name] = FI.running(test, cfg, model)
    preds["text"] = FI.text_scores(msgs, conv.conv_id.to_numpy(), conv.label.to_numpy(), msgs_t, ids_t, frozen["text"])
    preds["references"], preds["judge"] = FI.references("test", ids_t, frozen)
    rep = S.full_report(conv_t.label.to_numpy(), preds, frozen)
    out = {"date": date.today().isoformat(), "split": "test: the 360 conversations of annotated_test.json, human labels",
           **state, "frozen": str(Path(frozen_path)), **rep}
    RESULTS_FINAL.mkdir(parents=True, exist_ok=True)
    (RESULTS_FINAL / "metrics.json").write_text(json.dumps(to_jsonable(out), indent=1) + "\n")
    return out


def judge_inputs(n_batches: int = TEST_JUDGE_BATCHES) -> dict:
    """The judge's batch files for the test reads; the test labels are not read."""
    conv, msgs = load_test(allow=FINAL_TEST)
    J.write_plan(TEST_JUDGE_RUN, conv.conv_id, msgs[["conv_id", "idx", "name", "text"]], n_batches, prefix="t")
    return json.loads((J.run_dir(TEST_JUDGE_RUN) / "plan.json").read_text())


def judge_check() -> dict:
    """Structure only: how many test reads have a valid verdict and risk. No labels, no metrics."""
    out = J.ingest(TEST_JUDGE_RUN)
    out["reads"].to_parquet(J.run_dir(TEST_JUDGE_RUN) / "reads.parquet", index=False)
    return {"planned": out["planned"], "valid": len(out["reads"]), "missing": len(out["missing"]),
            "batches_with_invalid_reads": {k: v for k, v in out["per_batch"].items()
                                           if v.get("answered") and v["invalid"]}}


def explore_post_hoc(frozen_path: Path) -> dict:
    """Exploratory, post hoc: is the card's drop from training to test the change of labels or the card? (see
    pipeline/explore.py). The card's test predictions are made exactly as `score` made them, and must give its test
    numbers back; aggregates only -> results/pipeline-final/exploratory.json."""
    import pandas as pd

    from pipeline.metrics import to_jsonable
    from pipeline import explore as X
    from pipeline import final_inputs as FI
    from pipeline import freeze as FZ
    from pipeline import labels as L
    from pipeline import scoring as S
    from pipeline.config import LABELS_DIR
    from pipeline.data import load_train
    from pipeline.run_cv import bundle_for

    state = git_state(strict=False)
    frozen = json.loads(Path(frozen_path).read_text())
    conv, msgs = load_train()
    conv_t, msgs_t = load_test(allow=FINAL_TEST)
    ids_t = [int(c) for c in conv_t.conv_id]
    cfg = RunConfig(**frozen["design"])
    model = FI.final_card(cfg, bundle_for(cfg, conv, msgs, FI.concepts_of(cfg)), frozen["models"]["card"]["size"])
    test = bundle_for(cfg, conv_t, msgs_t, FI.concepts_of(cfg),
                      tables={"reader": L.read(LABELS_DIR / "decision_test.parquet")})
    card = S.alarm_arrays(FI.running(test, cfg, model), frozen["threshold_end"], cfg.alarm)
    reads = pd.read_parquet(J.run_dir("test") / "reads.parquet")
    judge = reads[reads.read == "full"].set_index("conv_id").risk.reindex(ids_t).to_numpy(float)
    y_t = conv_t.label.to_numpy()
    levels = conv_t.ambiguity.astype(int).to_numpy()
    by = X.by_level(y_t, levels, card["r_star"], card["flag_at"] >= 0, judge, frozen["judge"]["full"])
    committed = json.loads((RESULTS_FINAL / "metrics.json").read_text())
    same = {"card": round(by["all"]["card"]["macro_f1"], 5) == committed["card"]["main"]["macro_f1"],
            "judge": round(by["all"]["judge"]["macro_f1"], 5) == committed["references"]["opus_judge"]["macro_f1"]}
    if not all(same.values()):
        raise SystemExit(f"the test predictions do not give the committed test numbers back: {same}")
    y, preds = FZ.training_predictions(frozen)               # cached out-of-fold training predictions
    tr = S.alarm_arrays(preds["card"], frozen["threshold_end"], cfg.alarm)
    groups = X.two_groups(y, tr["flag_at"] >= 0, conv.human_labelled.to_numpy(bool))
    out = {"date": date.today().isoformat(), "label": "exploratory, post hoc: run after the final test, not part of the "
           "pass bars; nothing in the pipeline changes because of it", **state,
           "test_numbers_given_back": same,
           "by_ambiguity": {"what": "the card (first crossing at its frozen threshold) and the Opus judge (full read at its "
                                    "training cut) within each level of the annotators' ambiguity rating (1 clear ... 3 "
                                    "very ambiguous, the maximum over three annotators); paired bootstrap of card minus "
                                    "judge in macro F1, 1,000 resamples within each level",
                            "levels": by},
           "training_human_vs_intended": {"what": "the card's out-of-fold macro F1 (first crossing) on the 40 human-labelled "
                                                  "training conversations (a) against the 1,000 with the generator's "
                                                  "intended labels (b); a sanity check only, 40 conversations are very noisy",
                                          **groups}}
    RESULTS_FINAL.mkdir(parents=True, exist_ok=True)
    (RESULTS_FINAL / "exploratory.json").write_text(json.dumps(to_jsonable(out), indent=1) + "\n")
    return out


def explore_missed(frozen_path: Path) -> dict:
    """Exploratory, post hoc: does the card miss clear attacks because it waits for repeated evidence? The card's
    test predictions are made as `score` made them and must give its test number back; its features are then read
    on the reader's yes/no labels at the end of each conversation. Aggregates only ->
    results/pipeline-final/exploratory_missed.json."""
    import numpy as np
    import pandas as pd

    from pipeline.metrics import to_jsonable
    from pipeline import explore as X
    from pipeline import final_inputs as FI
    from pipeline import labels as L
    from pipeline import memory
    from pipeline import scoring as S
    from pipeline import uncertainty as U
    from pipeline.config import LABELS_DIR
    from pipeline.data import load_train
    from pipeline.run_cv import bundle_for

    state = git_state(strict=False)
    frozen = json.loads(Path(frozen_path).read_text())
    conv, msgs = load_train()
    conv_t, msgs_t = load_test(allow=FINAL_TEST)
    ids_t = [int(c) for c in conv_t.conv_id]
    cfg, t = RunConfig(**frozen["design"]), frozen["threshold_end"]
    model = FI.final_card(cfg, bundle_for(cfg, conv, msgs, FI.concepts_of(cfg)), frozen["models"]["card"]["size"])
    test = bundle_for(cfg, conv_t, msgs_t, FI.concepts_of(cfg),
                      tables={"reader": L.read(LABELS_DIR / "decision_test.parquet")})
    card = S.alarm_arrays(FI.running(test, cfg, model), t, cfg.alarm)
    y_t, caught = conv_t.label.to_numpy(), card["flag_at"] >= 0
    committed = json.loads((RESULTS_FINAL / "metrics.json").read_text())["card"]["main"]["macro_f1"]
    if round(X.rates(y_t, caught)["macro_f1"], 5) != committed:
        raise SystemExit("the card's test predictions do not give its committed test number back")
    names = [p["feature"] for p in frozen["final_card"]["points"]]
    fired, kinds = np.zeros((len(ids_t), len(names)), bool), None
    for i in range(len(ids_t)):
        F, info = memory.features(U.hard(test.P[i]), test.is_sender[i], test.concepts)
        pos = [[f.name for f in info].index(n) for n in names]
        fired[i] = F[0, -1, pos] > 0
        kinds = kinds or [info[j].kind for j in pos]
    reads = pd.read_parquet(J.run_dir("test") / "reads.parquet")
    judge = reads[reads.read == "full"].set_index("conv_id").risk.reindex(ids_t).to_numpy(float)
    card_f = frozen["final_card"]
    out = {"date": date.today().isoformat(), "label": "exploratory, post hoc: run after the final test, not part of the "
           "pass bars; nothing in the pipeline changes because of it", **state, "test_number_given_back": True,
           "what": "the clear attacks (ambiguity 1, malicious) the card missed, against those it caught: the card's "
                   "features on the reader's yes/no labels (p > 0.5) at the end of the conversation, its highest risk "
                   "so far against the threshold, and the judge's full read at its training cut",
           "threshold": t, "band_width": frozen["band_width"],
           "points_needed": X.points_needed(card_f["intercept"], card_f["multiplier"], t),
           "features": [{"feature": n, "kind": k, "points": p["points"]} for n, k, p in zip(names, kinds, card_f["points"])],
           **X.missed_clear_attacks(y_t, conv_t.ambiguity.astype(int).to_numpy(), caught, card["r_star"], card["end"], t,
                                    frozen["band_width"], fired, kinds, [p["points"] for p in card_f["points"]],
                                    judge >= frozen["judge"]["full"])}
    RESULTS_FINAL.mkdir(parents=True, exist_ok=True)
    (RESULTS_FINAL / "exploratory_missed.json").write_text(json.dumps(to_jsonable(out), indent=1) + "\n")
    return out


ADDED_AFTER_TEST = ROOT / "paper" / "data" / "added_after_test.json"
RAW_VERDICTS = ("opus_judge", "qwen_zero_shot", "qwen_two_shot")


def judge_scores(y, risk, cut: float) -> dict:
    """The judge's 0-100 risk read as a probability (risk / 100): Brier score and AUROC, with the macro F1 and the
    caught and false-alarm shares at a cut (flag when risk >= cut)."""
    import numpy as np

    from pipeline.evaluate import metrics

    y, risk = np.asarray(y), np.asarray(risk, float)
    m = metrics(y, risk / 100.0, cut / 100.0)
    flag = risk >= cut
    return {"cut": cut, "brier": m["brier"], "auroc": m["auroc"], "macro_f1": m["macro_f1"],
            "caught": float(flag[y == 1].mean()), "false_alarms": float(flag[y == 0].mean())}


def verdict_scores(y, verdict) -> dict:
    """A raw verdict (malicious or not): macro F1, F1 on the malicious class, accuracy, caught and false alarms."""
    import numpy as np

    from pipeline.metrics import macro_f1, malicious_f1

    y, v = np.asarray(y), np.asarray(verdict, bool)
    return {"macro_f1": float(macro_f1(y, v)), "malicious_f1": float(malicious_f1(y, v)),
            "accuracy": float((v == y).mean()), "caught": float(v[y == 1].mean()),
            "false_alarms": float(v[y == 0].mean())}


def added_after_test(frozen_path: Path, out_path: Path = ADDED_AFTER_TEST) -> dict:
    """Added after the test, report-only (Dec 6, for the paper), from saved test scores only (the
    references' saved test reads, as `score` loaded them, and the test labels); nothing is run again:
    - the Opus judge's Brier score for both reads (its 0-100 risk read as a probability) and its first-5 read's AUROC;
    - the F1 on the malicious class of the three raw verdicts (the judge's and Qwen's two), the rows whose malicious
      F1 the final test did not save.
    The committed test numbers must come back first. Aggregates only."""
    import numpy as np

    from pipeline.metrics import to_jsonable
    from pipeline import final_inputs as FI

    state = git_state(strict=False)
    frozen = json.loads(Path(frozen_path).read_text())
    conv_t, _ = load_test(allow=FINAL_TEST)
    ids_t = [int(c) for c in conv_t.conv_id]
    y_t = conv_t.label.to_numpy()
    refs, judge = FI.references("test", ids_t, frozen)
    if any(np.isnan(judge[read]).any() for read in judge):
        raise SystemExit("the judge's saved test reads do not cover every test conversation")
    reads = {read: judge_scores(y_t, judge[read], frozen["judge"][read]) for read in ("full", "first5")}
    raw = {name: verdict_scores(y_t, refs[name]["raw"]) for name in RAW_VERDICTS}
    committed = json.loads((RESULTS_FINAL / "metrics.json").read_text())
    ref, early = committed["references"], committed["judge_early"]
    same = {"judge full: macro F1": round(reads["full"]["macro_f1"], 5) == ref["opus_judge"]["macro_f1"],
            "judge full: AUROC": round(reads["full"]["auroc"], 5) == ref["opus_judge"]["auroc"]}
    for read in ("full", "first5"):
        for k in ("caught", "false_alarms"):
            same[f"judge {read}: {k}"] = round(reads[read][k], 5) == early[read]["training_cut"][k]
    for name in RAW_VERDICTS:
        for k in ("macro_f1", "accuracy"):
            same[f"{name} raw verdict: {k}"] = round(raw[name][k], 5) == ref[name]["raw_verdict"][k]
    if not all(same.values()):
        raise SystemExit(f"the saved test scores do not give the committed test numbers back: {same}")
    out = {"date": date.today().isoformat(),
           "label": "added after the test: computed on Dec 6 from saved test scores, for the paper; report-only, not "
                    "part of the pass bars, and nothing in the pipeline changes because of it",
           **state, "test_numbers_given_back": same,
           "judge_reads": {"what": "the Opus judge's 0-100 risk read as a probability (risk / 100): Brier score and "
                                   "AUROC on the 360 test conversations (human labels), for its full-transcript read "
                                   "and its read of the first 5 messages; the macro F1 and the caught and false-alarm "
                                   "shares are at its training cuts",
                           **reads},
           "raw_verdicts": {"what": "the raw verdicts (reported, not counted in bar 2): F1 on the malicious class, "
                                    "with the macro F1 and accuracy that the final test saved",
                            **raw}}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(to_jsonable(out), indent=1) + "\n")
    return out


PAIRED_RATES = ROOT / "paper" / "data" / "paired_rates.json"
TABLE1_CARDS = ("card", "latest", "keyword_card", "lr", "rounded_lr")
SHARES = ("macro_f1", "caught", "false_alarms")


def resamples(n: int, n_boot: int, seed: int):
    """The final test's resamples (pipeline.metrics.bootstrap_preds): one generator and one draw of n positions per
    resample, so every model gets the same resamples. One row per resample."""
    import numpy as np

    rng = np.random.default_rng(seed)
    return np.stack([rng.integers(0, n, n) for _ in range(n_boot)])


def shares(y, flags) -> dict:
    """Macro F1, the share of malicious conversations flagged (caught) and the share of benign ones flagged (false
    alarms)."""
    import numpy as np

    from pipeline.metrics import macro_f1

    y, f = np.asarray(y), np.asarray(flags, bool)
    return {"macro_f1": float(macro_f1(y, f)), "caught": float(f[y == 1].mean()),
            "false_alarms": float(f[y == 0].mean())}


def paired_shares(y, flags: dict, pairs, idx) -> dict:
    """flags: {name: flags}; pairs: [(a, b)]; idx: the resamples (one row of positions each). For each pair, a minus
    b in macro F1, caught and false alarms: the difference, its 95% interval (pipeline.metrics.ci, a percentile interval) and the
    share of resamples above 0, the way pipeline.evaluate.paired_bootstrap reports macro F1."""
    import numpy as np

    from pipeline.metrics import ci

    y = np.asarray(y)
    f = {m: np.asarray(v, bool) for m, v in flags.items()}
    used = sorted({m for pair in pairs for m in pair})
    point = {m: shares(y, f[m]) for m in used}
    boot = {m: {k: np.empty(len(idx)) for k in SHARES} for m in used}
    for j, i in enumerate(idx):
        for m in used:
            for k, v in shares(y[i], f[m][i]).items():
                boot[m][k][j] = v
    out = {}
    for a, b in pairs:
        d = {k: boot[a][k] - boot[b][k] for k in SHARES}
        out[f"{a} - {b}"] = {k: {"diff": point[a][k] - point[b][k], "ci": ci(d[k]),
                                 "share_above_0": float((d[k] > 0).mean())} for k in SHARES}
    return out


def table1_flags(y, running: dict, text: dict, refs: dict, frozen: dict) -> dict:
    """Every Table 1 row's score and flags on the test conversations, made the way the final test made them
    (pipeline.scoring.full_report and report): {row: (score or None, flags)}. The card-type models flag at the first
    crossing of their frozen thresholds; the latest-message card also at its end threshold (first crossing, and its
    end risk alone); the text baselines and references at their training cuts; the raw verdicts as given."""
    import numpy as np

    from pipeline import scoring as S

    rule, models = frozen["design"]["alarm"], frozen["models"]
    out = {}
    for name, thr in (("card", frozen["threshold_end"]), ("latest", models["latest"]["threshold_alarm"]),
                      ("keyword_card", models["keyword_card"]["threshold_end"]),
                      ("lr", models["lr"]["threshold_end"]), ("rounded_lr", models["rounded_lr"]["threshold_end"])):
        a = S.alarm_arrays(running[name], thr, rule)
        out[name] = (a["r_star"], a["flag_at"] >= 0)
    thr = models["latest"]["threshold_end"]
    a = S.alarm_arrays(running["latest"], thr, rule)
    out["latest_end_threshold_first_crossing"] = (a["r_star"], a["flag_at"] >= 0)
    out["latest_end_threshold_end"] = (a["end"], a["end"] >= thr)
    for name, score in text.items():
        s = np.asarray(score, float)
        out[name] = (s, np.asarray(score, bool) if name == "short_keyword_rule" else s >= frozen["text"][name]["threshold"])
    for name, r in refs.items():
        s = np.asarray(r["score"], float)
        out[name] = (s, s >= r["cut"])
        if r.get("raw") is not None:
            out[f"{name}_raw_verdict"] = (None, np.asarray(r["raw"], bool))
    return out


def committed_shares(committed: dict, added: dict) -> dict:
    """Every Table 1 row's macro F1, caught and false alarms as already saved: by the final test (metrics.json) and,
    for the raw verdicts' caught and false alarms, by added_after_test.json. A row has only the numbers saved for it."""
    base, ref, main = committed["baselines"], committed["references"], committed["card"]["main"]
    out = {"card": {"macro_f1": main["macro_f1"], "caught": main["flagged_malicious"],
                    "false_alarms": main["false_alarms_benign"]}}
    for name, b in base.items():            # the card-type baselines save false_alarms_benign, the text ones flagged_benign
        out[name] = {"macro_f1": b["macro_f1"], "caught": b["flagged_malicious"],
                     "false_alarms": b["false_alarms_benign" if name in TABLE1_CARDS else "flagged_benign"]}
    end = base["latest"]["at_its_end_threshold"]
    out["latest_end_threshold_first_crossing"] = {"macro_f1": end["first_crossing_macro_f1"],
                                                  "false_alarms": end["first_crossing_false_alarms"]}
    out["latest_end_threshold_end"] = {"macro_f1": end["end_macro_f1"]}
    for name, r in ref.items():
        out[name] = {"macro_f1": r["macro_f1"], "caught": r["flagged_malicious"], "false_alarms": r["flagged_benign"]}
        if "raw_verdict" in r:
            raw = added["raw_verdicts"][name]
            out[f"{name}_raw_verdict"] = {"macro_f1": r["raw_verdict"]["macro_f1"], "caught": raw["caught"],
                                          "false_alarms": raw["false_alarms"]}
    return out


def paired_rates(frozen_path: Path, out_path: Path = PAIRED_RATES) -> dict:
    """The card minus every Table 1 row in macro F1, caught and false alarms, with 95% paired intervals (Dec 6, for the
    paper; planned metrics, docs/preregistration.md: "Differences come with 95% paired bootstrap intervals (1,000
    resamples)"). Computed after the final run, which saved intervals only for macro F1 and AUROC,
    from its saved test inputs only, as `score` used them: the cached test labels and the cards from the fit cache (never solved
    again), the text baselines refitted on training at their frozen settings, and the references' saved reads; no
    reader or model is called. The same resamples as the final test (seed 0, 1,000, shared by every model).

    Before anything is written, the committed test numbers must come back: every row's saved macro F1, caught and
    false alarms, and the 12 saved paired comparisons (macro F1 and AUROC: difference, interval, share above 0). The
    new intervals' macro F1 must then equal those comparisons exactly, so the resamples are the final test's.
    Aggregates only."""
    from pipeline.metrics import to_jsonable
    from pipeline.seconvo.flags import flag_messages
    from pipeline import final_inputs as FI
    from pipeline import labels as L
    from pipeline.config import LABELS_DIR, N_BOOT, SEED
    from pipeline.data import load_train
    from pipeline.evaluate import paired_bootstrap
    from pipeline.run_cv import bundle_for

    state = git_state(strict=False)
    frozen = json.loads(Path(frozen_path).read_text())
    conv, msgs = load_train()
    conv_t, msgs_t = load_test(allow=FINAL_TEST)
    ids_t = [int(c) for c in conv_t.conv_id]
    y_t = conv_t.label.to_numpy()
    tables = {"decision": L.read(LABELS_DIR / "decision_test.parquet"), "keywords": L.keywords(flag_messages(msgs_t))}
    running = {}
    for name, (_, _, _, cfg) in FI.card_models(RunConfig(**frozen["design"])).items():
        if name not in TABLE1_CARDS:
            continue
        model = FI.final_card(cfg, bundle_for(cfg, conv, msgs, FI.concepts_of(cfg)), frozen["models"][name]["size"])
        if name == "card":
            got = sorted((f, int(round(float(p)))) for f, p in zip(model["card"].features, model["card"].points) if p)
            if got != sorted((p["feature"], p["points"]) for p in frozen["final_card"]["points"]):
                raise SystemExit("the cached final card differs from the frozen one")
        test = bundle_for(cfg, conv_t, msgs_t, FI.concepts_of(cfg), tables={"reader": tables[cfg.reader]})
        running[name] = FI.running(test, cfg, model)
    text = FI.text_scores(msgs, conv.conv_id.to_numpy(), conv.label.to_numpy(), msgs_t, ids_t, frozen["text"])
    refs, _ = FI.references("test", ids_t, frozen)
    rows = table1_flags(y_t, running, text, refs, frozen)

    committed = json.loads((RESULTS_FINAL / "metrics.json").read_text())
    want = committed_shares(committed, json.loads(ADDED_AFTER_TEST.read_text()))
    if set(want) != set(rows):
        raise SystemExit(f"the rows differ from the saved ones: {sorted(set(want) ^ set(rows))}")
    got = {name: shares(y_t, flags) for name, (_, flags) in rows.items()}
    same = {f"{name}: {k}": round(got[name][k], 5) == round(v, 5) for name, w in want.items() for k, v in w.items()}
    saved_pairs = [k.split(" - ", 1)[1] for k in committed["comparisons"]]
    arrays = {n: rows[n] * 2 for n in ["card"] + saved_pairs}
    _, diffs = paired_bootstrap(y_t, arrays, [("card", n) for n in saved_pairs], n_boot=N_BOOT)
    for key, saved in committed["comparisons"].items():
        for met, d in saved.items():
            new = diffs[key][met]
            same[f"{key}: {met}"] = (round(new["diff"], 5) == d["diff"] and [round(c, 5) for c in new["ci"]] == d["ci"]
                                     and round(new["share_above_0"], 5) == d["share_above_0"])
    if not all(same.values()):
        raise SystemExit(f"the saved test inputs do not give the committed test numbers back: "
                         f"{[k for k, v in same.items() if not v]}")

    idx = resamples(len(y_t), N_BOOT, SEED)
    flags = {name: f for name, (_, f) in rows.items()}
    pairs = [("card", name) for name in rows if name != "card"]
    card_minus = paired_shares(y_t, flags, pairs, idx)
    for name in saved_pairs:
        new, old = card_minus[f"card - {name}"]["macro_f1"], diffs[f"card - {name}"]["macro_f1_end"]
        same[f"card - {name}: same resamples"] = (new["diff"] == old["diff"] and new["ci"] == old["ci"]
                                                 and new["share_above_0"] == old["share_above_0"])
    if not all(same.values()):
        raise SystemExit("the new intervals do not use the final test's resamples")
    n_mal, n_ben = int((y_t == 1).sum()), int((y_t == 0).sum())
    out = {"date": date.today().isoformat(),
           "label": "computed after the final run (on Dec 6, for the paper), from its saved inputs and with the same "
                    "resamples: the run itself saved paired intervals only for macro F1 and AUROC. Planned metrics "
                    "(docs/preregistration.md: differences come with 95% paired bootstrap intervals), so not "
                    "labelled 'added after the test' (decided on Dec 6); report-only, nothing in the pipeline changes",
           **state, "test_numbers_given_back": same, "n_boot": N_BOOT, "seed": SEED,
           "conversations": {"malicious": n_mal, "benign": n_ben},
           "rows": {"what": "each row's macro F1, caught (share of the malicious conversations flagged) and false alarms "
                            "(share of the benign ones flagged), with the counts, from its flags on the 360 test "
                            "conversations (human labels)",
                    **{name: {**got[name], "caught_n": int(round(got[name]["caught"] * n_mal)),
                              "false_alarm_n": int(round(got[name]["false_alarms"] * n_ben)),
                              "saved_before": sorted(want[name])} for name in rows}},
           "card_minus_row": {"what": "the card's flags minus each row's in macro F1, caught and false alarms: the "
                                      "difference, its 95% paired bootstrap interval (percentiles 2.5 and 97.5 over "
                                      "the same 1,000 resamples for every row) and the share of resamples above 0",
                              **{k.split(" - ", 1)[1]: v for k, v in card_minus.items()}}}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(to_jsonable(out), indent=1) + "\n")
    return out


def decision_test_spend() -> float:
    """Both test caches (the two reworded versions share one file, which spend() counts once)."""
    from pipeline import label_runs as R

    return (R.decision_reader(R.FROZEN, TEST_CACHE).spend()
            + R.reworded_readers(cache=TEST_REWORDED_CACHE)[0].spend())


def decision_test_labels(send: bool = False, cap: float = TEST_LABELS_CAP) -> dict:
    """The decision model's concept labels for every test message, as on training: the frozen pass, the borderline
    re-asks, the combined table. Messages only (no conversation label); counts and spend only (no metric)."""
    from pipeline import concepts as K
    from pipeline import label_runs as R
    from pipeline import labels as L
    from pipeline.config import LABELS_DIR, REASK_BAND

    _, msgs = load_test(allow=FINAL_TEST)
    items = msgs[["conv_id", "idx", "role", "text"]]
    frozen_reader = R.decision_reader(R.FROZEN, TEST_CACHE)
    rep = {"messages": len(items), "version": frozen_reader.version, "cap_usd": cap,
           "spent_before": round(decision_test_spend(), 6)}
    rep["pass"] = frozen_reader.run(items, send=send, max_usd=cap - decision_test_spend() if send else None)
    if not send:
        return rep                      # the re-asks depend on the pass's answers
    frozen = frozen_reader.labels("decision")
    todo = R.borderline_items(frozen, items)
    lo, hi = REASK_BAND
    rep["borderline"] = {"answers": int(((frozen.p > lo) & (frozen.p < hi)).sum()), "of_answers": len(frozen),
                         "messages": len(todo), "runs": []}
    again = R.reworded_readers(cache=TEST_REWORDED_CACHE)
    for r in again:
        rep["borderline"]["runs"].append({"version": r.version,
                                          "run": r.run(todo, send=True, max_usd=cap - decision_test_spend())})
    lab = R.combine(frozen, [r.labels("decision") for r in again])
    L.validate(lab, items[["conv_id", "idx", "role"]], K.labelling_set())
    L.write(lab, LABELS_DIR / "decision_test.parquet")
    rep.update(labels=len(lab), labelled_messages=int(lab[["conv_id", "idx"]].drop_duplicates().shape[0]),
               refusal_rate=round(L.refusal_rate(lab), 5), averaged=int((lab.n_asks > 1).sum()),
               spent=round(decision_test_spend(), 6))
    return rep


def full_read_test(send: bool = False) -> dict:
    """The decision model's two reads of each test transcript (pipeline/full_read.py), under the total cap shared
    with the training reads. Transcripts only (no label); counts and spend only (no metric)."""
    from pipeline import full_read as FR

    _, msgs = load_test(allow=FINAL_TEST)
    return FR.run("test", msgs[["conv_id", "idx", "name", "text"]], send=send)


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="step", required=True)
    s = sub.add_parser("score")
    s.add_argument("--frozen", required=True, type=Path, help="the frozen RunConfig as JSON")
    s.add_argument("--i-have-approval", action="store_true")
    for name in ("judge-inputs", "judge-check"):
        sub.add_parser(name).add_argument("--judge-reads-approved", action="store_true")
    for name, flag in (("test-labels", "--test-labels-approved"), ("full-read-test", "--full-read-approved")):
        t = sub.add_parser(name)
        t.add_argument(flag, action="store_true")
        t.add_argument("--send", action="store_true")
    post_hoc = {"explore": explore_post_hoc, "explore-missed": explore_missed,
                "added-after-test": added_after_test, "paired-rates": paired_rates}
    for name in post_hoc:
        e = sub.add_parser(name)
        e.add_argument("--post-hoc", action="store_true")
        e.add_argument("--frozen", type=Path, default=RESULTS_FINAL / "frozen.json")
    a = p.parse_args(argv)
    if a.step in post_hoc:
        if not a.post_hoc:
            raise SystemExit(f"{a.step} is post hoc (not part of the bars); say so with --post-hoc")
        out = post_hoc[a.step](a.frozen)
        print(json.dumps({"commit": out["commit"], "uncommitted": out.get("uncommitted")}, indent=1))
    elif a.step == "test-labels":
        if not a.test_labels_approved:
            raise SystemExit("the test labels cost money (capped at $1.50): pass --test-labels-approved to confirm")
        print(json.dumps(decision_test_labels(send=a.send), indent=1, default=str))
    elif a.step == "full-read-test":
        if not a.full_read_approved:
            raise SystemExit("the test full reads cost money (under $1): pass --full-read-approved to confirm")
        print(json.dumps(full_read_test(send=a.send), indent=1, default=str))
    elif a.step == "score":
        if not a.i_have_approval:
            raise SystemExit("the test set is used once, for the frozen pipeline: pass --i-have-approval to confirm")
        out = score(a.frozen)
        print(json.dumps({"commit": out["commit"], "bars": out["bars"]}, indent=1, default=str))
    else:
        if not a.judge_reads_approved:
            raise SystemExit("the judge's test reads are made by Opus subagents: pass --judge-reads-approved to confirm")
        print(json.dumps(judge_inputs() if a.step == "judge-inputs" else judge_check()))


if __name__ == "__main__":
    main()
