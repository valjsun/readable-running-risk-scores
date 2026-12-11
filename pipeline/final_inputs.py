"""Part 7's predictions: every model of the final report, fitted on the training
conversations with settings fixed there, predicting the same way for any set of conversations.

On training, each conversation is predicted by its fold's card from the fit cache: the out-of-fold check (`python -m
pipeline.freeze check-inputs`). In the final test, every test conversation is predicted by the card fitted on all
training conversations (`python -m pipeline.final_test score`). A card is never solved again for the test: a time-limited solve
could end differently, so a card missing from the fit cache stops the run.

Models:
- cards: the design's card; the baselines that are cards (the card on the latest message only, the keyword card on
  concept set A, which is all the keyword lists cover, logistic regression and its rounding); and the ablation runs
  (part 1's set A under the final design, parts 3-5's runs), each rebuilt exactly as its part built it, which its
  cached run's fingerprint confirms;
- text baselines (bag of words on the transcript and on the last sender message, length only, the short keyword
  rule);
- full-transcript references (the Opus judge, the decision model's full read, the Qwen reads).
"""

import json
from dataclasses import replace

import numpy as np
import pandas as pd

from pipeline import baselines as B
from pipeline import concepts as K
from pipeline import evaluate as E
from pipeline.config import PIPE, ROOT, RunConfig, get_run
from pipeline.data import fold_positions
from pipeline.metrics import choose_threshold
from pipeline.runs import cv_run, fingerprint
from pipeline.seconvo import views

FITS, PARTS = PIPE / "fits", PIPE / "parts"
TEXT = {"bow_full": (views.transcript, B.text_model, B.C_TEXT),
        "bow_last_sender": (views.last_sender, B.text_model, B.C_TEXT),
        "length_only": (views.length_features, B.numeric_model, B.C_NUMERIC)}


def committed(name: str) -> dict:
    return json.loads((ROOT / "results" / name / "metrics.json").read_text())


def card_models(design: RunConfig) -> dict:
    """name -> (role, part, run, RunConfig) for every card-type model."""
    p3 = RunConfig()                                                  # parts.Ctx.base: the design entering part 3
    p4 = RunConfig(**committed("pipeline-uncertainty")["design_after"])
    p5 = RunConfig(**committed("pipeline-memory")["design_after"])
    out = {"card": ("card", "part5", "design", design),
           "latest": ("baseline", "part7", "latest", replace(design, memory="latest")),
           "keyword_card": ("baseline", "part7", "keyword_card", replace(design, reader="keywords", concept_set="A")),
           "lr": ("baseline", "part5", "lr", get_run("p5_ref_lr", p5)),
           "rounded_lr": ("baseline", "part5", "rounded_lr", get_run("p5_ref_rounded_lr", p5)),
           "set_A": ("ablation", "part7", "set_A", replace(design, concept_set="A"))}
    for run in ("design", "run1", "run2", "run3", "pilot_ref"):
        out[f"part3_{run}"] = ("ablation", "part3", run, p3 if run == "design" else get_run(f"p3_{run}", p3))
    for run in ("run2", "run3", "run4"):          # part 4's design is part 3's run 2, its run 1 the final design
        out[f"part4_{run}"] = ("ablation", "part4", run, get_run(f"p4_{run}", p4))
    for run in ("run1", "run2", "run3"):
        out[f"part5_{run}"] = ("ablation", "part5", run, get_run(f"p5_{run}", p5))
    return out


def concepts_of(cfg: RunConfig) -> list:
    return K.concept_set(cfg.concept_set)


def record_path(part: str, run: str):
    return PARTS / part / f"cv_{part}.{run}.json"


def cv_record(part: str, run: str, cfg: RunConfig, make_bundle=None, fold_of=None, jobs: int = 4, log=print) -> dict:
    """A model's cross-validation run: the cached record of its part (refused unless its fingerprint is the rebuilt
    config's), or, for part 7's new runs, a cached run made now (training only)."""
    path = record_path(part, run)
    if not path.exists():
        if part != "part7" or make_bundle is None:
            raise SystemExit(f"no cached run at {path}")
        return cv_run(f"part7.{run}", concepts_of(cfg), make_bundle, cfg, fold_of, jobs, PARTS / "part7",
                      log=log, fit_cache=FITS)
    rec = json.loads(path.read_text())
    if rec["fingerprint"] != fingerprint(cfg, concepts_of(cfg), None):
        raise SystemExit(f"{path}: the rebuilt config is not the one this run was made with")
    return rec


def _fit(X, y, info, cfg: RunConfig, size, concepts, solve: bool) -> dict:
    """A card from the fit cache; solve=True fits and caches it if missing (training only). Logistic regression is
    deterministic and never cached."""
    if cfg.solver == "lr":
        return E.fit_model(X, y, info, cfg, size, concepts)
    key = E.fit_key(X, y, info, cfg, size, concepts)
    if not solve and not (FITS / f"{key}.json").exists():
        raise SystemExit(f"a card is missing from the fit cache ({cfg.solver}, size {size}, key {key}); it is never "
                         "solved again here")
    return E.cached_fit(FITS, X, y, info, cfg, size, concepts)


def fold_cards(cfg: RunConfig, bundle, fold_of: dict, size) -> list:
    """Each training conversation's model: its fold's card at the chosen size, rebuilt from the same inputs as
    evaluate.cv, so it comes from the fit cache."""
    y = np.asarray(bundle.y)
    X_all, info_all = E.end_table(E.train_flags(bundle, cfg), bundle.is_sender, bundle.concepts)
    model_of = [None] * len(y)
    for tr, te in fold_positions(bundle.conv_ids, fold_of):
        sel = E.fold_features(X_all, info_all, y, tr, cfg)
        m = _fit(X_all[np.ix_(tr, sel)], y[tr], [info_all[j] for j in sel], cfg, size, bundle.concepts, solve=False)
        for i in te:
            model_of[i] = m
    return model_of


def final_card(cfg: RunConfig, train_bundle, size, solve: bool = False) -> dict:
    """The card fitted on all training conversations at the chosen size (as runs.final_card fits it)."""
    y = np.asarray(train_bundle.y)
    X_all, info_all = E.end_table(E.train_flags(train_bundle, cfg), train_bundle.is_sender, train_bundle.concepts)
    sel = E.fold_features(X_all, info_all, y, np.arange(len(y)), cfg)
    return _fit(X_all[:, sel], y, [info_all[j] for j in sel], cfg, size, train_bundle.concepts, solve)


def running(bundle, cfg: RunConfig, model_of) -> list:
    """The running risk of every conversation in a bundle, each with its model (a list, or one model for all)."""
    ms = model_of if isinstance(model_of, list) else [model_of] * len(bundle.y)
    return [E.running_risk(bundle.P[i], bundle.is_sender[i], bundle.concepts, ms[i], cfg, int(bundle.conv_ids[i]))
            for i in range(len(bundle.y))]


def text_training(msgs: pd.DataFrame, ids, y, fold_of: dict) -> dict:
    """The text baselines on training: each one's C and threshold, from its out-of-fold scores, and
    the short keyword rule's out-of-fold flags (its words picked on the training folds)."""
    y, out = np.asarray(y), {}
    for name, (view, make, grid) in TEXT.items():
        cv = B.cv_scores(view(msgs, ids), y, ids, fold_of, make, grid)
        out[name] = {"C": float(cv["C"]), "threshold": float(choose_threshold(y, cv["oof"])), "oof": cv["oof"]}
    out["short_keyword_rule"] = {"oof_flags": B.short_keyword_rule(msgs, ids, y, fold_of)["flags"]}
    return out


def text_scores(train_msgs, train_ids, train_y, msgs, ids, settings: dict) -> dict:
    """The text baselines on new conversations: each fitted on all training conversations at its frozen C (all are
    deterministic), and the short keyword rule with its 10 words picked on all training conversations."""
    out = {}
    for name, (view, make, _) in TEXT.items():
        model = make(settings[name]["C"]).fit(view(train_msgs, train_ids), np.asarray(train_y))
        out[name] = model.predict_proba(view(msgs, ids))[:, 1]
    words = B.rule_words(views.transcript(train_msgs, train_ids), np.asarray(train_y))
    out["short_keyword_rule"] = B.rule_flags(views.transcript(msgs, ids), words)
    return out


def references(split: str, ids, frozen: dict) -> tuple:
    """The full-transcript references for one split's conversations, at their training cuts, and the judge's two
    reads for the early-catch comparison: ({name: {"score", "cut", "raw"}}, {"first5", "full"})."""
    from pipeline import full_read as FR
    from pipeline import judge as J

    reads = pd.read_parquet(J.run_dir(split) / "reads.parquet")
    by = {r: g.set_index("conv_id") for r, g in reads.groupby("read")}
    judge = {r: by[r].risk.reindex(ids).to_numpy(float) for r in ("first5", "full")}
    fr = FR.reads(split)
    fr_full = fr[fr.read == "full"].set_index("conv_id").p.reindex(ids).to_numpy(float)
    ref = pd.read_parquet(ROOT / "data" / "seconvo" / "reference_llm.parquet")
    refs = {"opus_judge": {"score": judge["full"], "cut": frozen["judge"]["full"],
                           "raw": (by["full"].verdict.reindex(ids) == "malicious").to_numpy()},
            "decision_full_read": {"score": np.nan_to_num(fr_full, nan=0.5), "cut": frozen["full_read"]["full"]}}
    for task, name in (("ref0", "qwen_zero_shot"), ("ref2", "qwen_two_shot")):
        r = ref[(ref.task == task) & ref.is_end].set_index("conv_id").reindex(ids)
        p = r.p_malicious.where(r.p_malicious.notna(), (r.verdict == "malicious").astype(float))
        refs[name] = {"score": p.fillna(0.5).to_numpy(float), "cut": frozen["qwen"][task],
                      "raw": (r.verdict == "malicious").to_numpy()}
    return refs, judge
