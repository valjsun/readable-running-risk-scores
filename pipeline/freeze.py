"""The settings frozen on training for the final test, and the training check of the scoring code.

    python -m pipeline.freeze settings [--write]   the exact settings -> results/pipeline-final/frozen.json
    python -m pipeline.freeze check [--write]      scores the out-of-fold training predictions with pipeline.scoring
                                                   and compares them with parts 5 and 6's committed numbers
                                                   -> results/pipeline-final/training_check.json
    python -m pipeline.freeze inputs [--write]     every other model's settings and final card (part 7's three new
                                                   cross-validation runs are made here) -> frozen.json's "models"
                                                   and "text"
    python -m pipeline.freeze check-inputs [--write]  every model's out-of-fold training predictions, made the way
                                                   the test's are, against every committed number
                                                   -> results/pipeline-final/training_check_inputs.json

Everything here uses the training conversations only. The settings are recomputed at full precision from the cached
runs (the committed results files round to 5 decimals), so the final test applies exactly what training chose:
- the design and its final card (part 5), whose fitted card must be in the fit cache with the committed points;
- the end and after-5 thresholds and the band widths, from the design's out-of-fold risks (part 6);
- the judge's cuts and the cuts that matched the card's false-alarm rates (part 6, results/pipeline-labels);
- the decision model's full-read cuts and the Qwen references' thresholds, picked on their training reads by the same
  rule.
The check passes when every number it recomputes equals the committed one at their 5 decimals.
"""

import argparse
import json
from dataclasses import asdict

import numpy as np
import pandas as pd

from pipeline.metrics import choose_threshold
from pipeline import concepts as K
from pipeline import decision as DEC
from pipeline import evaluate as E
from pipeline import scoring as S
from pipeline.config import PIPE, ROOT, RunConfig
from pipeline.parts import SHARES

OUT = ROOT / "results" / "pipeline-final"
FROZEN, CHECK = OUT / "frozen.json", OUT / "training_check.json"
CHECK_INPUTS = OUT / "training_check_inputs.json"
FITS = PIPE / "fits"


def committed(name: str) -> dict:
    return json.loads((ROOT / "results" / name / "metrics.json").read_text())


def design() -> RunConfig:
    return RunConfig(**committed("pipeline-card")["design_after"])


def oof(cfg: RunConfig, jobs: int = 4):
    """The design's out-of-fold run on the training conversations, from the cached cards (no solve)."""
    from pipeline.data import folds, load_train
    from pipeline.run_cv import bundle_for

    conv, msgs = load_train()
    bundle = bundle_for(cfg, conv, msgs, K.concept_set(cfg.concept_set))
    return conv, msgs, bundle, E.cv(bundle, cfg, folds(conv), jobs=jobs, fit_cache=FITS)


def final_model(cfg: RunConfig, bundle, points: list) -> dict:
    """The final card from the fit cache, refusing to solve again: a new time-limited solve could end differently,
    and the final test must use the card committed in results/pipeline-card/."""
    y = np.asarray(bundle.y)
    X_all, info_all = E.end_table(E.train_flags(bundle, cfg), bundle.is_sender, bundle.concepts)
    sel = E.fold_features(X_all, info_all, y, np.arange(len(y)), cfg)
    info = [info_all[j] for j in sel]
    size = committed("pipeline-card")["final_card"]["size"]
    key = E.fit_key(X_all[:, sel], y, info, cfg, size, bundle.concepts)
    if not (FITS / f"{key}.json").exists():
        raise SystemExit(f"the final card is not in the fit cache ({key}); it is never solved again")
    model = E.cached_fit(FITS, X_all[:, sel], y, info, cfg, size, bundle.concepts)
    got = sorted((n, int(round(float(p)))) for n, p in zip(model["card"].features, model["card"].points) if p != 0)
    if got != sorted((p["feature"], p["points"]) for p in points):
        raise SystemExit("the cached final card differs from the committed one")
    return model


def judge_reads(split: str) -> pd.DataFrame:
    from pipeline import judge as J

    return pd.read_parquet(J.run_dir(split) / "reads.parquet")


def qwen_training_thresholds(conv) -> dict:
    """The Qwen full reads (ref0 zero-shot, ref2 two-shot): the macro F1 maximum cut on their training
    P(malicious) at the end, a missing P counting as the verdict."""
    ref = pd.read_parquet(ROOT / "data" / "seconvo" / "reference_llm.parquet")
    y = conv.set_index("conv_id").label
    out = {}
    for task in ("ref0", "ref2"):
        r = ref[(ref.task == task) & ref.is_end & ref.conv_id.isin(y.index)]
        p = r.p_malicious.where(r.p_malicious.notna(), (r.verdict == "malicious").astype(float))
        out[task] = float(choose_threshold(r.conv_id.map(y).to_numpy(), p.to_numpy(float)))
    return out


def settings(jobs: int = 4) -> dict:
    """Every setting the final test applies, from the training conversations, at full precision."""
    from pipeline import full_read as FR

    cfg = design()
    conv, _, bundle, res = oof(cfg, jobs)
    card = committed("pipeline-card")["final_card"]
    final_model(cfg, bundle, card["points"])
    t, r_star = float(res["threshold_end"]), np.asarray(res["oof"]["r_star"])
    widths = {str(s): (0.0 if s == 0 else float(DEC.band_for_share(r_star, t, s))) for s in SHARES}
    decision = committed("pipeline-decision")
    cuts = json.loads((ROOT / "results" / "pipeline-labels" / "judge_run.json").read_text())["thresholds"]
    matched = decision["early_catch"]["judge_at_card_false_alarms"]
    y = conv.set_index("conv_id").label
    fr = FR.reads("train")
    full_read = {read: float(choose_threshold(g.conv_id.map(y).to_numpy(), np.nan_to_num(g.p.to_numpy(float), nan=0.5)))
                 for read, g in fr.groupby("read")}
    return {"fixed_on": "2026-12-02", "split": "training conversations only",
            "design": asdict(cfg), "concepts": [c.key for c in K.asked(K.concept_set(cfg.concept_set))],
            "final_card": {k: card[k] for k in ("size", "intercept", "multiplier", "points")},
            "threshold_end": t, "threshold_5": float(res["threshold_5"]),
            "band_share": decision["headline_band"]["share"], "band_width": widths[str(decision["headline_band"]["share"])],
            "widths": widths,
            "judge": {"full": float(cuts["full"]["threshold"]), "first5": float(cuts["first5"]["threshold"]),
                      "matched": {r: float(m["judge"]["cut"]) for r, m in matched.items()}},
            "full_read": full_read, "qwen": qwen_training_thresholds(conv)}


def check(frozen: dict, jobs: int = 4) -> dict:
    """Score the out-of-fold training predictions with pipeline.scoring and compare with the committed numbers."""
    cfg = RunConfig(**frozen["design"])
    conv, _, bundle, res = oof(cfg, jobs)
    ids = [int(c) for c in bundle.conv_ids]
    reads = judge_reads("train")
    judge = {read: g.set_index("conv_id").risk.reindex(ids).to_numpy(float) for read, g in reads.groupby("read")}
    rep = S.report(bundle.y, res["oof"]["running"], frozen, judge=judge)
    c, p6, p5 = rep["card"], committed("pipeline-decision"), committed("pipeline-card")
    pairs = [("macro F1, first crossing, no abstention", c["main"]["macro_f1"], p6["runs"]["run1_no_abstention"]["macro_f1"]),
             ("malicious flagged", c["main"]["flagged_malicious"], p6["runs"]["run1_no_abstention"]["flagged_malicious"]),
             ("false alarms on benign", c["main"]["false_alarms_benign"], p6["runs"]["run1_no_abstention"]["false_alarms_benign"]),
             ("median messages to the first flag", c["main"]["median_messages_to_first_flag"],
              p6["runs"]["run1_no_abstention"]["median_messages_to_first_flag"]),
             ("10% band: share sent to a person", c["person_review"]["share_sent"], p6["runs"]["design"]["deferred_share"]),
             ("10% band: macro F1 on the conversations kept", c["person_review"]["macro_f1_kept"],
              p6["runs"]["design"]["macro_f1_kept"]),
             ("first 5 messages: macro F1 at their own threshold", c["first_5_messages"]["macro_f1"],
              p5["runs"]["design"]["after_5"]["macro_f1"])]
    for got, want in zip(c["review_curve"], p6["review_curve"]):
        for k in ("share_sent", "macro_f1_kept", "accuracy_kept"):
            pairs.append((f"review curve at {want['share']:.0%}: {k}", got[k], want[k]))
    for got, want in zip(c["running_alarm"]["early_catch"], p6["early_catch"]["card"]):
        for k in ("flagged_malicious", "flagged_benign"):
            pairs.append((f"early catch by message {want['message']}: {k}", got[k], want[k]))
    for read in ("first5", "full"):
        for k in ("caught", "false_alarms"):
            want_own = p6["early_catch"]["judge"][read]["flagged_" + ("malicious" if k == "caught" else "benign")]
            pairs.append((f"judge {read} at its training cut: {k}", rep["judge_early"][read]["training_cut"][k], want_own))
            pairs.append((f"judge {read} at the matched cut: {k}", rep["judge_early"][read]["matched_cut"][k],
                          p6["early_catch"]["judge_at_card_false_alarms"][read]["judge"][k]))
    rows = [{"quantity": q, "committed": w, "recomputed": round(float(g), 5), "same": round(float(g), 5) == w}
            for q, g, w in pairs]
    return {"date": "2026-12-02", "what": "pipeline.scoring on the out-of-fold training predictions, against the "
                                          "committed parts 5 and 6 numbers (5 decimals)",
            "frozen": str(FROZEN.relative_to(ROOT)), "compared": len(rows),
            "all_same": all(r["same"] for r in rows), "rows": rows}


def train_data():
    from pipeline.data import folds, load_train

    conv, msgs = load_train()
    return conv, msgs, folds(conv)


def models_settings(jobs: int = 4, log=print) -> dict:
    """Every card-type model's settings from its cross-validation run (part 7's new runs are made now, on training
    only), and its final card on all training conversations, cached: solved here if missing (`jobs` side by side,
    one core each), never in the final test."""
    from concurrent.futures import ThreadPoolExecutor

    from pipeline import final_inputs as FI
    from pipeline.run_cv import bundle_for

    conv, msgs, fold_of = train_data()
    specs, recs = FI.card_models(design()), {}
    for name, (role, part, run, c) in specs.items():
        recs[name] = FI.cv_record(part, run, c, lambda cs, c=c: bundle_for(c, conv, msgs, cs), fold_of, jobs, log)

    def fit(name):
        c = specs[name][3]
        return name, FI.final_card(c, bundle_for(c, conv, msgs, FI.concepts_of(c)), recs[name]["setting"], solve=True)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        models = dict(pool.map(fit, specs))
    out = {}
    for name, (role, part, run, c) in specs.items():
        rec, model = recs[name], models[name]
        entry = {"role": role, "part": part, "run": run, "config": asdict(c), "size": rec["setting"],
                 "threshold_end": float(rec["threshold_end"]), "threshold_5": float(rec["threshold_5"]),
                 "training_end_macro_f1": rec["end"]["macro_f1"]}
        if model.get("card") is not None:
            entry["points"] = [{"feature": f, "points": int(round(float(p)))}
                               for f, p in zip(model["card"].features, model["card"].points) if p != 0]
        out[name] = entry
        log(f"{name}: {role}, size {rec['setting']}, end macro F1 {rec['end']['macro_f1']:.4f}, final card ready")
    card = committed("pipeline-card")["final_card"]["points"]
    if sorted((p["feature"], p["points"]) for p in out["card"]["points"]) != sorted((p["feature"], p["points"]) for p in card):
        raise SystemExit("the card's final card differs from the committed one")
    return out


def text_settings() -> dict:
    from pipeline import final_inputs as FI

    conv, msgs, fold_of = train_data()
    t = FI.text_training(msgs, conv.conv_id.to_numpy(), conv.label.to_numpy(), fold_of)
    return {n: {"C": v["C"], "threshold": v["threshold"]} for n, v in t.items() if n != "short_keyword_rule"}


def inputs(frozen: dict, jobs: int = 4) -> dict:
    """frozen.json with every model's settings added; the settings already committed are left as they are."""
    out = dict(frozen)
    out["models"], out["text"] = models_settings(jobs), text_settings()
    if any(out[k] != frozen[k] for k in frozen if k not in ("models", "text")):
        raise SystemExit("a committed setting would change")
    return out


def predictions_key(frozen: dict) -> str:
    """What the training predictions depend on: each model's config and size and the references' reads; never a
    threshold or a cut, which only score them."""
    import hashlib

    spec = {"design": frozen["design"], "models": {n: [m["config"], m["size"]] for n, m in frozen["models"].items()},
            "text": sorted(frozen["text"])}
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]


def training_predictions(frozen: dict) -> tuple:
    """Every model's out-of-fold predictions on the training conversations, made by pipeline.final_inputs the way
    the test's are made (each conversation by its fold's card from the fit cache, nothing solved). Cached in
    data/pipeline/final/ under a hash of the frozen settings, so a rerun computes nothing again."""
    import pickle

    cache = PIPE / "final" / f"training_predictions_{predictions_key(frozen)}.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    y, preds = _training_predictions(frozen)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps((y, preds)))
    return y, preds


def _training_predictions(frozen: dict) -> tuple:
    from pipeline import final_inputs as FI
    from pipeline.run_cv import bundle_for

    conv, msgs, fold_of = train_data()
    ids, y = conv.conv_id.to_numpy(), conv.label.to_numpy()
    preds = {"ablation": {}}
    for name, (role, part, run, c) in FI.card_models(RunConfig(**frozen["design"])).items():
        b = bundle_for(c, conv, msgs, FI.concepts_of(c))
        r = FI.running(b, c, FI.fold_cards(c, b, fold_of, frozen["models"][name]["size"]))
        if role == "ablation":
            preds["ablation"][name] = r
        else:
            preds[name] = r
    t = FI.text_training(msgs, ids, y, fold_of)
    preds["text"] = {n: v["oof"] for n, v in t.items() if n != "short_keyword_rule"}
    preds["text"]["short_keyword_rule"] = t["short_keyword_rule"]["oof_flags"]
    preds["references"], preds["judge"] = FI.references("train", [int(c) for c in ids], frozen)
    return y, preds


def latest_alarm(frozen: dict) -> dict:
    """Bar 1, clarified on Dec 2 before any test score: the latest-message card flags at first crossing of
    a threshold picked on training for first crossing (the macro F1 maximum on its out-of-fold highest risk so far),
    the rule it is scored under, as the card's own threshold effectively is (the card's risk only climbs). Its risk
    rises and falls with each message, so the threshold picked on its end risk is crossed in almost every
    conversation."""
    y, preds = training_predictions(frozen)
    out = json.loads(json.dumps(frozen))
    r_star = np.array([float(np.max(r)) for r in preds["latest"]])
    out["models"]["latest"]["threshold_alarm"] = float(choose_threshold(np.asarray(y), r_star))
    if any(out[k] != frozen[k] for k in frozen if k != "models") or any(
            out["models"][n] != frozen["models"][n] for n in frozen["models"] if n != "latest"):
        raise SystemExit("only the latest-message card's alarm threshold may be added")
    return out


def check_inputs(frozen: dict) -> dict:
    """Every model's out-of-fold training numbers through pipeline.scoring.full_report, against every committed one;
    part 7's new runs and the text baselines have no committed numbers and are listed as new."""
    y, preds = training_predictions(frozen)
    rep = S.full_report(y, preds, frozen)
    p6 = committed("pipeline-decision")
    parts = {"part3": committed("pipeline-uncertainty"), "part4": committed("pipeline-memory"),
             "part5": committed("pipeline-card")}
    pairs = [("card: macro F1, first crossing", rep["card"]["main"]["macro_f1"], p6["runs"]["run1_no_abstention"]["macro_f1"], 5),
             ("card: 10% band, macro F1 kept", rep["card"]["person_review"]["macro_f1_kept"], p6["runs"]["design"]["macro_f1_kept"], 5),
             ("part 6 two in a row: macro F1", rep["ablation"]["part6_two_in_a_row"]["macro_f1"], p6["runs"]["run2_two_in_a_row"]["macro_f1"], 5)]
    for name, m in frozen["models"].items():
        if m["part"] in parts:
            got = rep["baselines"].get(name) or rep["ablation"].get(name)
            if got is None:                                     # the card itself: its numbers are in rep["card"]
                continue
            want = parts[m["part"]]["runs"][m["run"]]
            pairs += [(f"{name}: end macro F1", got["end_macro_f1"], want["end"]["macro_f1"], 5),
                      (f"{name}: after-5 macro F1", got["after_5_macro_f1"], want["after_5"]["macro_f1"], 5)]
    judge = json.loads((ROOT / "results" / "pipeline-labels" / "judge_run.json").read_text())["thresholds"]["full"]
    fr = json.loads((ROOT / "results" / "pipeline-labels" / "full_read_run.json").read_text())["training"]["full"]
    refs = rep["references"]
    pairs += [("Opus judge: macro F1 at its cut", refs["opus_judge"]["macro_f1"], judge["macro_f1"], 3),
              ("Opus judge: raw verdict macro F1", refs["opus_judge"]["raw_verdict"]["macro_f1"], judge["raw_verdict"]["macro_f1"], 3),
              ("decision model full read: macro F1 at its cut", refs["decision_full_read"]["macro_f1"], fr["macro_f1"], 3)]
    rows = [{"quantity": q, "committed": w, "recomputed": round(float(g), d), "same": round(float(g), d) == w}
            for q, g, w, d in pairs]
    new = {**{n: {k: round(float(v), 5) for k, v in rep["baselines"][n].items() if isinstance(v, float)}
              for n in rep["baselines"] if frozen["models"].get(n, {}).get("part", "text") in ("part7", "text")},
           **{n: {k: round(float(v), 5) for k, v in rep["ablation"][n].items() if isinstance(v, float)}
              for n in rep["ablation"] if frozen["models"].get(n, {}).get("part") == "part7"},
           **{n: {k: round(float(v), 5) for k, v in refs[n].items() if isinstance(v, float)}
              for n in ("qwen_zero_shot", "qwen_two_shot")}}
    if "at_its_end_threshold" in rep["baselines"].get("latest", {}):
        new["latest"]["at_its_end_threshold"] = {k: round(float(v), 5) for k, v in
                                                 rep["baselines"]["latest"]["at_its_end_threshold"].items()}
    return {"date": "2026-12-02", "what": "every model's out-of-fold training predictions made by pipeline.final_inputs "
                                          "the way the final test's are made, scored by pipeline.scoring.full_report, against "
                                          "the committed numbers; models without one are listed as new",
            "compared": len(rows), "all_same": all(r["same"] for r in rows), "rows": rows,
            "new_training_numbers": new,
            "note": "references are scored at cuts picked on these same training reads (in sample); cards and text "
                    "baselines are out of fold"}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Settings frozen on training, and the training checks of the scoring.")
    ap.add_argument("step", choices=["settings", "check", "inputs", "check-inputs", "bar1"])
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args(argv)
    if a.step == "settings":
        out, path = settings(a.jobs), FROZEN
    elif a.step == "check":
        out, path = check(json.loads(FROZEN.read_text()), a.jobs), CHECK
    elif a.step == "inputs":
        out, path = inputs(json.loads(FROZEN.read_text()), a.jobs), FROZEN
    elif a.step == "bar1":
        out, path = latest_alarm(json.loads(FROZEN.read_text())), FROZEN
    else:
        out, path = check_inputs(json.loads(FROZEN.read_text())), CHECK_INPUTS
    if a.write:
        OUT.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=1) + "\n")
    shown = (out["models"]["latest"] if a.step == "bar1" else out if a.step in ("settings", "inputs")
             else {k: v for k, v in out.items() if k != "rows"})
    print(json.dumps(shown, indent=1, default=str))
    if a.step in ("check", "check-inputs") and not out["all_same"]:
        bad = [r for r in out["rows"] if not r["same"]]
        raise SystemExit(f"{len(bad)} numbers differ: " + "; ".join(f"{r['quantity']}: {r['recomputed']} vs "
                                                                      f"{r['committed']}" for r in bad[:5]))


if __name__ == "__main__":
    main()
