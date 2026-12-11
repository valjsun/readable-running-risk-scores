"""Part 1: round 3's admission test and the choice among concept sets A, B and C.

    python -m pipeline.part1 time [--jobs 4]   one wave of RiskSLIM solves (set B, size 7) and part 1's projected time
    python -m pipeline.part1 run [--jobs 4]    round 3, then A, B and C; writes results/pipeline-concepts/

Fixed before any run (1 Dec 2026):
  setup        run p1_opus: the design card (RiskSLIM on a FasterRisk shortlist, signs, one version per concept,
               design memory features, the 1% filter; plain cross-validation on the shared folds; size by
               out-of-fold AUROC, threshold by out-of-fold macro F1), learning from and predicting with the final
               Opus labels (0/1 labels propagate to themselves, so prediction takes the yes/no path)
  main number  out-of-fold macro F1 at the end of the conversation
  round 3      B plus each candidate; a candidate is admitted if macro F1 rises by at least PART1_MARGIN over B
               (the point estimate). If both pass, the larger gain goes in first, and the other stays only if it
               adds PART1_MARGIN on top of it. C = B + admitted (C equals B if none).
  A, B, C      start from A; a larger set replaces the current choice only if it beats it by PART1_MARGIN
  reported     AUROC, macro F1 after 5 messages, Brier, ECE, paired bootstrap intervals, each set's vague concepts
               (uncertainty.agreed_split) and which of them its card uses; none of these decides anything.

Each cross-validation run is cached in data/pipeline/part1/ (git-ignored) with its wall time, so a stop loses
nothing and a rerun reuses it; `run` stops before starting a run once the cached runs' time passes STOP_AFTER_S.
Training conversations only.
"""

import argparse
import csv
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import date

import numpy as np

from pipeline.metrics import to_jsonable
from pipeline import concepts as K
from pipeline import evaluate as E
from pipeline import uncertainty as U
from pipeline.config import KS, N_BOOT, N_FOLDS, PART1_MARGIN, PIPE, ROOT, get_run
from pipeline.data import fold_positions
from pipeline.runs import EPS, Stop, cv_run, final_card, spent_s  # noqa: F401 (part of part1's API)

CACHE = PIPE / "part1"
OUT = ROOT / "results" / "pipeline-concepts"
STOP_AFTER_S = 3 * 3600


# ---------------------------------------------------------------- the rules (fixed before any run)

def passing(f1_base: float, f1_alone: dict, margin: float = PART1_MARGIN) -> list:
    """The candidates whose macro F1 beats the base by at least the margin, larger gain first (then by name)."""
    gains = {c: f - f1_base for c, f in f1_alone.items()}
    return sorted((c for c, g in gains.items() if g >= margin - EPS), key=lambda c: (-gains[c], c))


def admit(f1_base: float, f1_alone: dict, f1_both: float | None = None, margin: float = PART1_MARGIN) -> list:
    """Round 3's admitted candidates. When both pass, f1_both is B plus both: the second stays only if it adds
    the margin on top of the first."""
    p = passing(f1_base, f1_alone, margin)
    if len(p) < 2:
        return p
    if len(p) > 2:
        raise ValueError("round 3 has two candidates")
    if f1_both is None:
        raise ValueError("both candidates pass, so B plus both must be run first")
    first, second = p
    return [first, second] if f1_both - f1_alone[first] >= margin - EPS else [first]


def choose_set(f1: dict, margin: float = PART1_MARGIN) -> str:
    """Start from A; B, then C (when C differs from B), replaces the current choice only if it beats it by the
    margin, so the smaller set wins unless a larger one is clearly better."""
    choice = "A"
    for s in ("B", "C"):
        if f1.get(s) is not None and f1[s] - f1[choice] >= margin - EPS:
            choice = s
    return choice


# ---------------------------------------------------------------- part 1

def run_part1(make_bundle, y, fold_of, cfg, jobs=1, cache=CACHE, out=OUT, split=None, settings=None,
              budget_s=STOP_AFTER_S, n_boot=N_BOOT, log=print) -> dict:
    """Round 3's admission test, then the choice among A, B and C; writes metrics.json and a points table per set."""
    run = lambda name, concepts: cv_run(name, concepts, make_bundle, cfg, fold_of, jobs, cache, settings, budget_s, log)
    base, cand = K.concept_set("B"), {c.key: c for c in K.ROUND3}
    recs = {"B": run("B", base)}
    for key, c in cand.items():
        recs[f"B+{key}"] = run(f"B+{key}", base + [c])
    f1 = lambda name: recs[name]["end"]["macro_f1"]
    alone = {key: f1(f"B+{key}") for key in cand}
    passed = passing(f1("B"), alone)
    both = None
    if len(passed) == 2:
        both = "B+" + "+".join(passed)
        recs[both] = run(both, base + [cand[k] for k in passed])
    admitted = admit(f1("B"), alone, f1(both) if both else None)
    recs["A"] = run("A", K.concept_set("A"))
    sets = {"A": K.concept_set("A"), "B": base}
    run_of = {"A": "A", "B": "B"}
    if admitted:
        sets["C"], run_of["C"] = base + [cand[k] for k in admitted], "B+" + "+".join(admitted)
    choice = choose_set({s: f1(run_of[s]) for s in sets})

    with ThreadPoolExecutor(max_workers=max(1, min(jobs, len(sets)))) as pool:
        futures = {s: pool.submit(final_card, s, sets[s], recs[run_of[s]]["setting"], make_bundle, cfg, cache, log)
                   for s in sets}
        cards = {s: futures[s].result() for s in sets}

    diffs = [("B", "A")] + [(f"B+{k}", "B") for k in cand]
    if both:
        diffs += [(both, "B"), (both, f"B+{passed[0]}")]
    if admitted:
        diffs.append((run_of["C"], "A"))
    models = {n: (np.array(r["oof_end"]), np.array(r["oof_end"]) >= r["threshold_end"],
                  np.array(r["oof_after_5"]), np.array(r["oof_after_5"]) >= r["threshold_5"]) for n, r in recs.items()}
    _, boot = E.paired_bootstrap(np.asarray(y), models, diffs, n_boot=n_boot)

    split = U.agreed_split() if split is None else split
    vague = {c for c, (_, side) in split.items() if side == "vague"}
    reliability = {}
    for s, concepts in sets.items():
        keys = [c.key for c in K.asked(concepts)]
        used = sorted({r["concept"] for r in cards[s]["points"] if r["concept"]})
        reliability[s] = {"vague": sorted(k for k in keys if k in vague), "card_concepts": used,
                          "card_vague": sorted(c for c in used if c in vague)}

    keep = ("concepts", "setting", "auroc_by_setting", "threshold_end", "threshold_5", "end", "after_5", "alarm",
            "abstain", "riskslim_fits", "wall_s")
    report = {
        "date": date.today().isoformat(), "split": "training conversations only (shared 5-fold split)",
        "setup": {"run": "p1_opus", "config": asdict(cfg), "labels": "final Opus labels, to learn from and to predict with",
                  "settings": settings or list(KS), "margin": PART1_MARGIN, "jobs": jobs, "n_boot": n_boot},
        "runs": {n: {k: r[k] for k in keep if k in r} for n, r in recs.items()},
        "round3": {"base_macro_f1": f1("B"),
                   "candidates": {k: {"macro_f1": alone[k], "gain": alone[k] - f1("B")} for k in cand},
                   "passing": passed,
                   "both": None if not both else {"run": both, "macro_f1": f1(both), "gain_over_first": f1(both) - alone[passed[0]]},
                   "admitted": admitted},
        "choice": {"macro_f1": {s: f1(run_of[s]) for s in sets}, "c_equals_b": not admitted, "chosen": choice},
        "bootstrap": boot, "reliability": reliability, "final_cards": cards,
        "cross_validation_hours": round(spent_s(cache) / 3600, 2)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(to_jsonable(report), indent=1) + "\n")
    for s, card in cards.items():
        with open(out / f"points_{s}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["feature", "concept", "points"])
            w.writerows([r["feature"], r["concept"] or "", r["points"]] for r in card["points"])
    log(f"round 3 admitted {admitted or 'nothing'}; chosen set {choice}")
    return report


def time_wave(make_bundle, cfg, fold_of, jobs, size=max(KS), log=print) -> dict:
    """One wave of solves on set B at the largest size (folds 0..jobs-1, side by side), and part 1's projected time:
    4 runs expected (B, two candidates, A) or 5 if both candidates pass, 15 fits each, plus 3 final cards."""
    b = make_bundle(K.concept_set("B"))
    y = np.asarray(b.y)
    folds = fold_positions(b.conv_ids, fold_of)
    X_all, info_all = E.end_table(b.T, b.is_sender, b.concepts)

    def fit(f):
        tr = folds[f][0]
        sel = E.fold_features(X_all, info_all, y, tr, cfg)
        t0 = time.time()
        m = E.fit_model(X_all[np.ix_(tr, sel)], y[tr], [info_all[j] for j in sel], cfg, size, b.concepts)
        return {"fold": f, "wall_s": round(time.time() - t0, 1), "features_offered": len(sel),
                "certificate": m.get("certificate")}

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        fits = list(pool.map(fit, range(min(jobs, len(folds)))))
    wave = time.time() - t0
    per_run = len(KS) * N_FOLDS
    proj = lambda n_runs: round(math.ceil((n_runs * per_run + 3) / jobs) * wave / 3600, 2)
    out = {"size": size, "jobs": jobs, "fits": fits, "wave_s": round(wave, 1),
           "projected_h": {"4_runs": proj(4), "5_runs": proj(5)}, "stop_after_h": STOP_AFTER_S / 3600}
    log(f"one wave of {len(fits)} solves: {wave / 60:.1f} min; projected {out['projected_h']} h")
    return out


def main(argv=None):
    from pipeline.data import folds, load_train
    from pipeline.run_cv import bundle_for

    ap = argparse.ArgumentParser(description="Part 1: round 3's admission test and the choice among A, B and C.")
    ap.add_argument("step", choices=["time", "run"])
    ap.add_argument("--jobs", type=int, default=4, help="RiskSLIM solves side by side (one core each)")
    a = ap.parse_args(argv)
    cfg = get_run("p1_opus")
    conv, msgs = load_train()
    fold_of = folds(conv)
    make_bundle = lambda concepts: bundle_for(cfg, conv, msgs, concepts)
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)
    if a.step == "time":
        out = time_wave(make_bundle, cfg, fold_of, a.jobs, log=log)
        print(json.dumps(to_jsonable(out), indent=1))
        if out["projected_h"]["5_runs"] > STOP_AFTER_S / 3600:
            raise SystemExit("projected past the ~3 h stop: report it and propose FasterRisk as the fallback")
        return
    try:
        rep = run_part1(make_bundle, conv.label.to_numpy(), fold_of, cfg, jobs=a.jobs, log=log)
    except Stop as e:
        raise SystemExit(f"stopped: {e}")
    print(json.dumps(to_jsonable({"round3": rep["round3"], "choice": rep["choice"],
                                  "hours": rep["cross_validation_hours"]}), indent=1))


if __name__ == "__main__":
    main()
