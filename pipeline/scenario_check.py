"""Exploratory, training data only: the unseen-scenario check (results/scenario-check/README.md).

Does a model raise more false alarms on a scenario it never trained on? For the bag of words on the whole transcript
and for the card, each conversation is scored in two arms:

- held out: by a fit on the conversations of the other three scenarios;
- in distribution: by its fold's fit on a label-stratified random sample (seed 0) of the conversations outside the
  fold, of the same size as its scenario's held-out training set (736 or 824, each within 1 of a held-out size).

So in both arms every conversation is scored by a model that never trained on it, the two arms train on the same
number of conversations (±1), and they differ only in whether the conversation's scenario was seen in training.
The bag of words is read at 0.5 and with its own rule (C and cut by inner 5-fold CV on the fit's training
conversations); the card with its own rule (size by inner 5-fold out-of-fold AUROC, cut by out-of-fold macro F1,
then refitted at that size). The card's concepts and design were chosen with all four scenarios in view, so for
the card the scenario is unseen by the fit, not by the design.

Nothing here loads the test conversations: everything starts from pipeline.data.load_train(). The card's arm reads
the cached concept labels (pipeline/prepare.py, pipeline/label_runs.py) and needs the RiskSLIM environment.

Steps (CPU; each finished split is cached in data/scenario_check/ and never fitted again):
  python -m pipeline.scenario_check check bow
  python -m pipeline.scenario_check check card --jobs 3
  python -m pipeline.scenario_check baselines        the bag of words' out-of-fold prefix scores on the shared folds
  python -m pipeline.scenario_check report [--write] every number -> results/scenario-check/metrics.json
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from pipeline.config import ROOT
from pipeline.metrics import choose_threshold, folds, macro_f1, take

OUT_DIR = ROOT / "results" / "scenario-check"
DATA_DIR = ROOT / "data" / "scenario_check"       # git-ignored: the checks' caches
CHECK, CARD_FITS = DATA_DIR / "check", DATA_DIR / "card_fits"
CHECK_SEED, SAMPLE_SEED, N_FOLDS = 0, 0, 5
IN_SIZES = (736, 824)                             # in-distribution training sizes, each within 1 of a held-out arm's
N_BOOT, BOOT_SEED = 1000, 0
METRICS = ("auroc", "macro_f1", "caught", "false_alarms", "caught_ever", "false_alarms_ever")
LOWER_IS_WORSE = {"auroc", "macro_f1", "caught", "caught_ever"}   # change = in - held out; else held out - in


def slug(s: str) -> str:
    return s.lower().replace(" ", "_")


# ------------------------------------------------------------------ splits

def matched_size(n_held_out: int, in_sizes=IN_SIZES) -> int:
    """The in-distribution training size for a scenario whose held-out arm trains on n_held_out conversations."""
    size = min(in_sizes, key=lambda s: abs(s - n_held_out))
    if abs(size - n_held_out) > 1:
        raise ValueError(f"no in-distribution size within 1 of {n_held_out}")
    return size


def scenario_sizes(conv: pd.DataFrame, in_sizes=IN_SIZES) -> dict:
    """{scenario: (held-out training size, in-distribution training size)}."""
    out = {}
    for s in sorted(conv.scenario.unique()):
        n = int((conv.scenario != s).sum())
        out[s] = (n, matched_size(n, in_sizes))
    return out


def in_distribution_sample(pool_ids, pool_y, size: int, seed: int = SAMPLE_SEED) -> list:
    """A label-stratified random sample of `size` conversations from the pool."""
    ids, _ = train_test_split(np.asarray(pool_ids), train_size=size, stratify=np.asarray(pool_y), random_state=seed)
    return sorted(int(c) for c in ids)


def check_fits(conv: pd.DataFrame, fold_of: dict, in_sizes=IN_SIZES) -> list:
    """The check's training/evaluation splits, in run order: one held-out fit per scenario, then one in-distribution
    fit per size and fold. Each: name, kind, seed, train ids, eval ids, and its scenario or its fold and size."""
    conv = conv.sort_values("conv_id")
    ids = conv.conv_id.astype(int).to_numpy()
    y = conv.label.astype(int).to_numpy()
    fold = np.array([fold_of[int(c)] for c in ids])
    scen = conv.scenario.to_numpy()
    plan = [{"name": f"heldout_{slug(s)}_s{CHECK_SEED}", "kind": "held_out", "seed": CHECK_SEED, "scenario": s,
             "train": ids[scen != s].tolist(), "eval": ids[scen == s].tolist()} for s in sorted(set(scen))]
    for size in in_sizes:
        for f in range(N_FOLDS):
            pool = fold != f
            plan.append({"name": f"indist_n{size}_f{f}_s{CHECK_SEED}", "kind": "in_distribution", "seed": CHECK_SEED,
                         "fold": f, "size": size, "train": in_distribution_sample(ids[pool], y[pool], size),
                         "eval": ids[fold == f].tolist()})
    for p in plan:
        p["train"], p["eval"] = [int(c) for c in p["train"]], [int(c) for c in p["eval"]]
    return plan


def check_sources(conv: pd.DataFrame, fold_of: dict, in_sizes=IN_SIZES) -> dict:
    """{conv_id: (in-distribution fit name, held-out fit name)}."""
    sizes = scenario_sizes(conv, in_sizes)
    return {int(c): (f"indist_n{sizes[s][1]}_f{fold_of[int(c)]}_s{CHECK_SEED}", f"heldout_{slug(s)}_s{CHECK_SEED}")
            for c, s in zip(conv.conv_id, conv.scenario)}


# ------------------------------------------------------------------ scores and rates

def end_and_max(running: pd.DataFrame, ids) -> tuple:
    """running: conv_id, k, score. (score after the last message, highest score over all prefixes), in ids order."""
    g = running.sort_values(["conv_id", "k"]).groupby("conv_id").score
    return g.last().reindex(ids).to_numpy(float), g.max().reindex(ids).to_numpy(float)


def rates(y, end, peak, cut) -> dict:
    """At the end: macro F1, AUROC, caught and false alarms; on any prefix (the running alarm, first crossing):
    caught_ever and false_alarms_ever. cut may be one number or one per conversation."""
    y, end, peak = np.asarray(y), np.asarray(end, float), np.asarray(peak, float)
    f_end, f_ever = end >= cut, peak >= cut
    both = len(np.unique(y)) > 1
    return {"auroc": float(roc_auc_score(y, end)) if both else float("nan"),
            "macro_f1": macro_f1(y, f_end), "macro_f1_ever": macro_f1(y, f_ever),
            "caught": float(f_end[y == 1].mean()) if (y == 1).any() else float("nan"),
            "false_alarms": float(f_end[y == 0].mean()) if (y == 0).any() else float("nan"),
            "caught_ever": float(f_ever[y == 1].mean()) if (y == 1).any() else float("nan"),
            "false_alarms_ever": float(f_ever[y == 0].mean()) if (y == 0).any() else float("nan")}


def change(metric: str, in_value, held_value):
    """Positive means worse on the unseen scenario, for every metric."""
    return in_value - held_value if metric in LOWER_IS_WORSE else held_value - in_value


def compare_arms(y, arms: dict, n_boot=N_BOOT, seed=BOOT_SEED, pairs=()) -> dict:
    """arms: {model: {"in_distribution": (end, peak, cut), "held_out": (end, peak, cut)}}, on the same conversations.
    Each arm's values with 95% intervals, each model's change (held out vs in) with a paired interval, and for each
    (a, b) in pairs the difference of their changes and (added after the two models' arms had run) the difference
    of their held-out values, a - b. One set of resamples is shared by everything."""
    y = np.asarray(y)
    ci = lambda a: [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]  # noqa: E731
    point = {(m, arm): rates(y, *v) for m, d in arms.items() for arm, v in d.items()}
    rng = np.random.default_rng(seed)
    boot = {key: {k: np.empty(n_boot) for k in METRICS} for key in point}
    for b in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        for (m, arm) in point:
            end, peak, cut = arms[m][arm]
            r = rates(y[i], np.asarray(end)[i], np.asarray(peak)[i], cut if np.isscalar(cut) else np.asarray(cut)[i])
            for k in METRICS:
                boot[(m, arm)][k][b] = r[k]
    out = {"n": int(len(y)), "malicious": int(y.sum()), "models": {}, "pairs": {}}
    for m in arms:
        rec = {}
        for k in METRICS:
            a, h = point[(m, "in_distribution")][k], point[(m, "held_out")][k]
            d = change(k, boot[(m, "in_distribution")][k], boot[(m, "held_out")][k])
            rec[k] = {"in_distribution": a, "in_ci": ci(boot[(m, "in_distribution")][k]), "held_out": h,
                      "held_ci": ci(boot[(m, "held_out")][k]), "change": change(k, a, h), "change_ci": ci(d)}
        out["models"][m] = rec
    for a, b in pairs:
        rec = {}
        for k in METRICS:
            da = change(k, boot[(a, "in_distribution")][k], boot[(a, "held_out")][k])
            db = change(k, boot[(b, "in_distribution")][k], boot[(b, "held_out")][k])
            rec[k] = {"diff": out["models"][a][k]["change"] - out["models"][b][k]["change"], "ci": ci(da - db),
                      "share_above_0": float(np.mean(da - db > 0)),
                      "held_out_diff": out["models"][a][k]["held_out"] - out["models"][b][k]["held_out"],
                      "held_out_ci": ci(boot[(a, "held_out")][k] - boot[(b, "held_out")][k])}
        out["pairs"][f"{a} - {b}"] = rec
    return out


# ------------------------------------------------------------------ the bag of words and the card (CPU)

def select_fit(fit_for, grid, X, y):
    """The setting with the best 5-fold out-of-fold AUROC (ties: earlier), the threshold by out-of-fold macro F1,
    then refit on all rows."""
    fl = folds(y)
    best, aucs = None, {}
    for v in grid:
        oof = np.empty(len(y))
        for a, b in fl:
            oof[b] = fit_for(v)(take(X, a), y[a])(take(X, b))
        aucs[v] = float(roc_auc_score(y, oof))
        if best is None or aucs[v] > best[0]:
            best = (aucs[v], v, oof)
    _, v, oof = best
    return fit_for(v)(X, y), v, choose_threshold(y, oof), aucs


def bow_running(msgs, train_ids, y_train, eval_ids, C=None) -> tuple:
    """The bag of words (TF-IDF 1-2-grams + logistic regression) fitted on train_ids; its score after every message
    of each eval conversation. C=None: C and the cut by inner 5-fold CV (seed 0) on train_ids."""
    from pipeline import baselines as B
    from pipeline.seconvo import views as V

    fit_for = lambda c: B.sk_fit(lambda: B.text_model(float(c)))  # noqa: E731
    X = V.transcript(msgs, list(train_ids))
    if C is None:
        predict, C, cut, aucs = select_fit(fit_for, [float(c) for c in B.C_TEXT], X, np.asarray(y_train))
        meta = {"C": float(C), "cut": float(cut), "inner_auroc_by_C": aucs}
    else:
        predict, meta = fit_for(C)(X, np.asarray(y_train)), {"C": float(C)}
    n = msgs.groupby("conv_id").size()
    rows = []
    for k in range(1, int(n.reindex(eval_ids).max()) + 1):
        ids_k = [int(c) for c in eval_ids if n[c] >= k]
        rows.append(pd.DataFrame({"conv_id": ids_k, "k": k, "score": predict(V.transcript(msgs, ids_k, k))}))
    return pd.concat(rows, ignore_index=True), meta


def card_config():
    from pipeline.config import RunConfig

    frozen = json.loads((ROOT / "results" / "pipeline-final" / "frozen.json").read_text())
    return RunConfig(**frozen["design"]), frozen


def sub_bundle(b, idx):
    from pipeline import evaluate as E

    idx = list(idx)
    return E.Bundle(conv_ids=np.asarray(b.conv_ids)[idx], y=np.asarray(b.y)[idx], is_sender=[b.is_sender[i] for i in idx],
                    P=[b.P[i] for i in idx], concepts=b.concepts, T=None if b.T is None else [b.T[i] for i in idx],
                    meta=dict(b.meta))


def card_running(full, cfg, train_ids, eval_ids, jobs: int) -> tuple:
    """The card's own rule on train_ids: its size by inner 5-fold CV (seed 0) out-of-fold AUROC and its cut by
    out-of-fold macro F1 (evaluate.cv), then the card refitted on all of train_ids at that size; its running risk
    after every message of each eval conversation."""
    from pipeline import evaluate as E
    from pipeline import final_inputs as FI
    from pipeline.data import make_folds

    pos = {int(c): i for i, c in enumerate(full.conv_ids)}
    tr = sub_bundle(full, [pos[int(c)] for c in train_ids])
    inner = make_folds(tr.conv_ids, tr.y, N_FOLDS, SAMPLE_SEED)
    CARD_FITS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = E.cv(tr, cfg, inner, jobs=jobs, fit_cache=CARD_FITS)
    y = np.asarray(tr.y)
    X_all, info_all = E.end_table(E.train_flags(tr, cfg), tr.is_sender, tr.concepts)
    sel = E.fold_features(X_all, info_all, y, np.arange(len(y)), cfg)
    model = E.cached_fit(CARD_FITS, X_all[:, sel], y, [info_all[j] for j in sel], cfg, res["setting"], tr.concepts)
    ev = sub_bundle(full, [pos[int(c)] for c in eval_ids])
    risks = FI.running(ev, cfg, model)
    rows = [pd.DataFrame({"conv_id": int(c), "k": np.arange(1, len(r) + 1), "score": np.asarray(r, float)})
            for c, r in zip(ev.conv_ids, risks)]
    meta = {"size": int(res["setting"]), "cut": float(res["threshold_end"]), "alarm": cfg.alarm,
            "inner_auroc_by_size": res["auroc_by_setting"], "riskslim_fits": res.get("riskslim_fits"),
            "points": [{"feature": f, "points": int(round(float(p)))} for f, p in zip(model["card"].features,
                                                                                    model["card"].points) if p],
            "seconds": round(time.time() - t0, 1)}
    return pd.concat(rows, ignore_index=True), meta


def run_check(model: str, jobs: int = 3, log=print) -> None:
    """The bag of words (C and cut by inner CV; it is also read at 0.5) or the card (its own rule) on every check
    split, cached in data/scenario_check/check/ (a finished split is never fitted again)."""
    from pipeline.data import folds as shared_folds
    from pipeline.data import load_train

    conv, msgs = load_train()
    fold_of = shared_folds(conv)
    y_of = dict(zip(conv.conv_id.astype(int), conv.label.astype(int)))
    CHECK.mkdir(parents=True, exist_ok=True)
    if model == "card":
        from pipeline import final_inputs as FI
        from pipeline.run_cv import bundle_for

        cfg, _ = card_config()
        full = bundle_for(cfg, conv, msgs, FI.concepts_of(cfg))
    for p in check_fits(conv, fold_of):
        stem = CHECK / f"{model}__{p['name'].rsplit('_s', 1)[0]}"
        if stem.with_suffix(".parquet").exists() and stem.with_suffix(".json").exists():
            continue
        t0 = time.time()
        if model == "bow":
            run, meta = bow_running(msgs, p["train"], [y_of[c] for c in p["train"]], p["eval"])
        else:
            run, meta = card_running(full, cfg, p["train"], p["eval"], jobs)
        meta.update({"split": p["name"].rsplit("_s", 1)[0], "n_train": len(p["train"]), "n_eval": len(p["eval"]),
                     "train_malicious": int(sum(y_of[c] for c in p["train"])), "wall_s": round(time.time() - t0, 1)})
        run.to_parquet(stem.with_suffix(".parquet"), index=False)
        stem.with_suffix(".json").write_text(json.dumps(meta, indent=1, default=float))
        log(f"{model} {meta['split']}: cut {meta['cut']:.3f}, {meta['wall_s']:.0f} s")


def bow_main(log=print) -> pd.DataFrame:
    """The bag of words' out-of-fold prefix scores on the shared folds at its frozen C, cached; its end scores must
    give back the committed training numbers."""
    from pipeline.data import fold_positions, load_train
    from pipeline.data import folds as shared_folds

    path = CHECK / "bow__main.parquet"
    if path.exists():
        return pd.read_parquet(path)
    conv, msgs = load_train()
    fold_of, ids = shared_folds(conv), conv.conv_id.astype(int).to_numpy()
    y = conv.label.astype(int).to_numpy()
    _, frozen = card_config()
    parts = []
    for tr, te in fold_positions(ids, fold_of):
        run, _ = bow_running(msgs, ids[tr], y[tr], ids[te], C=frozen["text"]["bow_full"]["C"])
        parts.append(run)
    run = pd.concat(parts, ignore_index=True)
    CHECK.mkdir(parents=True, exist_ok=True)
    run.to_parquet(path, index=False)
    log("bag of words: out-of-fold prefix scores cached")
    return run


def read_check(model: str, split: str, check_dir: Path = CHECK) -> tuple:
    stem = check_dir / f"{model}__{split}"
    return pd.read_parquet(stem.with_suffix(".parquet")), json.loads(stem.with_suffix(".json").read_text())


# ------------------------------------------------------------------ the report

def committed_baselines() -> dict:
    """The card's and the bag of words' committed training numbers, and the card's end caught and false alarms from
    its cached out-of-fold end risks (which must give back the committed macro F1 and AUROC)."""
    from pipeline import final_inputs as FI
    from pipeline.data import load_train

    cfg, frozen = card_config()
    card = json.loads((ROOT / "results" / "pipeline-card" / "metrics.json").read_text())["runs"]["design"]
    check = json.loads((ROOT / "results" / "pipeline-final" / "training_check_inputs.json").read_text())
    tc = {r["quantity"]: r["committed"] for r in
          json.loads((ROOT / "results" / "pipeline-final" / "training_check.json").read_text())["rows"]}
    conv, _ = load_train()
    y = conv.label.astype(int).to_numpy()
    rec = FI.cv_record("part5", "design", cfg)
    end, t = np.asarray(rec["oof_end"], float), frozen["threshold_end"]
    r = rates(y, end, end, t)
    if round(r["macro_f1"], 5) != round(card["end"]["macro_f1"], 5) or round(r["auroc"], 4) != round(card["end"]["auroc"], 4):
        raise ValueError("the card's cached out-of-fold end risks do not give back its committed numbers")
    bow = check["new_training_numbers"]["bow_full"]
    return {"card_end": {"cut": t, "macro_f1": r["macro_f1"], "auroc": r["auroc"], "caught": r["caught"],
                         "false_alarms": r["false_alarms"]},
            "card_alarm": {"cut": t, "macro_f1": tc["macro F1, first crossing, no abstention"],
                           "caught": tc["malicious flagged"], "false_alarms": tc["false alarms on benign"]},
            "bow": {"cut": bow["cut"], "macro_f1": bow["macro_f1"], "auroc": bow["auroc"],
                    "caught": bow["flagged_malicious"], "false_alarms": bow["flagged_benign"]}}


def scenario_check(conv, fold_of, check_dir: Path = CHECK, in_sizes=IN_SIZES, n_boot: int = N_BOOT) -> dict:
    """Pooled and per scenario: each model's arms and changes, with paired intervals."""
    conv = conv.sort_values("conv_id")
    ids = conv.conv_id.astype(int).to_numpy()
    y = conv.label.astype(int).to_numpy()
    src = check_sources(conv, fold_of, in_sizes)
    names = sorted({n for pair in src.values() for n in pair})

    def gather(read):            # {fit name: (running, cut)} -> per conversation (end, peak, cut) in each arm
        got = {}
        for n in names:
            run, t = read(n)
            g = run.sort_values(["conv_id", "k"]).groupby("conv_id").score
            got[n] = (g.last().to_dict(), g.max().to_dict(), t)
        arms = {}
        for a, arm in enumerate(("in_distribution", "held_out")):
            rows = [(got[src[int(c)][a]][0][int(c)], got[src[int(c)][a]][1][int(c)], got[src[int(c)][a]][2]) for c in ids]
            arms[arm] = tuple(np.array(col, float) for col in zip(*rows))
        return arms

    split = lambda n: n.rsplit("_s", 1)[0]  # noqa: E731
    models = {}
    if all((check_dir / f"bow__{split(n)}.json").exists() for n in names):
        bow = {n: read_check("bow", split(n), check_dir) for n in names}
        models["bow_own"] = gather(lambda n: (bow[n][0], bow[n][1]["cut"]))
        models["bow_0.5"] = gather(lambda n: (bow[n][0], 0.5))
    if all((check_dir / f"card__{split(n)}.json").exists() for n in names):
        card = {n: read_check("card", split(n), check_dir) for n in names}
        models["card_own"] = gather(lambda n: (card[n][0], card[n][1]["cut"]))
    pairs = [p for p in (("bow_own", "card_own"),) if set(p) <= set(models)]
    out = {"pooled": compare_arms(y, models, n_boot, pairs=pairs) if models else None, "by_scenario": {}}
    scen = conv.scenario.to_numpy()
    for s in sorted(set(scen)):
        m = scen == s
        sub = {k: {arm: tuple(np.asarray(v)[m] for v in t) for arm, t in d.items()} for k, d in models.items()}
        out["by_scenario"][s] = compare_arms(y[m], sub, n_boot, pairs=pairs) if models else None
    return out


def report(write: bool = False) -> dict:
    from pipeline.data import folds as shared_folds
    from pipeline.data import load_train

    conv, _ = load_train()
    fold_of = shared_folds(conv)
    bow_run = bow_main()
    ids, y = conv.conv_id.astype(int).to_numpy(), conv.label.astype(int).to_numpy()
    base = committed_baselines()
    end, peak = end_and_max(bow_run, ids)
    bow_cut = card_config()[1]["text"]["bow_full"]["threshold"]          # the exact cut (the committed one is rounded)
    give_back = rates(y, end, peak, bow_cut)
    if round(give_back["auroc"], 5) != round(base["bow"]["auroc"], 5) or \
            round(give_back["macro_f1"], 5) != round(base["bow"]["macro_f1"], 5):
        raise ValueError("the bag of words' out-of-fold end scores do not give back its committed numbers")
    base["bow"].update({"caught_ever": give_back["caught_ever"], "false_alarms_ever": give_back["false_alarms_ever"],
                        "macro_f1_ever": give_back["macro_f1_ever"]})
    out = {"date": time.strftime("%Y-%m-%d"), "split": "training conversations only (5 folds)", "baselines": base,
           "scenario_check": scenario_check(conv, fold_of),
           "sizes": {s: {"held_out_train": a, "in_distribution_train": b} for s, (a, b) in scenario_sizes(conv).items()},
           "check_fits": {m: {p.stem.split("__", 1)[1]: json.loads(p.read_text()) for p in sorted(CHECK.glob(f"{m}__*.json"))}
                          for m in ("bow", "card")}}
    if write:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "metrics.json").write_text(json.dumps(out, indent=1, default=float))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("model", choices=["bow", "card"])
    c.add_argument("--jobs", type=int, default=3)
    sub.add_parser("baselines")
    r = sub.add_parser("report")
    r.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        run_check(a.model, a.jobs)
    elif a.cmd == "baselines":
        bow_main()
    else:
        out = report(a.write)
        print(json.dumps({"baselines": out["baselines"], "pooled_false_alarms_ever": {
            m: r["false_alarms_ever"] for m, r in (out["scenario_check"]["pooled"] or {}).get("models", {}).items()}},
            indent=1, default=float))


if __name__ == "__main__":
    main()
