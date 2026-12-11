"""Cross-validation on the shared folds, metrics and paired bootstrap.

Plain 5-fold cross-validation, not nested: for each card size, the card is fit on four folds and scores
the fifth; the size is chosen by out-of-fold AUROC at the end of the conversation and the threshold by
out-of-fold macro F1, as in the earlier pilots. Training numbers are therefore a little optimistic; the test score
is the clean one. The card learns from `cfg.train_labels` and scores the held-out fold from the reader's
probabilities (propagated, or cut at HARD_CUT), so the size and threshold are tuned on reader-based scores.
"""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from pipeline.metrics import ece
from pipeline.card import C_GRID
from pipeline.metrics import choose_threshold, macro_f1, malicious_f1
from pipeline.metrics import table_and_diffs
from pipeline import card as CARD
from pipeline import decision as DEC
from pipeline import memory
from pipeline import uncertainty as U
from pipeline.config import INTERCEPT_RANGE, KS, N_BOOT, PREFIX, RISKSLIM_TIME_LIMIT_S, RunConfig, check_wired
from pipeline.data import fold_positions


@dataclass
class Bundle:
    """The training conversations as arrays: labels, roles, the reader's P and the true labels T
    (both (n, C) per conversation, columns = the asked concepts of `concepts`, in order)."""
    conv_ids: np.ndarray
    y: np.ndarray
    is_sender: list
    P: list
    concepts: list
    T: list | None = None
    meta: dict = field(default_factory=dict)


def metrics(y, score, thr) -> dict:
    y, s = np.asarray(y), np.asarray(score, float)
    pred = s >= thr
    both = len(np.unique(y)) > 1
    return {"macro_f1": macro_f1(y, pred), "malicious_f1": malicious_f1(y, pred),
            "auroc": float(roc_auc_score(y, s)) if both else float("nan"),
            "brier": float(np.mean((s - y) ** 2)), "ece": float(ece(y, s)), "flag_rate": float(pred.mean())}


def paired_bootstrap(y, models: dict, diffs, n_boot=N_BOOT) -> dict:
    """models: {name: (score, pred)}; diffs: [(a, b)]. The paired bootstrap of pipeline.metrics (seed 0)."""
    return table_and_diffs(np.asarray(y), models, diffs, n_boot=n_boot)


def end_table(F_list, is_sender_list, concepts):
    """End-of-conversation features of yes/no labels: (X (n_conv, n_features), [Feature])."""
    rows, info = [], None
    for F, s in zip(F_list, is_sender_list):
        X, info = memory.features(F, s, concepts)
        rows.append(X[0, -1])
    return np.array(rows), info


def settings_for(cfg: RunConfig):
    return list(C_GRID) if cfg.solver in ("lr", "rounded_lr") else list(KS)


def fit_model(X, y, info, cfg: RunConfig, setting, concepts, time_limit=RISKSLIM_TIME_LIMIT_S) -> dict:
    """Fit the card (or LR reference) on end-of-conversation features; returns names, a risk function
    over full feature tensors, and the card / certificate. time_limit: RiskSLIM's, per solve."""
    names = [f.name for f in info]
    lb, ub = memory.bounds(info, concepts, signs=cfg.signs)
    out = {"names": names, "certificate": None, "card": None}
    if cfg.solver == "fasterrisk":
        out["card"] = CARD.fit_fasterrisk(X, y, names, setting, lb, ub)
    elif cfg.solver == "riskslim":
        short, mult, _ = CARD.shortlist(X, y, names, setting, lb, ub)
        pos = [names.index(f) for f in short]
        groups = memory.groups([info[i] for i in pos]) if cfg.one_per_concept else []
        card, cert = CARD.fit_riskslim(X[:, pos], y, short, setting, [lb[i] for i in pos], [ub[i] for i in pos],
                                       mult, groups, time_limit=time_limit)
        full = np.zeros(len(names))
        full[pos] = card.points
        out["card"] = CARD.Card(names, full, card.intercept, card.multiplier, meta=card.meta)
        out["certificate"] = cert
    elif cfg.solver == "lr":
        out["lr"] = CARD.fit_lr(X, y, setting)
    else:
        out["card"] = CARD.fit_rounded_lr(X, y, names, setting).card
    return out


def train_flags(bundle: Bundle, cfg: RunConfig) -> list:
    """The labels a run's card learns from: the true (Opus) labels, or the reader's yes/no (part 3 run 2)."""
    flags = bundle.T if cfg.train_labels == "opus" else [U.hard(P) for P in bundle.P]
    if flags is None:
        raise ValueError("this run learns from true labels, and the bundle has none")
    return flags


def fit_key(X, y, info, cfg: RunConfig, setting, concepts, time_limit=RISKSLIM_TIME_LIMIT_S) -> str:
    """A hash of everything a card fit depends on: the rows, labels, features, bounds and groups, the solver
    settings, the size and RiskSLIM's time limit and intercept range (not the reader or how it predicts)."""
    lb, ub = memory.bounds(info, concepts, signs=cfg.signs)
    spec = {"X": hashlib.sha256(np.ascontiguousarray(X, dtype=np.int8).tobytes()).hexdigest(), "shape": list(np.shape(X)),
            "y": hashlib.sha256(np.ascontiguousarray(y, dtype=np.int64).tobytes()).hexdigest(),
            "features": [[f.name, f.concept, f.kind] for f in info], "lb": lb, "ub": ub,
            "groups": memory.groups(info) if cfg.one_per_concept else [], "solver": cfg.solver,
            "setting": setting, "time_limit": time_limit, "intercept_range": list(INTERCEPT_RANGE)}
    return hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()[:24]


def cached_fit(cache_dir, X, y, info, cfg: RunConfig, setting, concepts, time_limit=RISKSLIM_TIME_LIMIT_S) -> dict:
    """fit_model, cached on disk by fit_key, so runs with the same training share one card (a time-limited
    RiskSLIM solve is never repeated, so it cannot end differently). Logistic regression is never cached."""
    if cfg.solver == "lr":
        return fit_model(X, y, info, cfg, setting, concepts)
    path = Path(cache_dir) / f"{fit_key(X, y, info, cfg, setting, concepts, time_limit)}.json"
    if path.exists():
        rec = json.loads(path.read_text())
        card = CARD.Card(rec["names"], np.array(rec["points"], float), rec["intercept"], rec["multiplier"], meta=rec["meta"])
        return {"names": rec["names"], "card": card, "certificate": rec["certificate"]}
    model = fit_model(X, y, info, cfg, setting, concepts, time_limit)
    card = model["card"]
    rec = {"names": model["names"], "points": [float(p) for p in card.points], "intercept": float(card.intercept),
           "multiplier": float(card.multiplier), "meta": card.meta, "certificate": model["certificate"]}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    tmp.replace(path)
    return model


def risk_function(model: dict):
    """risk_of(X, info) -> (D, n) for the feature tensors of memory.features."""
    def risk_of(X, info):
        pos = [[f.name for f in info].index(nm) for nm in model["names"]]
        Z = np.asarray(X, float)[..., pos]
        if model.get("lr") is not None:
            return model["lr"](Z.reshape(-1, len(pos))).reshape(Z.shape[:-1])
        card = model["card"]
        return 1.0 / (1.0 + np.exp(-(card.intercept + Z @ card.points) / card.multiplier))
    return risk_of


def running_risk(P, is_sender, concepts, model, cfg: RunConfig, conv_id) -> np.ndarray:
    risk_of = risk_function(model)
    if cfg.predict == "hard":
        return U.predict_hard(P, is_sender, concepts, risk_of)
    mean, _ = U.propagate(P, is_sender, concepts, risk_of, cfg.n_draws, U.rng_for(conv_id, cfg.seed))
    return mean


def fold_features(X_all, info_all, y, tr, cfg: RunConfig) -> list:
    """The feature columns a fold's card may use: the run's memory features that fire in 1-99% of its training
    conversations (two-lane memory decides rarity on the fold's benign training conversations)."""
    rare = set()
    if cfg.memory == "two_lane":
        ever = {i.concept: j for j, i in enumerate(info_all) if i.kind == "sofar"}
        rare = memory.rare_concepts(X_all[np.ix_(tr, list(ever.values()))], list(ever), y[tr] == 0)
    sel = memory.select(info_all, cfg.memory, rare)
    return [j for j, keep in zip(sel, memory.keep_firing(X_all[np.ix_(tr, sel)])) if keep]


def cv(bundle: Bundle, cfg: RunConfig, fold_of: dict, settings=None, jobs: int = 1, fit_cache=None) -> dict:
    """Out-of-fold running risks for each setting, the chosen setting and thresholds, and the metrics.
    jobs > 1 fits the (setting, fold) cards in a thread pool: a RiskSLIM solve is a one-core subprocess, so they
    run side by side; the cards are collected by (setting, fold), so the result equals a serial run. fit_cache
    (a folder) reuses any card already fitted on exactly the same training inputs (cached_fit)."""
    check_wired(cfg)
    y, n_conv = np.asarray(bundle.y), len(bundle.y)
    folds = fold_positions(bundle.conv_ids, fold_of)
    X_all, info_all = end_table(train_flags(bundle, cfg), bundle.is_sender, bundle.concepts)
    sels = [fold_features(X_all, info_all, y, tr, cfg) for tr, _ in folds]
    settings = list(settings or settings_for(cfg))
    keys = [(v, f) for v in settings for f in range(len(folds))]

    def fit(key):
        v, f = key
        tr, sel = folds[f][0], sels[f]
        args = (X_all[np.ix_(tr, sel)], y[tr], [info_all[j] for j in sel], cfg, v, bundle.concepts)
        return fit_model(*args) if fit_cache is None else cached_fit(fit_cache, *args)

    if jobs > 1:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            futures = {key: pool.submit(fit, key) for key in keys}
            models = {key: futures[key].result() for key in keys}
    else:
        models = {key: fit(key) for key in keys}
    by_setting = {}
    for v in settings:
        running = [None] * n_conv
        for f, (tr, te) in enumerate(folds):
            for i in te:
                running[i] = running_risk(bundle.P[i], bundle.is_sender[i], bundle.concepts, models[(v, f)], cfg,
                                          bundle.conv_ids[i])
        end = np.array([r[-1] for r in running])
        by_setting[v] = {"running": running, "auroc": float(roc_auc_score(y, end))}
    best = max(by_setting, key=lambda v: by_setting[v]["auroc"])       # ties: the earlier setting
    running = by_setting[best]["running"]
    end = np.array([r[-1] for r in running])
    after5 = np.array([r[min(len(r), PREFIX) - 1] for r in running])
    t_end, t_5 = choose_threshold(y, end), choose_threshold(y, after5)
    r_star = np.array([r.max() for r in running])
    flag_at = np.array([DEC.first_flag(r, t_end, cfg.alarm) for r in running])
    out = {"setting": best, "auroc_by_setting": {str(v): d["auroc"] for v, d in by_setting.items()},
           "threshold_end": t_end, "threshold_5": t_5,
           "end": metrics(y, end, t_end), "after_5": metrics(y, after5, t_5),
           "alarm": {"rule": cfg.alarm, "flagged_share_malicious": float((flag_at[y == 1] >= 0).mean()),
                     "flagged_share_benign": float((flag_at[y == 0] >= 0).mean()),
                     "median_first_flag_malicious": float(np.median(flag_at[(y == 1) & (flag_at >= 0)] + 1))
                     if ((y == 1) & (flag_at >= 0)).any() else float("nan")},
           "oof": {"end": end, "after_5": after5, "r_star": r_star, "running": running, "flag_at": flag_at},
           "models": {f: models[(best, f)] for f in range(len(folds))}}
    certs = [m["certificate"] for m in models.values() if m.get("certificate")]
    if certs:   # every RiskSLIM fit of every setting and fold, so non-binding size limits can be reported
        out["riskslim_fits"] = {"fits": len(certs),
                                "size_limit_not_binding": sum(not c["size_limit_binds"] for c in certs),
                                "intercept_at_range_end": sum(bool(c["intercept_binds"]) for c in certs),
                                "max_gap": max(c["gap"] for c in certs)}
    if cfg.abstain:
        w = DEC.band_for_share(r_star, t_end)
        out["abstain"] = {"width": w, "deferred_share": float(DEC.unsure(r_star, t_end, w).mean())}
    return out


def dilution(bundle: Bundle, cfg: RunConfig, fold_of: dict, result: dict, ks=(1, 2, 3, 4, 5)) -> dict:
    """Out-of-fold dilution test: k quiet messages after every flagged message except the last; the share
    of malicious conversations still flagged (first crossing of the end threshold) with each fold's card."""
    y = np.asarray(bundle.y)
    fold_of_pos = {i: f for f, (_, te) in enumerate(fold_positions(bundle.conv_ids, fold_of)) for i in te}
    t = result["threshold_end"]
    out = {}
    for k in (0,) + tuple(ks):
        flagged = []
        for i in np.flatnonzero(y == 1):
            s, P, _ = memory.insert_quiet(bundle.is_sender[i], bundle.P[i], k)
            r = running_risk(P, s, bundle.concepts, result["models"][fold_of_pos[i]], cfg, bundle.conv_ids[i])
            flagged.append(DEC.first_flag(r, t, cfg.alarm) >= 0)
        out[k] = float(np.mean(flagged))
    return out
