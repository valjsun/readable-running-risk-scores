"""Metrics, the decision threshold, the paired bootstrap, and how results are rounded for JSON.

- Macro F1 is sklearn's macro average (what the SEConvo paper's classification_report prints); malicious F1 is the
  F1 of class 1; AUROC comes from a continuous score.
- Decision threshold: the cut that maximises macro F1 (predict malicious when score >= cut); ties take the lowest cut.
- Paired bootstrap: resample conversations with replacement (numpy default_rng(SEED), one draw of n positions per
  resample); the same resamples for every model, so differences between models are paired. 95% intervals are the
  2.5th and 97.5th percentiles.
- Results files store floats rounded to 5 decimals (to_jsonable).
"""

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from pipeline.config import N_BOOT, SEED

N_FOLDS = 5


def folds(y, n_folds=N_FOLDS, seed=SEED):
    return list(StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def take(X, idx):
    return [X[i] for i in idx] if isinstance(X, list) else X[idx]


def macro_f1(y, pred):
    return float(f1_score(y, pred, average="macro", zero_division=0))


def malicious_f1(y, pred):
    return float(f1_score(y, pred, pos_label=1, zero_division=0))


def candidate_thresholds(score):
    u = np.unique(score)
    return np.concatenate([[u[0] - 1e-9], (u[:-1] + u[1:]) / 2, [u[-1] + 1e-9]])


def choose_threshold(y, score):
    """The cut maximising macro F1 (predict malicious when score >= cut); ties: the lowest cut."""
    cands = candidate_thresholds(np.asarray(score, float))
    f1s = [macro_f1(y, score >= t) for t in cands]
    return float(cands[int(np.argmax(f1s))])


def ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def ece(y, p, bins=10):
    """Expected calibration error with equal-width bins on [0, 1]."""
    idx = np.clip((p * bins).astype(int), 0, bins - 1)
    return float(sum((idx == b).mean() * abs(p[idx == b].mean() - y[idx == b].mean())
                     for b in range(bins) if (idx == b).any()))


def scores_at(y, score, pred):
    pred = np.asarray(pred, bool)
    return {"macro_f1": macro_f1(y, pred), "malicious_f1": malicious_f1(y, pred),
            "auroc": float(roc_auc_score(y, score)) if len(np.unique(score)) > 1 else 0.5,
            "flag_rate": float(pred.mean())}


def bootstrap_preds(y, models: dict, n_boot=N_BOOT, seed=SEED):
    """models: {name: (score_end, pred_end, score_5, pred_5)}; the same resamples for every model."""
    rng = np.random.default_rng(seed)
    n = len(y)
    keys = ("auroc_end", "macro_f1_end", "malicious_f1_end", "auroc_5msgs", "macro_f1_5msgs")
    out = {m: {k: np.empty(n_boot) for k in keys} for m in models}
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        yb = y[i]
        for m, (se, pe, sp, pp) in models.items():
            o = out[m]
            o["auroc_end"][b] = roc_auc_score(yb, se[i])
            o["macro_f1_end"][b] = macro_f1(yb, pe[i])
            o["malicious_f1_end"][b] = malicious_f1(yb, pe[i])
            o["auroc_5msgs"][b] = roc_auc_score(yb, sp[i])
            o["macro_f1_5msgs"][b] = macro_f1(yb, pp[i])
    return out


def table_and_diffs(y, models, diffs, n_boot=N_BOOT):
    """Each model's metrics with 95% intervals, and for each (a, b) in diffs the paired difference a - b."""
    boots = bootstrap_preds(y, models, n_boot)
    rows = {}
    for name, (se, pe, sp, pp) in models.items():
        e, p = scores_at(y, se, pe), scores_at(y, sp, pp)
        rows[name] = {"name": name, "macro_f1_end": e["macro_f1"], "macro_f1_end_ci": ci(boots[name]["macro_f1_end"]),
                      "malicious_f1_end": e["malicious_f1"], "malicious_f1_end_ci": ci(boots[name]["malicious_f1_end"]),
                      "auroc_end": e["auroc"], "auroc_end_ci": ci(boots[name]["auroc_end"]), "flag_rate_end": e["flag_rate"],
                      "macro_f1_5msgs": p["macro_f1"], "macro_f1_5msgs_ci": ci(boots[name]["macro_f1_5msgs"]),
                      "auroc_5msgs": p["auroc"], "auroc_5msgs_ci": ci(boots[name]["auroc_5msgs"])}
    out_d = {}
    for a, b in diffs:
        d = {}
        for met in ("macro_f1_end", "auroc_end", "macro_f1_5msgs", "auroc_5msgs"):
            x = boots[a][met] - boots[b][met]
            d[met] = {"diff": rows[a][met] - rows[b][met], "ci": ci(x), "share_above_0": float((x > 0).mean())}
        out_d[f"{a} - {b}"] = d
    return rows, out_d


def to_jsonable(o):
    """Plain JSON types, with every float rounded to 5 decimals and NaN written as null."""
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else round(float(o), 5)
    if isinstance(o, np.integer):
        return int(o)
    return o
