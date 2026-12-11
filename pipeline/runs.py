"""Cached cross-validation runs and final cards, shared by the parts' drivers (part1.py, parts.py).

A run is cached as JSON under its part's cache folder (data/pipeline/..., git-ignored) with a fingerprint of its
setup and its wall time: a rerun with the same setup reuses it, a different setup is refused, and a part stops
before starting a new run once its cached runs' time passes its budget. Card fits can also be cached on their own
(evaluate.cv's fit_cache), so runs with the same training reuse the same cards.
"""

import hashlib
import json
import time
from dataclasses import asdict

import numpy as np

from pipeline import evaluate as E

EPS = 1e-9                     # a gain of exactly the margin passes despite float rounding


class Stop(Exception):
    """The time budget is spent; the cached runs are kept and the next run continues from them."""


def fingerprint(cfg, concepts, extra=None) -> str:
    spec = {"config": asdict(cfg), "concepts": [c.key for c in concepts], "extra": extra}
    return hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()[:12]


def plain(o):
    return o.item() if hasattr(o, "item") else str(o)


def spent_s(cache) -> float:
    """Wall time of every cached cross-validation run (final cards not counted: they come after the decisions)."""
    return sum(json.loads(p.read_text()).get("wall_s", 0) for p in cache.glob("cv_*.json"))


def cv_run(name, concepts, make_bundle, cfg, fold_of, jobs, cache, settings=None, budget_s=3 * 3600, log=print,
           fit_cache=None, after=None):
    """One cached cross-validation run: its metrics, chosen size, thresholds and out-of-fold scores. `after(result,
    bundle) -> dict` adds measurements that need the fold cards (e.g. the dilution test) to the cached record."""
    cache.mkdir(parents=True, exist_ok=True)
    path, fp = cache / f"cv_{name}.json", fingerprint(cfg, concepts, settings)
    if path.exists():
        rec = json.loads(path.read_text())
        if rec["fingerprint"] != fp:
            raise ValueError(f"{path} was made with another setup; move it aside deliberately")
        log(f"{name}: cached, macro F1 {rec['end']['macro_f1']:.4f}")
        return rec
    spent = spent_s(cache)
    if spent > budget_s:
        raise Stop(f"{spent / 3600:.2f} h of cross-validation so far, past the {budget_s / 3600:.1f} h stop; "
                   f"the next run would be {name}")
    log(f"{name}: start, {len(concepts)} concepts")
    t0 = time.time()
    bundle = make_bundle(concepts)
    res = E.cv(bundle, cfg, fold_of, settings=settings, jobs=jobs, fit_cache=fit_cache)
    rec = {"name": name, "fingerprint": fp, "concepts": [c.key for c in concepts], "wall_s": round(time.time() - t0, 1),
           **{k: res[k] for k in ("setting", "auroc_by_setting", "threshold_end", "threshold_5", "end", "after_5",
                                  "alarm", "abstain", "riskslim_fits") if k in res},
           "oof_end": [float(x) for x in res["oof"]["end"]], "oof_after_5": [float(x) for x in res["oof"]["after_5"]]}
    if after is not None:
        rec.update(after(res, bundle))
        rec["wall_s"] = round(time.time() - t0, 1)
    path.write_text(json.dumps(rec, default=plain))
    log(f"{name}: done in {rec['wall_s'] / 60:.1f} min, size {rec['setting']}, macro F1 {rec['end']['macro_f1']:.4f}, "
        f"AUROC {rec['end']['auroc']:.4f}")
    return rec


def final_card(name, concepts, size, make_bundle, cfg, cache, log=print, fit_cache=None) -> dict:
    """A card on all training conversations at the chosen size, with RiskSLIM's certificate (cached)."""
    path, fp = cache / f"final_{name}.json", fingerprint(cfg, concepts, {"final_size": size})
    if path.exists() and json.loads(path.read_text())["fingerprint"] == fp:
        return json.loads(path.read_text())
    b = make_bundle(concepts)
    y = np.asarray(b.y)
    X_all, info_all = E.end_table(E.train_flags(b, cfg), b.is_sender, b.concepts)
    sel = E.fold_features(X_all, info_all, y, np.arange(len(y)), cfg)
    info = [info_all[j] for j in sel]
    t0 = time.time()
    model = (E.fit_model(X_all[:, sel], y, info, cfg, size, b.concepts) if fit_cache is None
             else E.cached_fit(fit_cache, X_all[:, sel], y, info, cfg, size, b.concepts))
    card, concept_of = model["card"], {i.name: i.concept for i in info}
    rec = {"name": name, "fingerprint": fp, "size": size, "features_offered": len(sel), "wall_s": round(time.time() - t0, 1),
           "intercept": float(card.intercept), "multiplier": float(card.multiplier), "certificate": model["certificate"],
           "points": [{"feature": f, "concept": concept_of.get(f), "points": int(round(float(p)))}
                      for f, p in zip(card.features, card.points) if p != 0]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, default=plain))
    log(f"final card {name}: size {size}, {len(rec['points'])} features with points")
    return rec
