"""Part 5: the points card.

Design: FasterRisk fits on all offered features and gives a shortlist (the features its near-best cards
use) and a point size (the multiplier of its best card). RiskSLIM then finds the best integer card on
that shortlist at that point size, with the constraints fixed in advance: signs, points in [-5, 5],
at most k features, at most one memory version per concept, and the intercept in INTERCEPT_RANGE.
RiskSLIM runs in its own Python 3.12 environment (it needs NumPy 1.x), through
pipeline/riskslim_worker.py; how the point size is imposed is explained there; the environment's recipe is in
the README. Its certificate is the
optimality gap on that shortlist at that point size, not over every possible feature.

A card is pipeline.scorecard.Card: risk = sigmoid((intercept + points . x) / multiplier).
"""

import json
import logging
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from pipeline import scorecard as M
from pipeline.config import BOUND, DATA, INTERCEPT_RANGE, RISKSLIM_TIME_LIMIT_S

Card = M.Card
LOG = logging.getLogger("pipeline.card")
RISKSLIM_PYTHON = DATA / "riskslim" / "venv" / "bin" / "python"   # override with $RISKSLIM_PYTHON
RISKSLIM_SRC = DATA / "riskslim" / "risk-slim"                    # a risk-slim checkout; override with $RISKSLIM_SRC
WORKER = Path(__file__).with_name("riskslim_worker.py")
C_GRID = [float(c) for c in np.logspace(-3, 2, 11)]               # C values tried for the two LR references


def fit_fasterrisk(X, y, features, k, lb, ub) -> Card:
    """FasterRisk's best card: FasterRisk 0.1.10 (with the list-bound fix in pipeline/scorecard.py), pool rank 0."""
    return M.fasterrisk_pool(np.asarray(X, float), np.asarray(y), k, list(features), lb=lb, ub=ub)[0]


def shortlist(X, y, features, k, lb, ub):
    """(shortlist, multiplier, pool): the features any card in FasterRisk's pool uses, in the given
    order, and the multiplier of its best card (pool rank 0)."""
    pool = M.fasterrisk_pool(np.asarray(X, float), np.asarray(y), k, list(features), lb=lb, ub=ub)
    used = set().union(*(c.support() for c in pool))
    return [f for f in features if f in used], float(pool[0].multiplier), pool


def riskslim_available(python=None, src=None) -> bool:
    python = Path(python or os.environ.get("RISKSLIM_PYTHON") or RISKSLIM_PYTHON)
    src = Path(src or os.environ.get("RISKSLIM_SRC") or RISKSLIM_SRC)
    return python.exists() and (src / "riskslim").is_dir()


def fit_riskslim(X, y, features, k, lb, ub, multiplier, groups=(), intercept_range=INTERCEPT_RANGE,
                 time_limit=RISKSLIM_TIME_LIMIT_S, python=None, src=None):
    """(Card, certificate) from RiskSLIM. groups: lists of positions in `features` of which at most one
    may get points. The certificate holds CPLEX's status, the optimality gap, the loss and objective, the
    run time, whether the size limit binds (False when the shortlist has k or fewer features, which is
    also logged) and whether the intercept sits at an end of its range (it should not)."""
    size_limit_binds = len(features) > k
    if not size_limit_binds:
        LOG.warning("RiskSLIM shortlist has %d features for a card of up to %d: the size limit does not bind",
                    len(features), k)
    python = Path(python or os.environ.get("RISKSLIM_PYTHON") or RISKSLIM_PYTHON)
    src = Path(src or os.environ.get("RISKSLIM_SRC") or RISKSLIM_SRC)
    if not riskslim_available(python, src):
        raise FileNotFoundError(f"RiskSLIM environment not found ({python}, {src}); see the README")
    features = list(features)
    spec = {"features": features, "k": int(k), "lb": [int(round(v)) for v in lb], "ub": [int(round(v)) for v in ub],
            "multiplier": float(multiplier), "groups": [[int(i) for i in g] for g in groups],
            "intercept_range": [int(intercept_range[0]), int(intercept_range[1])], "time_limit": float(time_limit),
            "riskslim_src": str(src)}
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        np.savez(d / "data.npz", X=np.asarray(X, float), y=np.asarray(y, int))
        (d / "problem.json").write_text(json.dumps(spec))
        t0 = time.time()
        r = subprocess.run([str(python), str(WORKER), str(d)], capture_output=True, text=True,
                           timeout=time_limit + 300)
        if r.returncode != 0 or not (d / "result.json").exists():
            raise RuntimeError(f"RiskSLIM worker failed (exit {r.returncode}): {r.stderr[-1500:]}")
        res = json.loads((d / "result.json").read_text())
    points = np.array([res["points"][f] for f in features], float)
    card = Card(features, points, float(res["intercept"]), float(multiplier),
                meta={"kind": "riskslim", "k": int(k)})
    cert = {"status": res["status"], "gap": res["gap"], "loss": res["loss"], "objective": res["objective"],
            "run_time_s": res["run_time_s"],
            "wall_time_s": round(time.time() - t0, 2), "nodes": res["nodes"], "cuts": res["cuts"],
            "size_limit_binds": size_limit_binds, "intercept_binds": res["intercept"] in tuple(intercept_range)}
    return card, cert


def lr_fit_for(C):
    def fit(X, y):
        m = LogisticRegression(C=C, max_iter=5000).fit(np.asarray(X, float), y)
        predict = lambda Z: m.predict_proba(np.asarray(Z, float))[:, 1]  # noqa: E731
        predict.model = m
        return predict
    return fit


def rounded_lr_fit_for(features, bound=M.BOUND):
    """L2 LR (C chosen outside) rounded to integer points in [-bound, bound]."""
    def fit_for(C):
        def fit(X, y):
            card = M.round_lr(LogisticRegression(C=C, max_iter=5000).fit(np.asarray(X, float), y), features, bound)
            predict = lambda Z: card.prob(np.asarray(Z, float))  # noqa: E731
            predict.card = card
            return predict
        return fit
    return fit_for


def fit_lr(X, y, C):
    """Logistic regression (part 5 reference): a predict function with the model on .model."""
    return lr_fit_for(C)(np.asarray(X, float), np.asarray(y))


def fit_rounded_lr(X, y, features, C, bound=BOUND):
    """LR weights scaled so the largest is `bound`, then rounded (part 5 reference): predict with .card."""
    return rounded_lr_fit_for(list(features), bound)(C)(np.asarray(X, float), np.asarray(y))
