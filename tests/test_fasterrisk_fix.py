"""Regression test for the FasterRisk 0.1.10 fix in pipeline/scorecard.py: per-feature (list) bounds, on a small
synthetic problem.

Upstream bug: starRaySearchModel.line_search_scale_and_round passes only the support's coefficients to
get_multipliers_for_line_search, which then reads ub_arr / lb_arr by position in the support instead of by feature
index. With list bounds this reads other features' bounds, so the result depends on column order.
pipeline/scorecard.py patches that one method.
"""

import numpy as np
import pytest
import fasterrisk
from fasterrisk.fasterrisk import RiskScoreOptimizer

from pipeline import scorecard as M

GRADED = ["g1", "g2", "g3"]   # positive effects, constrained to points >= 0 (sign-constrained)
FREE = ["f1", "f2", "f3"]     # negative effects, free in [-5, 5]


def toy(seed=0, n=3000):
    rng = np.random.default_rng(seed)
    names = GRADED + FREE
    prev = np.array([0.30, 0.20, 0.12, 0.35, 0.25, 0.15])
    X = (rng.random((n, len(names))) < prev).astype(float)
    eff = np.array([1.0, 0.8, 0.6, -0.9, -0.7, -0.5])
    p = 1 / (1 + np.exp(-(X @ eff - 0.2)))
    y = (rng.random(n) < p).astype(int)
    return X, y, names


def bounds(names):
    return [0.0 if f in GRADED else -5.0 for f in names], [5.0] * len(names)


def log_loss(card, X, y):
    p = np.clip(card.prob(X), 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def pool_signature(cards):
    """The pool as a set of cards, each card as its named points (order-free)."""
    return {frozenset((f, int(p)) for f, p in zip(c.features, c.points) if p)
            | {("_intercept", int(c.intercept))} for c in cards}


def fit_both_orders(fit, k=3):
    X, y, names = toy()
    order_b = FREE + GRADED
    idx = [names.index(f) for f in order_b]
    out = []
    for cols, Xo in ((names, X), (order_b, X[:, idx])):
        lb, ub = bounds(cols)
        cards = fit(Xo, y, k, cols, lb, ub)
        out.append((cards, min(log_loss(c, Xo, y) for c in cards)))
    return out


def ours(X, y, k, names, lb, ub):
    return M.fasterrisk_pool(X, y, k, names, lb=lb, ub=ub)


def upstream(X, y, k, names, lb, ub):
    opt = RiskScoreOptimizer(X=X, y=np.where(y == 1, 1.0, -1.0), k=k, lb=lb, ub=ub)
    opt.optimize()
    mult, b0, B = opt.get_models()
    return [M.Card(names, B[i], float(b0[i]), float(mult[i])) for i in range(len(mult))]


def test_list_bounds_pool_and_best_loss_do_not_depend_on_column_order():
    (pool_a, loss_a), (pool_b, loss_b) = fit_both_orders(ours)
    assert loss_a == pytest.approx(loss_b, abs=1e-9)
    assert pool_signature(pool_a) == pool_signature(pool_b)


def test_list_bounds_are_honoured_on_every_pool_card():
    for cards, _ in fit_both_orders(ours):
        for c in cards:
            for f, p in zip(c.features, c.points):
                assert -5 <= p <= 5
                if f in GRADED:
                    assert p >= 0, (f, p)


def test_constrained_cards_can_still_use_negative_points_on_free_features():
    # the toy's free features have true negative effects; the bug blocked exactly these cards
    (pool_a, _), _ = fit_both_orders(ours)
    assert any(p < 0 for c in pool_a for f, p in zip(c.features, c.points) if f in FREE)


@pytest.mark.skipif(fasterrisk.__version__ != "0.1.10", reason="documents the 0.1.10 bug only")
def test_upstream_0_1_10_depends_on_column_order():
    """Witness: without the patch, list bounds give a different pool or best loss when the
    graded (lb = 0) columns come first. If this starts failing, upstream changed: re-check the patch."""
    (pool_a, loss_a), (pool_b, loss_b) = fit_both_orders(upstream)
    assert pool_signature(pool_a) != pool_signature(pool_b) or abs(loss_a - loss_b) > 1e-9


def test_scalar_bounds_are_unchanged_by_the_patch():
    X, y, names = toy(seed=1)
    a = M.fasterrisk_pool(X, y, 3, names)                    # scalar path
    b = upstream(X, y, 3, names, -5, 5)
    assert pool_signature(a) == pool_signature(b)
    assert [c.multiplier for c in a] == pytest.approx([c.multiplier for c in b])
