"""The integer points card, FasterRisk's pool of cards, and rounded logistic regression.

- Card: risk = sigmoid((intercept + points . x) / multiplier).
- FasterRisk (checked against the fasterrisk 0.1.10 source): RiskScoreOptimizer(X, y, k, lb, ub) needs y in
  {-1, +1}; the intercept is fitted internally (no column of ones); get_models() returns (multipliers, intercepts,
  coefficient rows) sorted by training logistic loss; risk = sigmoid((intercept + coef . x) / multiplier).
- Per-feature (list) bounds: FasterRisk 0.1.10's multiplier search reads the bounds by position in a card's support
  instead of by feature index (see _StarRayFixed). It is patched here, not in site-packages, and the patch refuses
  any other version. Scalar bounds are unaffected and go through the upstream code unchanged.
  The regression test is tests/test_fasterrisk_fix.py.
- Rounded logistic regression: coefficients scaled so the largest |coef| is `bound`, then rounded to integers (the
  intercept is scaled and rounded too).
"""

import inspect
from dataclasses import dataclass, field

import fasterrisk
import numpy as np
from fasterrisk.fasterrisk import RiskScoreOptimizer
from fasterrisk.rounding import starRaySearchModel
from fasterrisk.utils import get_support_indices

BOUND = 5


class _StarRayFixed(starRaySearchModel):
    """FasterRisk 0.1.10 rounding with the per-feature bound lookup fixed.

    Upstream, line_search_scale_and_round passes betas[support] to get_multipliers_for_line_search,
    which then indexes ub_arr / lb_arr (full length, intercept first) with positions *within the
    support*. With equal bounds for every feature this is harmless; with list bounds it reads other
    features' bounds (e.g. a free feature's negative point checked against a sign-constrained feature's
    lower bound of 0, capping the multiplier). Here the support's feature indices are remembered and
    used for the lookup; everything else is upstream code. Adapted from FasterRisk (BSD-3-Clause).
    """

    def line_search_scale_and_round(self, betas):
        self._support = get_support_indices(betas)
        return super().line_search_scale_and_round(betas)

    def get_multipliers_for_line_search(self, betas):
        ub, lb = self.ub_arr[self._support], self.lb_arr[self._support]
        pos, neg = betas > 1e-8, betas < -1e-8
        assert pos.any() or neg.any(), "betas needs to have at least one nonzero entries!"
        largest = 1e8
        if pos.any():
            largest = min(largest, np.min(ub[pos] / betas[pos]))
        if neg.any():
            largest = min(largest, np.min(lb[neg] / betas[neg]))
        if largest > 1:
            return np.linspace(1, largest, self.num_ray_search)
        return np.linspace(1, 0.5, self.num_ray_search)


def _check_patch_target():
    """Refuse to patch anything but the exact upstream code this fix was written against."""
    src = inspect.getsource(starRaySearchModel.get_multipliers_for_line_search)
    if fasterrisk.__version__ != "0.1.10" or "self.ub_arr[pos_nonzeroIndices]" not in src:
        raise RuntimeError(f"fasterrisk {fasterrisk.__version__}: list-bound patch written for 0.1.10; re-check it")


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


@dataclass
class Card:
    """An integer points card: risk = sigmoid((intercept + points . x) / multiplier)."""
    features: list
    points: np.ndarray        # integer points, one per feature (zeros allowed)
    intercept: float
    multiplier: float
    meta: dict = field(default_factory=dict)

    def score(self, X):
        return X @ self.points

    def prob(self, X):
        return sigmoid((self.intercept + X @ self.points) / self.multiplier)

    def support(self):
        return [f for f, p in zip(self.features, self.points) if p != 0]


def round_lr(model, features, bound=BOUND) -> Card:
    coef = model.coef_.ravel()
    scale = bound / np.max(np.abs(coef))
    return Card(features, np.round(coef * scale), float(np.round(model.intercept_[0] * scale)),
                float(scale), meta={"kind": "rounded_lr"})


def fasterrisk_pool(Xtr, ytr, k, features, bound=BOUND, lb=None, ub=None) -> list:
    """All cards in FasterRisk's pool, sorted by training logistic loss (best first).

    lb / ub: optional per-feature bounds as Python lists (FasterRisk's check_bounds accepts a
    list with every lb <= 0 and every ub >= 0); default is [-bound, bound] for every feature.
    """
    y_pm = np.where(ytr == 1, 1.0, -1.0)
    list_bounds = lb is not None or ub is not None
    lb = -bound if lb is None else [float(v) for v in lb]
    ub = bound if ub is None else [float(v) for v in ub]
    X = Xtr.astype(float)
    opt = RiskScoreOptimizer(X=X, y=y_pm, k=k, lb=lb, ub=ub)
    if list_bounds:
        _check_patch_target()
        old = opt.starRaySearchModel_object
        opt.starRaySearchModel_object = _StarRayFixed(
            X=X, y=y_pm, lb=np.asarray(lb if isinstance(lb, list) else [lb] * X.shape[1]),
            ub=np.asarray(ub if isinstance(ub, list) else [ub] * X.shape[1]),
            num_ray_search=old.num_ray_search, early_stop_tolerance=old.early_stop_tolerance)
    opt.optimize()
    mult, b0, B = opt.get_models()
    cards = [Card(features, B[i].copy(), float(b0[i]), float(mult[i]),
                  meta={"kind": "fasterrisk", "k": k, "pool_rank": i, "pool_size": len(mult)})
             for i in range(len(mult))]
    lo = np.full(X.shape[1], lb) if not isinstance(lb, list) else np.asarray(lb)
    hi = np.full(X.shape[1], ub) if not isinstance(ub, list) else np.asarray(ub)
    for c in cards:  # safety net: every card respects every bound
        assert np.all(c.points >= lo - 1e-9) and np.all(c.points <= hi + 1e-9), "bound violated"
    return cards
