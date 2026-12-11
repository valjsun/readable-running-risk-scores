"""Cards: FasterRisk shortlist and bounds; RiskSLIM against brute force on toy problems (needs the RiskSLIM
environment; skipped without it)."""

import itertools
import logging

import numpy as np
import pytest

from pipeline import card as C
from pipeline import evaluate as E

needs_riskslim = pytest.mark.skipif(not C.riskslim_available(), reason="RiskSLIM environment not built")


def toy(n=500, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 2, size=(n, 4)).astype(float)
    X[:, 3] = np.where(rng.random(n) < 0.9, X[:, 0], 1 - X[:, 0])        # a near-copy of feature a
    z = -1.0 + 1.5 * X[:, 0] + 1.5 * X[:, 3] - 1.0 * X[:, 1] + 0.5 * X[:, 2]
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return X, y


def brute_force(X, y, lb, ub, m, k, groups=(), intercepts=range(-10, 11)):
    def loss(b, p):
        s = (b + X @ np.array(p, float)) / m
        return float(np.mean(np.log1p(np.exp(-np.where(y == 1, 1, -1) * s))))
    best = None
    for p in itertools.product(*[range(int(lo), int(hi) + 1) for lo, hi in zip(lb, ub)]):
        if np.count_nonzero(p) > k or any(sum(p[j] != 0 for j in g) > 1 for g in groups):
            continue
        for b in intercepts:
            v = loss(b, p) + 1e-6 * np.count_nonzero(p)          # the intercept pays no L0 penalty
            if best is None or v < best[0]:
                best = (v, b, p, loss(b, p))
    return best


def test_shortlist_and_fasterrisk_bounds():
    X, y = toy()
    names, lb, ub = ["a", "b", "c", "a2"], [0, -5, 0, 0], [5, 0, 5, 5]
    short, mult, pool = C.shortlist(X, y, names, 2, lb, ub)
    assert set(short) <= set(names) and mult > 0 and len(pool) >= 1
    card = C.fit_fasterrisk(X, y, names, 2, lb, ub)
    assert np.count_nonzero(card.points) <= 2 and card.points[1] <= 0 and (card.points[[0, 2, 3]] >= 0).all()


def test_risk_function_matches_card_probabilities():
    X, y = toy()
    card = C.fit_fasterrisk(X, y, ["a", "b", "c", "a2"], 3, [-5] * 4, [5] * 4)
    model = {"names": card.features, "card": card}
    from pipeline.memory import Feature
    info = [Feature(n, None, "sofar") for n in reversed(card.features)]       # any order of columns
    Xr = X[:, ::-1][None]
    assert np.allclose(E.risk_function(model)(Xr, info)[0], card.prob(X))


def test_missing_environment_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        C.fit_riskslim(np.zeros((4, 2)), np.array([0, 1, 0, 1]), ["a", "b"], 1, [0, 0], [5, 5], 1.0,
                       python=tmp_path / "none")


@needs_riskslim
def test_riskslim_matches_brute_force_with_binding_size_and_group_constraints():
    X, y = toy()
    lb, ub, m = [0, -2, 0, 0], [2, 0, 2, 2], 1.6
    names = ["a", "b", "c", "a2"]
    free = brute_force(X, y, lb, ub, m, k=2)
    assert np.count_nonzero(free[2]) == 2 and free[2][0] and free[2][3]           # unconstrained: both copies
    best = brute_force(X, y, lb, ub, m, k=2, groups=[[0, 3]])
    card, cert = C.fit_riskslim(X, y, names, 2, lb, ub, m, groups=[[0, 3]], intercept_range=(-10, 10), time_limit=60)
    assert cert["loss"] == pytest.approx(best[3], abs=1e-6) and cert["gap"] < 1e-4
    assert np.count_nonzero(card.points[[0, 3]]) <= 1 and np.count_nonzero(card.points) <= 2
    assert card.points[1] <= 0 and not cert["intercept_binds"]
    assert np.allclose(card.prob(X), 1 / (1 + np.exp(-(card.intercept + X @ card.points) / m)))
    # brute force puts no penalty on the intercept; RiskSLIM reports 1e-6 more only for a nonzero intercept
    assert cert["objective"] - 1e-6 * (card.intercept != 0) == pytest.approx(best[0], abs=1e-9)


@needs_riskslim
@pytest.mark.parametrize("base", [-3.0, 0.0])
def test_the_intercept_pays_the_same_constant_whatever_its_value(base):
    """The intercept behaves like a normal intercept: with its support indicator fixed at 1 it costs the
    same 1e-6 on every card inside the search, so RiskSLIM picks the card brute force picks with no
    intercept penalty, whether the best intercept is zero or not. (RiskSLIM's reported objective is
    recomputed from the coefficients, so it shows that 1e-6 only when the intercept is nonzero.)"""
    rng = np.random.default_rng(5)
    X = rng.integers(0, 2, size=(600, 3)).astype(float)
    y = (rng.random(600) < 1 / (1 + np.exp(-(base + 2.0 * X[:, 0] - 2.0 * X[:, 1])))).astype(int)
    lb, ub, m = [-3, -3, -3], [3, 3, 3], 1.0
    best = brute_force(X, y, lb, ub, m, k=2, intercepts=range(-6, 7))
    card, cert = C.fit_riskslim(X, y, ["a", "b", "c"], 2, lb, ub, m, intercept_range=(-6, 6), time_limit=60)
    assert (card.intercept != 0) == (base != 0)
    assert card.intercept == best[1] and card.points.tolist() == list(best[2])
    assert cert["loss"] == pytest.approx(best[3], abs=1e-6)
    reported = 1e-6 * (np.count_nonzero(card.points) + (card.intercept != 0))
    assert cert["objective"] - cert["loss"] == pytest.approx(reported, abs=1e-9)


@needs_riskslim
@pytest.mark.parametrize("d,k", [(3, 3), (2, 3)])
def test_shortlist_of_k_or_fewer_features_solves_and_warns(d, k, caplog):
    """With k or fewer features the size limit does not bind: every feature stays allowed (the best card
    here uses all of them, so a feature pushed out by the intercept would show as a worse loss)."""
    X, y = toy()
    lb, ub, m = [0, -2, 0][:d], [2, 0, 2][:d], 1.6
    best = brute_force(X[:, :d], y, lb, ub, m, k=k)
    assert np.count_nonzero(best[2]) == d
    with caplog.at_level(logging.WARNING, logger="pipeline.card"):
        card, cert = C.fit_riskslim(X[:, :d], y, ["a", "b", "c"][:d], k, lb, ub, m, intercept_range=(-10, 10),
                                    time_limit=60)
    assert cert["size_limit_binds"] is False and "does not bind" in caplog.text
    assert cert["loss"] == pytest.approx(best[3], abs=1e-6) and np.count_nonzero(card.points) == d


@needs_riskslim
def test_shortlist_of_k_plus_one_features_still_solves():
    X, y = toy()
    lb, ub, m = [0, -2, 0, 0], [2, 0, 2, 2], 1.6
    best = brute_force(X, y, lb, ub, m, k=3)
    card, cert = C.fit_riskslim(X, y, ["a", "b", "c", "a2"], 3, lb, ub, m, intercept_range=(-10, 10), time_limit=60)
    assert cert["loss"] == pytest.approx(best[3], abs=1e-6) and np.count_nonzero(card.points) <= 3
    assert cert["size_limit_binds"] is True
