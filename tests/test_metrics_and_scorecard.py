"""Shared metrics and the points card's arithmetic on small synthetic arrays (no text)."""

import numpy as np
import pytest
from sklearn.metrics import classification_report

from pipeline import scorecard as M
from pipeline.metrics import choose_threshold, ece, macro_f1, malicious_f1, table_and_diffs, to_jsonable


def test_macro_f1_matches_classification_report():
    rng = np.random.default_rng(1)
    y, pred = rng.integers(0, 2, 200), rng.integers(0, 2, 200)
    rep = classification_report(y, pred, output_dict=True)
    assert abs(macro_f1(y, pred) - rep["macro avg"]["f1-score"]) < 1e-12
    assert abs(malicious_f1(y, pred) - rep["1"]["f1-score"]) < 1e-12


def test_choose_threshold_separates_perfectly_separable_scores():
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    t = choose_threshold(y, s)
    assert 0.3 < t < 0.8 and macro_f1(y, s >= t) == 1.0


def test_bootstrap_preds_paired_and_explicit():
    y = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    s = np.linspace(0, 1, 8)
    m = {"a": (s, y == 1, s, y == 1), "b": (s, np.ones(8, bool), s, np.ones(8, bool))}
    rows, diffs = table_and_diffs(y, m, [("a", "b")], n_boot=50)
    assert rows["a"]["macro_f1_end"] == 1.0 and rows["b"]["flag_rate_end"] == 1.0
    assert diffs["a - b"]["macro_f1_end"]["ci"][0] > 0      # perfect vs flag-everything, on the same resamples
    noisy = np.array([1, 0, 0, 0, 1, 1, 1, 0], bool)
    _, same = table_and_diffs(y, {"a": (s, noisy, s, noisy), "b": (s, noisy, s, noisy)}, [("a", "b")], n_boot=50)
    assert same["a - b"]["macro_f1_end"]["ci"] == [0.0, 0.0]   # identical models: paired differences are exactly 0


def test_ece_by_hand():
    y = np.array([0, 1, 1, 1])
    p = np.array([0.05, 0.95, 0.55, 0.65])
    # bins: [0, 0.1) holds 0.05 (gap 0.05); [0.9, 1] holds 0.95 (gap 0.05); [0.5, 0.6) and [0.6, 0.7) gaps 0.45, 0.35
    assert ece(y, p) == pytest.approx((0.05 + 0.05 + 0.45 + 0.35) / 4)


def test_to_jsonable_rounds_floats_and_writes_nan_as_null():
    out = to_jsonable({1: np.float64(0.123456789), "a": [np.int64(3), float("nan")], "b": np.array([0.5])})
    assert out == {"1": 0.12346, "a": [3, None], "b": [0.5]}


def test_card_probability_uses_the_multiplier():
    card = M.Card(["a"], np.array([2.0]), intercept=-1.0, multiplier=2.0)
    X = np.array([[1.0], [0.0]])
    assert card.prob(X) == pytest.approx(1 / (1 + np.exp(-np.array([0.5, -0.5]))))
    assert card.score(X).tolist() == [2.0, 0.0]
