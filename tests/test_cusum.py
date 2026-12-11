"""Toy checks of the CUSUM-style card (pipeline/cusum.py) on hand-made conversations, before any real data."""

from types import SimpleNamespace

import numpy as np
import pytest

from pipeline import concepts as K
from pipeline import cusum as C
from pipeline import evaluate as E
from pipeline import uncertainty as U
from tests.toys import R, S, conv

B = K.concept_set("B")

# a toy latest-message card: concept 5 (ask_research) +3, concept 6 (urgency) +4, concept 12 (secure_channel) -3
MODEL = {"names": ["last_ask_research", "last_urgency", "last_secure_channel"],
         "card": SimpleNamespace(points=[3.0, 4.0, -3.0], intercept=-2.0, multiplier=1.0)}


def stat(rows, ks, model=MODEL):
    is_sender, F = conv(rows, B)
    X, info = C.features(F, is_sender, B, n_draws=1, hard=True)
    return C.statistic(X, info, is_sender, model, ks)


def test_cusum_by_hand():
    s = [True, False, True, False, True]
    assert C.cusum([3, 0, 4, 0, 0], s, [1.0])[0, 0].tolist() == [2, 2, 5, 5, 4]   # recipients leave S as it is
    assert C.cusum([3, 0, 4, 0, 0], s, [0.0])[0, 0].tolist() == [3, 3, 7, 7, 7]   # k = 0: a running total
    assert C.cusum([-3, 2], [True, True], [0.0])[0, 0].tolist() == [0, 2]        # S never goes below 0
    assert C.cusum([5, 0, 0, 0], [True] * 4, [2.0])[0, 0].tolist() == [3, 1, 0, 0]   # quiet senders pull it down by k
    two = C.cusum([[3, 0, 4, 0, 0], [0, 0, 0, 0, 9]], s, [1.0, 2.0])               # draws and several k at once
    assert two.shape == (2, 2, 5) and two[1, 1].tolist() == [0, 0, 0, 0, 7]
    with pytest.raises(ValueError):
        C.cusum([1, 2], [True], [0.0])


def test_points_come_from_the_latest_sender_message():
    rows = [(S, {5, 6}), (R, {14}), (S, set()), (R, set()), (S, {12})]
    # points per message: 7, 7 (a recipient repeats the latest sender's), 0, 0, -3; only sender messages count
    assert stat(rows, [1.0]).tolist() == [[6, 6, 5, 5, 1]]
    assert stat(rows, [0.0, 3.0]).tolist() == [[7, 7, 7, 7, 4], [4, 4, 1, 1, 0]]


def test_draws_are_the_cards_draws():
    """With probabilities 0 or 1 every draw is the yes/no labels; otherwise the draws are U.propagate's, so the
    latest-message card's mean risk on them is U.propagate's mean."""
    rows = [(S, {5, 6}), (R, set()), (S, {12})]
    is_sender, F = conv(rows, B)
    X, info = C.features(F.astype(float), is_sender, B, n_draws=50, rng=np.random.default_rng([0, 7]))
    assert C.statistic(X, info, is_sender, MODEL, [1.0]).tolist() == stat(rows, [1.0]).tolist()
    P = np.where(F > 0, 0.7, 0.2) * (np.arange(F.shape[1]) % 3 > 0)
    X, info = C.features(P, is_sender, B, n_draws=200, rng=U.rng_for(7))
    mean, _ = U.propagate(P, is_sender, B, E.risk_function(MODEL), 200, U.rng_for(7))
    assert np.allclose(E.risk_function(MODEL)(X, info).mean(axis=0), mean)


def test_choose_takes_the_macro_f1_maximum_and_the_smaller_k_on_ties():
    y = np.array([1, 1, 0, 0])
    highest = np.array([[5, 4, 1, 0], [5, 4, 1, 0], [1, 0, 1, 0]], float)
    c = C.choose(y, highest, [0.0, 0.5, 1.0])
    assert (c["k"], c["index"], c["h"]) == (0.0, 0, 2.5)        # h: the lowest of the tied cuts (midpoints)
    assert [r["macro_f1"] for r in c["by_k"]][:2] == [1.0, 1.0]
    assert (c["by_k"][0]["caught"], c["by_k"][0]["false_alarms"]) == (1.0, 0.0)


def test_nested_choice_sees_only_the_other_folds():
    y = np.array([1, 0, 1, 0])
    highest = np.array([3.0, 1.0, 2.0, 2.5])
    folds = [np.array([0, 1]), np.array([2, 3])]
    # fold 2's cut comes from fold 1 (2.0), which flags fold 2's benign conversation (2.5); fold 1's cut from
    # fold 2 (the lowest of three tied cuts, just under 2.0) gets fold 1 right
    assert C.nested_threshold(y, highest, folds).tolist() == [True, False, True, True]
    assert C.nested(y, highest[None], [0.0], folds).tolist() == [True, False, True, True]


def test_alarm_counts_the_first_crossing():
    running = [np.array([0, 2, 5, 3]), np.array([0, 0, 1]), np.array([4, 4])]
    a = C.alarm([1, 0, 1], running, 4.0)
    assert (a["caught"], a["false_alarms"], a["median_messages_to_first_flag"]) == (1.0, 0.0, 2.0)
    assert a["macro_f1"] == 1.0                                # the first stays flagged after S falls back
    assert [c["flagged_malicious"] for c in a["curve"]] == [0.5, 0.5, 1.0, 1.0]
    assert [c["flagged_benign"] for c in a["curve"]] == [0.0] * 4


DILUTE = [(S, {5}), (R, set()), (S, {6})]                     # points 3, then 4: flagged at the third message


def score_of(ks):
    def f(i, s, P):
        X, info = C.features(P, s, B, n_draws=1, hard=True)
        return C.statistic(X, info, s, MODEL, ks)
    return f


def test_dilution_pulls_the_cusum_down_but_not_a_running_total():
    is_sender, F = conv(DILUTE, B)
    one = lambda k: (lambda i, s, P: score_of([k])(i, s, P)[0])
    # q quiet messages after the first flagged message, roles alternating from recipient: every second one is a
    # sender message, which pulls S down by k = 1; with four or more, S is back at 0 and the urgency alone (4 - 1)
    # stays under h = 4
    d = C.dilution([1], [is_sender], [F], one(1.0), 4.0)
    assert d == {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0, 4: 0.0, 5: 0.0}
    assert set(C.dilution([1], [is_sender], [F], one(0.0), 4.0).values()) == {1.0}


def test_dilution_by_k_is_dilution_for_each_k_at_its_own_cut():
    is_sender, F = conv(DILUTE, B)
    ks, hs = [0.0, 1.0, 2.0], [4.0, 4.0, 2.5]
    got = C.dilution_by_k([1], [is_sender], [F], score_of(ks), hs)
    # k = 2, h = 2.5: S is 1 after the first message and 3 at the third; one quiet sender message brings it to 0
    assert got[2] == {0: 1.0, 1: 1.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0}
    assert got == [C.dilution([1], [is_sender], [F], lambda i, s, P, j=j: score_of(ks)(i, s, P)[j], h)
                   for j, h in enumerate(hs)]
