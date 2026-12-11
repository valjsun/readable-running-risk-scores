"""Propagation (part 3) and decisions (part 6) on toy conversations."""

import numpy as np
import pytest

from pipeline import concepts as K
from pipeline import decision as DEC
from pipeline import uncertainty as U
from tests.toys import R, S, conv

A = K.concept_set("A")
KEYS = [c.key for c in K.asked(A)]


def one_feature_card(name, points=2.0, intercept=-1.0, m=1.0):
    def risk_of(X, info):
        j = [f.name for f in info].index(name)
        return 1 / (1 + np.exp(-(intercept + points * X[..., j]) / m))
    return risk_of


def test_hard_cut_and_refusals():
    assert U.hard([0.5, 0.51, 0.49, 1.0]).tolist() == [0, 1, 0, 1]       # a refusal (0.5) counts as no


def test_draws_are_seeded_per_conversation():
    P = np.full((4, 3), 0.3)
    a = U.draws(P, 200, U.rng_for(7))
    assert a.shape == (200, 4, 3) and (a == U.draws(P, 200, U.rng_for(7))).all()
    assert not (a == U.draws(P, 200, U.rng_for(8))).all()
    assert abs(U.draws(P, 20000, U.rng_for(1)).mean() - 0.3) < 0.01


def test_zero_one_probabilities_reproduce_the_yes_no_result():
    s, F = conv([(S, {1}), (R, {14}), (S, {2})], A)
    risk_of = one_feature_card("any_pushes_after_hesitation")
    mean, se = U.propagate(F.astype(float), s, A, risk_of, 50, U.rng_for(0))
    assert np.allclose(mean, U.predict_hard(F.astype(float), s, A, risk_of)) and np.allclose(se, 0)


def test_propagated_risk_matches_the_closed_form():
    s, _ = conv([(S, set())] * 3, A)
    P = np.zeros((3, len(KEYS)))
    P[:, KEYS.index(K.key(1))] = [0.2, 0.5, 0.1]
    risk_of = one_feature_card("any_ask_identity")
    mean, se = U.propagate(P, s, A, risk_of, 20000, U.rng_for(3))
    p_any = 1 - (1 - 0.2) * (1 - 0.5) * (1 - 0.1)
    sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
    expected = p_any * sig(1.0) + (1 - p_any) * sig(-1.0)
    assert abs(mean[-1] - expected) < 4 * se[-1] + 1e-9


def test_concept_13_is_redrawn_on_every_draw():
    s, _ = conv([(R, set()), (S, set())], A)
    P = np.zeros((2, len(KEYS)))
    P[0, KEYS.index(K.key(14))], P[1, KEYS.index(K.key(1))] = 0.6, 0.5
    mean, se = U.propagate(P, s, A, one_feature_card("any_pushes_after_hesitation", 10.0, -5.0), 20000, U.rng_for(4))
    # risk is about 1 when both are drawn (p = 0.3) and about 0 otherwise
    assert abs(mean[-1] - 0.3) < 0.02


def test_graded_reask_and_kappa():
    assert U.graded(np.array([[0.2, 0.5, 0.8]]))[0].tolist() == [[0, 0], [1, 0], [1, 1]]
    assert U.reask_mask([0.25, 0.3, 0.75, 0.6]).tolist() == [False, True, False, True]
    out = U.concrete_or_vague({"c01": [1, 0, 1, 0], "c02": [1, 0, 0, 0]}, {"c01": [1, 0, 1, 0], "c02": [0, 1, 0, 0]},
                              {"c01": [1] * 4, "c02": [1] * 4})
    assert out["c01"] == (1.0, "concrete") and out["c02"][1] == "vague"


def test_the_concrete_vague_split_is_weighted():
    a, b = {"c01": [1, 1, 0, 0, 0, 1]}, {"c01": [1, 1, 0, 0, 0, 0]}
    assert U.concrete_or_vague(a, b, {"c01": [1] * 6})["c01"] == (0.667, "concrete")
    assert U.concrete_or_vague(a, b, {"c01": [1, 1, 1, 1, 1, 3]})["c01"] == (0.333, "vague")   # the disagreement weighs 3
    with pytest.raises(TypeError):
        U.concrete_or_vague(a, b)                                       # no unweighted split by accident


SPLIT_INPUTS = [U.LABELS_DIR / "gpt62_sample.parquet", U.LABELS_DIR / "opus.parquet", U.PIPE / "gpt62_sample.parquet"]


@pytest.mark.skipif(not all(p.exists() for p in SPLIT_INPUTS), reason="needs the GPT-6.2 sample and the Opus labels")
def test_the_agreed_split_has_c22_vague_as_in_the_results():
    import json
    from pathlib import Path

    split = U.agreed_split()
    assert split["c22"] == (0.562, "vague")                             # unweighted kappa would be 0.621, concrete
    committed = json.loads((Path(__file__).resolve().parents[1] / "results" / "pipeline-labels" / "opus_run.json")
                           .read_text())["agreement"]["vague_kappa_sol_opus_lt_0.6"]
    assert sorted(c for c, (_, s) in split.items() if s == "vague") == committed


def test_flag_rules():
    r = np.array([0.2, 0.7, 0.4, 0.8, 0.9])
    assert DEC.first_flag(r, 0.6) == 1 and DEC.first_flag(r, 0.6, "two_in_a_row") == 4
    assert DEC.first_flag(r, 0.95) == -1
    assert DEC.flagged_by(r, 0.6, 1) is False and DEC.flagged_by(r, 0.6, 2) is True
    assert DEC.running_max(r).tolist() == [0.2, 0.7, 0.7, 0.8, 0.9]
    with pytest.raises(ValueError):
        DEC.first_flag(r, 0.5, "majority")


def test_abstention_band_and_review_curve():
    rng = np.random.default_rng(0)
    r_star = rng.random(200)
    w = DEC.band_for_share(r_star, 0.5, 0.10)
    assert DEC.unsure(r_star, 0.5, w).mean() >= 0.10 and DEC.unsure(r_star, 0.5, w * 0.9).mean() < 0.10
    y = (r_star > 0.5).astype(int)
    curve = DEC.review_curve(y, r_star >= 0.5, r_star, 0.5, [0.0, w])
    assert curve[0]["share_sent"] == 0 and curve[1]["share_sent"] >= 0.10 and curve[1]["accuracy_kept"] == 1.0


def test_pretend_expert_confirms_the_decisive_concept():
    P = np.array([[0.5, 0.5], [0.5, 0.5]])
    T = np.array([[1.0, 0.0], [1.0, 0.0]])
    end_risk = lambda Q: 0.5 + 0.4 * (Q[:, 0].mean() - 0.5) + 0.05 * (Q[:, 1].mean() - 0.5)  # noqa: E731
    out = DEC.pretend_expert(P, T, end_risk, t=0.5, w=0.1)
    assert out["steps"][0]["concept"] == 0 and out["resolved"] and len(out["steps"]) == 1


def test_cascade_accounting():
    out = DEC.cascade(y=[1, 0, 1, 0], card_pred=[1, 1, 0, 0], judge_pred=[1, 0, 1, 1],
                      deferred=[False, True, True, False], card_tokens=[0, 0, 0, 0], judge_tokens=[100] * 4)
    assert out["deferral_rate"] == 0.5 and out["accuracy"] == 1.0 and out["tokens_per_conversation"] == 50.0
