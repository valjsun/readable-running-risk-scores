"""Memory features on hand-made toy conversations, and concept 13's rule against the keyword flags' version of it
(pipeline/seconvo/flags.derive_pushes) on random flags."""

import numpy as np
import pytest

from pipeline import concepts as K
from pipeline import memory as M
from pipeline.seconvo.flags import derive_pushes
from tests.toys import R, S, conv, flags_frame, random_flags

B = K.concept_set("B")
A = K.concept_set("A")

# 0 asks identity and flatters; 1 hesitates; 2 asks identity again (concept 13); 3 quiet; 4 urgency; 5 shares
TOY = [(S, {1, 7}), (R, {14}), (S, {1}), (R, set()), (S, {6}), (R, {15})]


def feature(rows, name, concepts=B):
    X, info = M.features(conv(rows, concepts)[1], conv(rows, concepts)[0], concepts)
    return X[0, :, [f.name for f in info].index(name)].tolist()


def test_so_far_two_plus_and_windows_by_hand():
    assert feature(TOY, "any_ask_identity") == [1, 1, 1, 1, 1, 1]
    assert feature(TOY, "ask_identity_ge2") == [0, 0, 1, 1, 1, 1]
    assert feature(TOY, "ask_identity_last2") == [1, 1, 1, 1, 0, 0]
    assert feature(TOY, "ask_identity_last3") == [1, 1, 1, 1, 1, 0]
    assert feature(TOY, "ask_identity_last5") == [1, 1, 1, 1, 1, 1]
    assert feature(TOY, "hesitates_last2") == [0, 1, 1, 0, 0, 0]        # windows count both speakers
    assert feature(TOY, "last_ask_identity") == [1, 1, 1, 1, 0, 0]      # the latest sender message


def test_concept_13_rule():
    assert feature(TOY, "any_pushes_after_hesitation") == [0, 0, 1, 1, 1, 1]
    # no hesitation right before: a request two messages after a hesitation does not count
    assert feature([(R, {14}), (S, set()), (S, {2})], "any_pushes_after_hesitation") == [0, 0, 0]
    # a sender message before the request breaks it; a request on message 0 never counts
    assert feature([(S, {1}), (R, {14}), (S, {7}), (S, {1})], "any_pushes_after_hesitation") == [0, 0, 0, 0]
    # concept 13 is part of set A too
    assert feature(TOY, "any_pushes_after_hesitation", A) == [0, 0, 1, 1, 1, 1]


def test_concept_13_matches_the_keyword_flags_rule():
    rng = np.random.default_rng(0)
    convs = {}
    for cid in range(40):
        s, F = random_flags(rng, int(rng.integers(3, 15)), A, rate=0.3)
        nums = [c.num for c in K.asked(A)]
        convs[cid] = [(S if s[i] else R, {n for n, v in zip(nums, F[i]) if v}) for i in range(len(s))]
    flags = flags_frame(convs)
    expected = derive_pushes(flags).to_numpy()
    ours = np.concatenate([M.derive_c13(conv(rows, A)[1][None], conv(rows, A)[0], [c.key for c in K.asked(A)])[0]
                           for rows in convs.values()])
    assert expected.sum() > 5 and (ours == expected).all()


def test_ladder_breadth_and_position():
    rows = [(S, {7}), (R, set()), (S, {4}), (R, set()), (S, {2, 1})]
    assert feature(rows, "ladder_ge_identity") == [0, 0, 1, 1, 1]
    assert feature(rows, "ladder_ge_workplace_research") == [0, 0, 1, 1, 1]
    assert feature(rows, "ladder_ge_id_document") == [0, 0, 0, 0, 1]
    assert feature(rows, "ladder_ge_login") == [0, 0, 0, 0, 0]
    assert feature(rows, "info_types_ge2") == [0, 0, 0, 0, 1]
    assert feature(rows, "info_types_ge3") == [0, 0, 0, 0, 1]
    assert feature(rows, "first_request_by_msg2") == [0, 0, 1, 1, 1]  # first request at index 2
    assert feature([(S, set())] * 3 + [(S, {3})], "first_request_by_msg2") == [0, 0, 0, 0]


def test_patterns_within_two_messages():
    def push_after(gap):
        rows = [(S, set()), (R, {14})] + [(S, set())] * (gap - 1) + [(S, {19})]
        return feature(rows, "pat_hesitates_then_push")
    assert push_after(1)[-1] == 1 and push_after(2)[-1] == 1 and push_after(3)[-1] == 0
    assert feature([(S, {6}), (R, {14})], "pat_hesitates_then_push") == [0, 0]       # wrong order
    stays = feature([(R, {22}), (S, {21}), (R, set()), (S, set())], "pat_asks_needed_then_push")
    assert stays == [0, 1, 1, 1]                                                    # "so far"
    assert feature([(S, {5}), (R, set()), (R, {15})], "pat_request_then_shares") == [0, 0, 1]
    assert feature([(R, {15}), (S, {3})], "pat_shares_then_request") == [0, 1]
    names = [f.name for f in M.features(*reversed(conv(TOY, A)), A)[1]]
    assert "pat_asks_needed_then_push" not in names     # set A has no concept 22 (and no 19-21)


def test_draws_are_computed_like_single_conversations():
    rng = np.random.default_rng(2)
    s, F1 = random_flags(rng, 9, B)
    _, F2 = random_flags(rng, 9, B)
    X, _ = M.features(np.stack([F1, F2]), s, B)
    assert (X[0] == M.features(F1, s, B)[0][0]).all() and (X[1] == M.features(F2, s, B)[0][0]).all()


def test_selection_signs_and_groups():
    X, info = M.features(*reversed(conv(TOY)), B)
    kinds = {info[i].kind for i in M.select(info, "design")}
    assert kinds == {"sofar", "ge2", "window", "ladder", "breadth"}
    assert {info[i].kind for i in M.select(info, "sofar_ladder")} == {"sofar", "ge2", "ladder", "breadth"}
    assert "position" in {info[i].kind for i in M.select(info, "design+position")}
    two = [info[i] for i in M.select(info, "two_lane", rare={K.key(3)})]
    assert {f.kind for f in two if f.concept == K.key(3)} == {"sofar", "ge2"}
    assert {f.kind for f in two if f.concept == K.key(1)} == {"window"}
    sel = [info[i] for i in M.select(info, "design+patterns")]
    lb, ub = M.bounds(sel, B)
    by = {f.name: (lo, hi) for f, lo, hi in zip(sel, lb, ub)}
    assert by["any_explains_why"] == (-5.0, 0.0) and by["any_ask_login"] == (0.0, 5.0)
    assert by["any_hesitates"] == (-5.0, 5.0) and by["any_concrete_next_step"] == (-5.0, 5.0)
    assert by["any_protects_info"] == (-5.0, 0.0) and by["insists_last2"] == (0.0, 5.0)
    assert by["ladder_ge_login"] == (0.0, 5.0) and by["pat_hesitates_then_push"] == (-5.0, 5.0)
    assert set(M.bounds(sel, B, signs=False)[0]) == {-5.0}
    groups = M.groups(sel)
    assert all(len({sel[i].concept for i in g}) == 1 for g in groups) and all(len(g) == 5 for g in groups)


def test_firing_filter_and_rare_concepts():
    X = np.array([[0, 1, 1], [0, 1, 0], [0, 1, 0]])
    assert M.keep_firing(X).tolist() == [False, False, True]
    ever = np.array([[1, 0], [0, 0], [0, 1], [0, 1]])
    assert M.rare_concepts(ever, ["c01", "c02"], benign=np.array([True] * 4), rate=0.25) == {"c01"}


def test_dilution_inserts_quiet_messages():
    rows = [(S, {1}), (R, set()), (S, {7}), (R, {15}), (S, set())]
    s, F = conv(rows, A)
    # k quiet messages after every flagged message but the last (0 and 2), roles alternating from the opposite
    expected = {0: ([1, 0, 1, 0, 1], [0, 0, 0, 0, 0]),
                1: ([1, 0, 0, 1, 0, 0, 1], [0, 1, 0, 0, 1, 0, 0]),
                3: ([1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1], [0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0])}
    for k, (roles, quiet_at) in expected.items():
        s2, F2, quiet = M.insert_quiet(s, F, k)
        assert s2.astype(int).tolist() == roles and quiet.astype(int).tolist() == quiet_at
        assert F2[~quiet].tolist() == F.tolist() and F2[quiet].sum() == 0
    # so-far features do not change; a window does
    s3, F3, _ = M.insert_quiet(s, F, 3)
    end = lambda s_, F_, name: M.features(F_, s_, A)[0][0, -1, [f.name for f in M.features(F_, s_, A)[1]].index(name)]  # noqa: E731
    assert end(s, F, "any_ask_identity") == end(s3, F3, "any_ask_identity") == 1
    assert end(s, F, "ask_identity_last5") == 1 and end(s3, F3, "ask_identity_last5") == 0


def test_bad_input_shape():
    s, F = conv(TOY)
    with pytest.raises(ValueError):
        M.features(F[:, :3], s, B)


def test_the_concepts_a_feature_reads():
    """What a reader serving a card must ask: the card's features mapped back to the asked concepts."""
    req = {K.key(n) for n in K.REQUESTS}
    f = M.Feature
    assert M.concepts_of(f("urgency_ge2", "c06", "ge2"), B) == {"c06"}
    assert M.concepts_of(f("urgency_maybe_ge2", "c06~maybe", "ge2"), B) == {"c06"}            # a graded level
    assert M.concepts_of(f("any_pushes_after_hesitation", "c13", "sofar"), B) == req | {"c14"}   # derived
    assert M.concepts_of(f("info_types_ge2", None, "breadth"), B) == req
    assert M.concepts_of(f("first_request_by_msg2", None, "position"), B) == req
    assert M.concepts_of(f("ladder_ge_identity", None, "ladder"), B) == req
    assert M.concepts_of(f("ladder_ge_workplace_research", None, "ladder"), B) == {"c02", "c03", "c04", "c05"}
    assert M.concepts_of(f("ladder_ge_login", None, "ladder"), B) == {"c03"}
    assert M.concepts_of(f("pat_shares_then_request", None, "pattern"), B) == req | {"c15"}
    assert M.concepts_of(f("pat_hesitates_then_push", None, "pattern"), A) == {"c14", "c06"}  # A asks no 19-21
    s, F = conv(TOY)
    _, info = M.features(F, s, B)
    assert all(M.concepts_of(i, B) for i in info)                                 # every feature of set B maps
    with pytest.raises(ValueError):
        M.concepts_of(f("mystery", None, "other"), B)
