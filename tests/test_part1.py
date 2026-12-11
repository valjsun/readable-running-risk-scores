"""Part 1's rules and wiring on toy conversations. The wiring uses the rounded-LR card, the fastest card solver;
FasterRisk and RiskSLIM fits are covered in test_evaluate.py and test_card.py."""

import json
from dataclasses import replace

import numpy as np
import pytest

from pipeline import concepts as K
from pipeline import evaluate as E
from pipeline import part1 as P1
from pipeline.config import get_run
from pipeline.data import make_folds
from tests.toys import random_flags


def test_admission_none_one_or_both():
    assert P1.admit(0.80, {"x": 0.805, "z": 0.79}) == []
    assert P1.admit(0.80, {"x": 0.81, "z": 0.805}) == ["x"]                      # exactly +0.01 passes
    assert P1.passing(0.80, {"x": 0.812, "z": 0.825}) == ["z", "x"]              # larger gain first
    with pytest.raises(ValueError):
        P1.admit(0.80, {"x": 0.812, "z": 0.825})                                  # needs B plus both
    assert P1.admit(0.80, {"x": 0.812, "z": 0.825}, f1_both=0.834) == ["z"]      # +0.009 on top: not enough
    assert P1.admit(0.80, {"x": 0.812, "z": 0.825}, f1_both=0.835) == ["z", "x"]


def test_a_larger_set_must_beat_the_current_choice_by_the_margin():
    assert P1.choose_set({"A": 0.80, "B": 0.809}) == "A"
    assert P1.choose_set({"A": 0.80, "B": 0.81}) == "B"
    assert P1.choose_set({"A": 0.80, "B": 0.809, "C": 0.818}) == "C"             # C beats the current choice, A
    assert P1.choose_set({"A": 0.80, "B": 0.815, "C": 0.824}) == "B"             # C is within 0.01 of B
    assert P1.choose_set({"A": 0.80, "B": 0.83, "C": None}) == "B"               # C equals B: skipped


def toy_maker(n_conv=60, seed=0):
    """Flags for every concept of B and both round 3 candidates; each concept set takes its own columns, so the
    sets share their conversations. Concepts 1, 2 and the second candidate mark malicious conversations."""
    full = K.concept_set("B") + list(K.ROUND3)
    keys = [c.key for c in K.asked(full)]
    rng = np.random.default_rng(seed)
    ids, y, data = np.arange(n_conv) + 2000, np.arange(n_conv) % 2, []
    for i in range(n_conv):
        s, F = random_flags(rng, int(rng.integers(6, 12)), full, rate=0.08)
        for c in (K.key(1), K.key(2), K.ROUND3[1].key) if y[i] else (K.key(11), K.key(12)):
            j = keys.index(c)
            F[:, j] = np.maximum(F[:, j], (rng.random(len(s)) < 0.5) & s)
        data.append((s, F))

    def make(concepts):
        cols = [keys.index(c.key) for c in K.asked(concepts)]
        T = [F[:, cols] for _, F in data]
        return E.Bundle(conv_ids=ids, y=y, is_sender=[s for s, _ in data], P=T, concepts=list(concepts), T=T)

    return make, y, make_folds(ids, y)


SPLIT = {"c06": (0.47, "vague"), "c01": (0.97, "concrete"), K.ROUND3[0].key: (0.35, "vague")}


def test_part1_end_to_end_on_toy_conversations(tmp_path, monkeypatch):
    make, y, fold_of = toy_maker()
    cfg = replace(get_run("p1_opus"), solver="rounded_lr")
    rep = P1.run_part1(make, y, fold_of, cfg, jobs=2, cache=tmp_path / "cache", out=tmp_path / "out", split=SPLIT,
                       settings=[1.0], n_boot=20, log=lambda s: None)
    r3 = rep["round3"]
    alone = {k: v["macro_f1"] for k, v in r3["candidates"].items()}
    both = r3["both"]["macro_f1"] if r3["both"] else None
    assert r3["admitted"] == P1.admit(r3["base_macro_f1"], alone, both)          # the rule decided, nothing else
    assert rep["choice"]["chosen"] == P1.choose_set(rep["choice"]["macro_f1"])
    assert set(rep["final_cards"]) == set(rep["choice"]["macro_f1"]) and set(rep["reliability"]) >= {"A", "B"}
    assert rep["reliability"]["A"]["vague"] == ["c06"] and "B - A" in rep["bootstrap"]
    written = json.loads((tmp_path / "out" / "metrics.json").read_text())
    assert written["round3"]["admitted"] == r3["admitted"]
    assert (tmp_path / "out" / "points_A.csv").read_text().startswith("feature,concept,points")

    def no_more_fitting(*a, **k):
        raise AssertionError("a cached run was fitted again")
    monkeypatch.setattr(E, "cv", no_more_fitting)
    monkeypatch.setattr(E, "fit_model", no_more_fitting)
    again = P1.run_part1(make, y, fold_of, cfg, jobs=2, cache=tmp_path / "cache", out=tmp_path / "out2", split=SPLIT,
                         settings=[1.0], n_boot=20, log=lambda s: None)
    assert again["round3"] == rep["round3"] and again["choice"] == rep["choice"]


def test_the_time_budget_stops_before_a_new_run_and_setups_never_mix(tmp_path):
    make, y, fold_of = toy_maker(30)
    cfg = replace(get_run("p1_opus"), solver="rounded_lr")
    with pytest.raises(P1.Stop):
        P1.run_part1(make, y, fold_of, cfg, cache=tmp_path, out=tmp_path / "out", split=SPLIT, settings=[1.0],
                     budget_s=-1, log=lambda s: None)
    assert not (tmp_path / "out").exists()
    P1.cv_run("B", K.concept_set("B"), make, cfg, fold_of, 1, tmp_path, settings=[1.0], log=lambda s: None)
    with pytest.raises(ValueError):
        P1.cv_run("B", K.concept_set("B"), make, cfg, fold_of, 1, tmp_path, settings=[0.1], log=lambda s: None)
