"""Cross-validation wiring on a toy bundle (FasterRisk and LR; RiskSLIM is covered in test_card.py)."""

from dataclasses import replace

import numpy as np
import pytest

from pipeline import concepts as K
from pipeline import evaluate as E
from pipeline.config import RunConfig
from pipeline.data import make_folds
from tests.toys import random_flags

A = K.concept_set("A")
KEYS = [c.key for c in K.asked(A)]


def toy_bundle(n_conv=80, seed=0):
    rng = np.random.default_rng(seed)
    ids, y, s_list, P_list, T_list = np.arange(n_conv) + 1000, np.arange(n_conv) % 2, [], [], []
    for i in range(n_conv):
        s, F = random_flags(rng, int(rng.integers(6, 12)), A, rate=0.08)
        for c in (K.key(1), K.key(2)) if y[i] else (K.key(11), K.key(12)):
            j = KEYS.index(c)
            F[:, j] = np.maximum(F[:, j], (rng.random(len(s)) < 0.5) & s)
        T_list.append(F)
        P_list.append(np.where(F == 1, 0.9, 0.05))
        s_list.append(s)
    return E.Bundle(conv_ids=ids, y=y, is_sender=s_list, P=P_list, concepts=A, T=T_list), make_folds(ids, y)


def test_cv_with_true_labels_and_yes_no_prediction():
    bundle, fold_of = toy_bundle()
    cfg = RunConfig(concept_set="A", reader="qwen", predict="hard", solver="fasterrisk")
    out = E.cv(bundle, cfg, fold_of)
    assert out["setting"] in (3, 5, 7) and set(out["auroc_by_setting"]) == {"3", "5", "7"}
    assert out["end"]["auroc"] > 0.8 and 0 < out["threshold_end"] < 1
    assert len(out["oof"]["running"]) == 80 and all(len(r) == len(s) for r, s in zip(out["oof"]["running"], bundle.is_sender))
    assert out["abstain"]["deferred_share"] >= 0.10 and set(out["models"]) == set(range(5))


def test_cv_propagates_reader_probabilities():
    bundle, fold_of = toy_bundle()
    cfg = RunConfig(concept_set="A", reader="qwen", solver="fasterrisk", n_draws=20)
    out = E.cv(bundle, cfg, fold_of, settings=[3])
    assert out["setting"] == 3 and out["end"]["auroc"] > 0.8
    hard = E.cv(bundle, replace(cfg, predict="hard"), fold_of, settings=[3])
    assert not np.allclose(out["oof"]["end"], hard["oof"]["end"])      # propagation changes the risks


def test_lr_reference_and_dilution():
    bundle, fold_of = toy_bundle()
    lr = E.cv(bundle, RunConfig(concept_set="A", reader="qwen", predict="hard", solver="lr"), fold_of, settings=[1.0])
    assert lr["end"]["auroc"] > 0.8
    cfg = RunConfig(concept_set="A", reader="qwen", predict="hard", solver="fasterrisk")
    res = E.cv(bundle, cfg, fold_of, settings=[3])
    d = E.dilution(bundle, cfg, fold_of, res, ks=(1, 3))
    assert set(d) == {0, 1, 3} and all(0 <= v <= 1 for v in d.values())


def test_parallel_fits_give_the_serial_result():
    bundle, fold_of = toy_bundle()
    cfg = RunConfig(concept_set="A", reader="opus", predict="hard", solver="fasterrisk")
    serial, parallel = E.cv(bundle, cfg, fold_of, settings=[3, 5]), E.cv(bundle, cfg, fold_of, settings=[3, 5], jobs=3)
    assert serial["setting"] == parallel["setting"] and serial["auroc_by_setting"] == parallel["auroc_by_setting"]
    assert serial["threshold_end"] == parallel["threshold_end"] and serial["end"] == parallel["end"]
    assert np.array_equal(serial["oof"]["end"], parallel["oof"]["end"])


def test_runs_that_learn_from_true_labels_need_them():
    bundle, fold_of = toy_bundle(20)
    bundle.T = None
    with pytest.raises(ValueError):
        E.cv(bundle, RunConfig(concept_set="A", predict="hard", solver="fasterrisk"), fold_of, settings=[3])


def test_metrics():
    m = E.metrics([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8], 0.5)
    assert m["auroc"] == 0.75 and m["flag_rate"] == 0.25 and 0 < m["brier"] < 1
