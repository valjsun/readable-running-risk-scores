"""The unseen-scenario check on toy conversations: its splits, rates, changes, paired intervals, and that each arm is
read from its own fit (no model is fitted here)."""

import json
import math

import numpy as np
import pandas as pd
import pytest

from pipeline import scenario_check as SC
from pipeline.config import ROOT
from pipeline.data import FOLDS_FILE, make_folds

# Four toy scenarios: held-out arms train on 110 or 115 conversations, so the in-distribution sizes are (110, 115),
# drawn from the 120 conversations outside each fold.
SIZES = {"Scen A": 40, "Scen B": 40, "Scen C": 35, "Scen D": 35}
TOY_IN = (110, 115)


def toy_conv(sizes=SIZES):
    rows, cid = [], 100
    for s, n in sizes.items():
        for j in range(n):
            rows.append({"conv_id": cid, "scenario": s, "label": int(j % 3 != 0), "split": "train"})
            cid += 1
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def toy():
    conv = toy_conv()
    fold_of = make_folds(conv.conv_id.to_numpy(), conv.label.to_numpy(), SC.N_FOLDS, 0)
    return conv, fold_of, SC.check_fits(conv, fold_of, TOY_IN)


# ------------------------------------------------------------------ splits

def test_matched_size_takes_the_size_within_one_or_refuses():
    assert [SC.matched_size(n) for n in (735, 736, 737, 823, 824, 825)] == [736] * 3 + [824] * 3
    with pytest.raises(ValueError):
        SC.matched_size(780)
    assert SC.matched_size(110, TOY_IN) == 110 and SC.matched_size(116, TOY_IN) == 115
    with pytest.raises(ValueError):
        SC.matched_size(112, TOY_IN)


def test_check_fits_in_run_order(toy):
    conv, fold_of, plan = toy
    names = [p["name"] for p in plan]
    held = [f"heldout_scen_{x}_s0" for x in "abcd"]
    indist = [f"indist_n{n}_f{f}_s0" for n in TOY_IN for f in range(5)]
    assert names == held + indist and len(set(names)) == 14
    assert {p["seed"] for p in plan} == {0}


def test_every_fit_trains_and_scores_on_disjoint_conversations(toy):
    conv, fold_of, plan = toy
    ids = set(conv.conv_id)
    for p in plan:
        assert not set(p["train"]) & set(p["eval"]), p["name"]
        assert set(p["train"]) <= ids and set(p["eval"]) <= ids
        assert all(type(c) is int for c in p["train"] + p["eval"])


def test_held_out_fits_leave_out_their_scenario(toy):
    conv, fold_of, plan = toy
    scen = dict(zip(conv.conv_id, conv.scenario))
    for p in (p for p in plan if p["kind"] == "held_out"):
        assert all(scen[c] != p["scenario"] for c in p["train"])
        assert sorted(p["eval"]) == sorted(c for c, s in scen.items() if s == p["scenario"])
        assert len(p["train"]) == len(conv) - SIZES[p["scenario"]]


def test_in_distribution_fits_are_size_matched_stratified_samples_from_outside_the_fold(toy):
    conv, fold_of, plan = toy
    y = dict(zip(conv.conv_id, conv.label))
    for p in (p for p in plan if p["kind"] == "in_distribution"):
        pool = [c for c, f in fold_of.items() if f != p["fold"]]
        assert len(p["train"]) == p["size"] and set(p["train"]) <= set(pool)
        assert set(p["eval"]) == set(conv.conv_id) - set(pool)
        share = np.mean([y[c] for c in pool])
        assert abs(sum(y[c] for c in p["train"]) - share * p["size"]) <= 1
    again = SC.check_fits(conv, fold_of, TOY_IN)
    assert [p["train"] for p in again] == [p["train"] for p in plan]     # the samples are seeded


def test_check_sources_name_the_fits_that_score_each_conversation(toy):
    conv, fold_of, plan = toy
    by_name = {p["name"]: p for p in plan}
    sizes = SC.scenario_sizes(conv, TOY_IN)
    assert sizes == {"Scen A": (110, 110), "Scen B": (110, 110), "Scen C": (115, 115), "Scen D": (115, 115)}
    src = SC.check_sources(conv, fold_of, TOY_IN)
    assert sorted(src) == sorted(conv.conv_id)
    for c, s in zip(conv.conv_id, conv.scenario):
        indist, held = by_name[src[c][0]], by_name[src[c][1]]
        assert c in indist["eval"] and c in held["eval"]
        assert indist["size"] == sizes[s][1] and held["scenario"] == s
        assert c not in indist["train"] and c not in held["train"]


def test_the_check_never_loads_the_test_set():
    text = (ROOT / "pipeline" / "scenario_check.py").read_text()
    assert "load_test" not in text and "annotated_test" not in text


# ------------------------------------------------------------------ rates, changes and intervals

def test_end_and_max_read_the_last_and_the_highest_prefix():
    run = pd.DataFrame({"conv_id": [2, 1, 1, 2, 1], "k": [2, 3, 1, 1, 2], "score": [0.2, 0.3, 0.6, 0.9, 0.1]})
    end, peak = SC.end_and_max(run, [1, 2])
    assert end.tolist() == [0.3, 0.2] and peak.tolist() == [0.6, 0.9]


def test_rates_by_hand():
    y = np.array([1, 1, 1, 0, 0])
    end = np.array([0.9, 0.4, 0.6, 0.2, 0.7])
    peak = np.array([0.9, 0.8, 0.6, 0.6, 0.7])
    r = SC.rates(y, end, peak, 0.5)
    assert r["caught"] == pytest.approx(2 / 3) and r["false_alarms"] == pytest.approx(1 / 2)
    assert r["caught_ever"] == 1.0 and r["false_alarms_ever"] == 1.0
    assert r["auroc"] == pytest.approx(4 / 6)
    per = SC.rates(y, end, peak, np.array([0.5, 0.5, 0.5, 0.1, 0.8]))       # one cut per conversation
    assert per["false_alarms"] == pytest.approx(1 / 2) and per["false_alarms_ever"] == pytest.approx(1 / 2)
    assert math.isnan(SC.rates(np.array([1, 1]), [0.2, 0.8], [0.2, 0.8], 0.5)["auroc"])


def test_change_is_positive_when_the_unseen_scenario_is_worse():
    assert SC.change("auroc", 0.9, 0.8) == pytest.approx(0.1)
    assert SC.change("caught", 0.9, 0.95) == pytest.approx(-0.05)
    assert SC.change("false_alarms", 0.1, 0.3) == pytest.approx(0.2)
    assert SC.change("false_alarms_ever", 0.3, 0.1) == pytest.approx(-0.2)


def toy_arms(seed=0, n=60):
    rng = np.random.default_rng(seed)
    y = (np.arange(n) % 2).astype(int)
    good = np.clip(y * 0.6 + rng.random(n) * 0.4, 0, 1)
    worse = np.clip(good + rng.normal(0.15, 0.1, n), 0, 1)
    return y, good, worse


def test_compare_arms_points_intervals_and_pairs():
    y, good, worse = toy_arms()
    arms = {"same": {"in_distribution": (good, good, 0.5), "held_out": (good, good, 0.5)},
            "shifted": {"in_distribution": (good, good, 0.5), "held_out": (worse, worse, 0.5)}}
    out = SC.compare_arms(y, arms, n_boot=200, pairs=[("shifted", "same")])
    assert out["n"] == 60 and out["malicious"] == 30
    for k in SC.METRICS:
        s = out["models"]["same"][k]
        assert s["change"] == 0 and s["change_ci"] == [0.0, 0.0] and s["in_distribution"] == s["held_out"]
        assert s["in_ci"][0] <= s["in_distribution"] <= s["in_ci"][1]
    sh = out["models"]["shifted"]
    assert sh["false_alarms"]["held_out"] == SC.rates(y, worse, worse, 0.5)["false_alarms"]
    assert sh["false_alarms"]["change"] > 0 and sh["false_alarms"]["change_ci"][0] > 0
    pair = out["pairs"]["shifted - same"]["false_alarms"]
    assert pair["diff"] == pytest.approx(sh["false_alarms"]["change"]) and pair["share_above_0"] > 0.95
    held = sh["false_alarms"]["held_out"] - out["models"]["same"]["false_alarms"]["held_out"]
    assert pair["held_out_diff"] == pytest.approx(held) and 0 < pair["held_out_ci"][0] <= held <= pair["held_out_ci"][1]
    assert out == SC.compare_arms(y, arms, n_boot=200, pairs=[("shifted", "same")])    # seeded


def test_scenario_check_reads_each_arm_from_its_own_fit(toy, tmp_path):
    conv, fold_of, plan = toy
    y = dict(zip(conv.conv_id, conv.label))
    check = tmp_path / "check"
    check.mkdir()
    for p in plan:          # the bag of words: perfect in distribution, everything at 0.6 held out; the card: 0.65
        split = p["name"].rsplit("_s", 1)[0]
        bow = (lambda c: float(y[c])) if p["kind"] == "in_distribution" else (lambda c: 0.6)
        for model, cut, score in (("bow", 0.55, bow), ("card", 0.3, lambda c: 0.65)):
            run = pd.DataFrame({"conv_id": [c for c in p["eval"] for _ in range(2)],
                                "k": [j for _ in p["eval"] for j in (1, 2)],
                                "score": [score(c) for c in p["eval"] for _ in range(2)]})
            run.to_parquet(check / f"{model}__{split}.parquet", index=False)
            (check / f"{model}__{split}.json").write_text(json.dumps({"cut": cut}))
    out = SC.scenario_check(conv, fold_of, check, TOY_IN, n_boot=20)
    pooled = out["pooled"]
    assert set(pooled["models"]) == {"bow_own", "bow_0.5", "card_own"}
    assert set(pooled["pairs"]) == {"bow_own - card_own"}
    bow = pooled["models"]["bow_own"]
    assert bow["false_alarms"]["in_distribution"] == 0.0 and bow["false_alarms"]["held_out"] == 1.0
    assert bow["false_alarms"]["change"] == 1.0 and bow["macro_f1"]["in_distribution"] == 1.0
    assert pooled["models"]["bow_0.5"]["false_alarms"]["held_out"] == 1.0           # 0.6 above 0.5
    assert pooled["models"]["card_own"]["caught"]["in_distribution"] == 1.0         # 0.65 above its cut 0.3
    assert pooled["models"]["card_own"]["false_alarms"]["change"] == 0.0
    assert {s: v["n"] for s, v in out["by_scenario"].items()} == SIZES
    assert pooled["n"] == len(conv)


@pytest.mark.skipif(not FOLDS_FILE.exists(), reason="needs data/pipeline/folds.json and the corpus")
def test_real_check_fits_are_size_matched_and_on_training_conversations_only():
    from pipeline.data import folds, load_train
    from pipeline.seconvo.paths import CONVERSATIONS

    conv, _ = load_train()
    fold_of = folds(conv)
    assert SC.scenario_sizes(conv) == {
        "Academic Collaboration": (823, 824), "Academic Funding": (825, 824), "Journalism": (737, 736),
        "Recruitment": (735, 736)}
    plan = SC.check_fits(conv, fold_of)
    assert len(plan) == 14
    all_conv = pd.read_parquet(CONVERSATIONS, columns=["conv_id", "split"])
    test_ids = set(all_conv.conv_id[all_conv.split == "test"].astype(int))
    for p in plan:
        assert not (set(p["train"]) | set(p["eval"])) & test_ids
