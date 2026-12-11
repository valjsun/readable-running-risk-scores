"""Part 7's predictions and the final test's guards on toy data: the models rebuilt as their parts built them, cards
loaded from the fit cache and never solved in the final test, predictions the same way for any conversations, the text
baselines, the full report, and the committed-tree guard that records the commit."""

import json
import subprocess
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from pipeline import concepts as K
from pipeline import final_inputs as FI
from pipeline import final_test as F
from pipeline import scoring as S
from pipeline.config import RunConfig
from pipeline.runs import fingerprint
from tests.test_parts import toy_ctx

B = K.concept_set("B")


def test_every_model_is_rebuilt_from_its_parts_design():
    design = RunConfig(**FI.committed("pipeline-card")["design_after"])
    m = FI.card_models(design)
    assert m["card"] == ("card", "part5", "design", design)
    assert m["latest"][3] == replace(design, memory="latest")
    assert (m["keyword_card"][3].reader, m["keyword_card"][3].concept_set) == ("keywords", "A")
    assert m["lr"][3].solver == "lr" and m["rounded_lr"][3].solver == "rounded_lr" and m["set_A"][3].concept_set == "A"
    assert m["part3_run2"][3] == RunConfig(**FI.committed("pipeline-uncertainty")["design_after"])   # part 3's winner
    assert m["part4_run2"][3].memory == "design+position" and m["part5_run3"][3].solver == "fasterrisk"
    roles = {n: r[0] for n, r in m.items()}
    assert sum(r == "ablation" for r in roles.values()) == 12 and roles["latest"] == "baseline"


def test_a_cached_run_is_refused_unless_its_fingerprint_is_the_rebuilt_config(tmp_path, monkeypatch):
    monkeypatch.setattr(FI, "PARTS", tmp_path)
    cfg = RunConfig()
    (tmp_path / "part3").mkdir()
    rec = {"fingerprint": fingerprint(cfg, B, None), "setting": 5, "threshold_end": 0.5, "threshold_5": 0.1,
           "end": {"macro_f1": 0.8}}
    (tmp_path / "part3" / "cv_part3.design.json").write_text(json.dumps(rec))
    assert FI.cv_record("part3", "design", cfg)["setting"] == 5
    with pytest.raises(SystemExit):
        FI.cv_record("part3", "design", replace(cfg, memory="latest"))
    with pytest.raises(SystemExit):
        FI.cv_record("part4", "run2", cfg)                                       # no cached run, and not part 7's


def test_cards_come_from_the_fit_cache_and_are_never_solved_on_friday(tmp_path, monkeypatch):
    monkeypatch.setattr(FI, "FITS", tmp_path / "fits")
    ctx = toy_ctx(tmp_path)
    cfg = replace(ctx.base, solver="rounded_lr", train_labels="reader_hard")
    b = ctx.make_bundle(cfg, B)
    with pytest.raises(SystemExit):
        FI.final_card(cfg, b, 1.0)                                               # not cached: refused
    solved = FI.final_card(cfg, b, 1.0, solve=True)                              # training: fitted and cached
    again = FI.final_card(cfg, b, 1.0)
    assert np.array_equal(again["card"].points, solved["card"].points)
    lr = FI.final_card(replace(cfg, solver="lr"), b, 1.0)                        # deterministic, never cached
    assert lr["lr"] is not None


def test_predictions_are_made_the_same_way_for_any_conversations(tmp_path, monkeypatch):
    monkeypatch.setattr(FI, "FITS", tmp_path / "fits")
    ctx = toy_ctx(tmp_path)
    cfg = replace(ctx.base, solver="rounded_lr", train_labels="reader_hard")
    b = ctx.make_bundle(cfg, B)
    model = FI.final_card(cfg, b, 1.0, solve=True)
    one = FI.running(b, cfg, model)
    each = FI.running(b, cfg, [model] * len(b.y))
    assert all(np.array_equal(a, c) for a, c in zip(one, each)) and len(one) == len(b.y)
    from pipeline import evaluate as E
    assert np.array_equal(one[3], E.running_risk(b.P[3], b.is_sender[3], b.concepts, model, cfg, int(b.conv_ids[3])))
    with pytest.raises(SystemExit):                                              # fold cards: from the cache only
        FI.fold_cards(cfg, b, ctx.fold_of, 1.0)


def toy_text(n=60, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n):
        bad = c % 2
        for i in range(4):
            words = ["hello", "project", "thanks"] + (["passport", "urgent"] if bad and i > 1 else ["paper"])
            text = " ".join(rng.permutation(words))
            rows.append({"conv_id": c, "idx": i, "role": "sender" if i % 2 == 0 else "recipient", "text": text,
                         "n_words": len(text.split())})
    return pd.DataFrame(rows), np.arange(n), np.arange(n) % 2


def test_text_baselines_fit_on_training_and_score_new_conversations():
    msgs, ids, y = toy_text()
    folds = {int(c): int(c) % 5 for c in ids}
    t = FI.text_training(msgs, ids, y, folds)
    assert set(t) == {"bow_full", "bow_last_sender", "length_only", "short_keyword_rule"}
    assert t["bow_full"]["oof"].shape == (60,) and t["short_keyword_rule"]["oof_flags"].shape == (60,)
    new, new_ids, _ = toy_text(20, seed=1)
    scores = FI.text_scores(msgs, ids, y, new, new_ids, {n: {"C": t[n]["C"]} for n in FI.TEXT})
    assert scores["bow_full"].shape == (20,) and scores["short_keyword_rule"].dtype == bool
    assert scores["bow_full"][1::2].mean() > scores["bow_full"][0::2].mean()


def test_the_full_report_has_every_part():
    y = np.arange(40) % 2
    run = [np.r_[0.1, 0.9 if t else 0.2] for t in y]
    frozen = {"design": {"alarm": "first_crossing"}, "threshold_end": 0.5, "threshold_5": 0.5, "band_width": 0.1,
              "widths": {"0.0": 0.0}, "judge": {"full": 67.0, "first5": 47.5, "matched": {"full": 86.0, "first5": 96.0}},
              "models": {n: {"threshold_end": 0.5, "threshold_5": 0.5, "threshold_alarm": 0.5}
                         for n in ("latest", "lr", "keyword_card", "rounded_lr", "set_A")},
              "text": {"bow_full": {"threshold": 0.5}}}
    preds = {"card": run, "latest": run, "lr": run, "keyword_card": run, "rounded_lr": run,
             "ablation": {"set_A": run}, "text": {"bow_full": y * 0.9, "short_keyword_rule": y.astype(bool)},
             "references": {"opus_judge": {"score": y * 90.0, "cut": 67.0}},
             "judge": {"first5": y * 97.0, "full": y * 90.0}}
    rep = S.full_report(y, preds, frozen, n_boot=50)
    assert set(rep) >= {"card", "judge_early", "references", "bars", "baselines", "ablation", "comparisons"}
    assert set(rep["ablation"]) == {"set_A", "part6_two_in_a_row"} and "card - opus_judge" in rep["comparisons"]
    assert rep["baselines"]["latest"]["after_5_macro_f1"] == 1.0 and rep["bars"]["1_history"]["diff"] == 0.0


def test_the_final_test_runs_only_from_a_committed_tree_and_records_the_commit(tmp_path):
    def git(*a):
        return subprocess.run(["git", *a], cwd=tmp_path, capture_output=True, text=True, check=True).stdout
    git("init", "-q")
    git("config", "user.email", "toy@example.invalid")
    git("config", "user.name", "toy")
    (tmp_path / "pipeline").mkdir()
    (tmp_path / "pipeline" / "a.py").write_text("x = 1\n")
    git("add", ".")
    git("commit", "-q", "-m", "toy")
    state = F.git_state(tmp_path)
    assert state["commit"] == git("rev-parse", "HEAD").strip() and state["tree_clean"]
    (tmp_path / "data.txt").write_text("untracked data is fine\n")
    assert F.git_state(tmp_path)["tree_clean"]
    (tmp_path / "pipeline" / "b.py").write_text("y = 2\n")                     # untracked code: refused
    with pytest.raises(SystemExit):
        F.git_state(tmp_path)
    (tmp_path / "pipeline" / "b.py").unlink()
    (tmp_path / "pipeline" / "a.py").write_text("x = 2\n")                     # a changed tracked file: refused
    with pytest.raises(SystemExit):
        F.git_state(tmp_path)


def test_the_exploration_records_uncommitted_paths_instead_of_refusing(tmp_path):
    def git(*a):
        return subprocess.run(["git", *a], cwd=tmp_path, capture_output=True, text=True, check=True).stdout
    git("init", "-q")
    git("config", "user.email", "toy@example.invalid")
    git("config", "user.name", "toy")
    (tmp_path / "pipeline").mkdir()
    (tmp_path / "pipeline" / "a.py").write_text("x = 1\n")
    git("add", ".")
    git("commit", "-q", "-m", "toy")
    (tmp_path / "pipeline" / "b.py").write_text("y = 2\n")
    state = F.git_state(tmp_path, strict=False)
    assert not state["tree_clean"] and state["uncommitted"] == ["pipeline/b.py"]
    with pytest.raises(SystemExit):
        F.main(["explore"])                                                      # it must be called post hoc


def test_the_judges_brier_reads_its_risk_as_a_probability():
    y = np.array([1, 1, 0, 0])
    s = F.judge_scores(y, [90, 60, 40, 0], 50.0)
    assert s["brier"] == pytest.approx((0.1 ** 2 + 0.4 ** 2 + 0.4 ** 2 + 0.0) / 4)
    assert s["auroc"] == 1.0 and s["macro_f1"] == 1.0 and (s["caught"], s["false_alarms"]) == (1.0, 0.0)
    tie = F.judge_scores(np.array([1, 0]), [50.0, 49.9], 50.0)                  # a risk at the cut is flagged
    assert (tie["caught"], tie["false_alarms"]) == (1.0, 0.0)
    v = F.verdict_scores(np.array([1, 1, 0, 0]), [True, False, True, False])
    assert v["malicious_f1"] == pytest.approx(0.5) and v["accuracy"] == 0.5 and v["false_alarms"] == 0.5
    with pytest.raises(SystemExit):
        F.main(["added-after-test"])                                           # it must be called post hoc


def test_paired_shares_use_the_final_tests_resamples_and_add_caught_and_false_alarms():
    from pipeline.evaluate import paired_bootstrap

    rng = np.random.default_rng(3)
    y = np.r_[np.ones(30, int), np.zeros(26, int)]
    card = np.where(y == 1, rng.random(56) < 0.8, rng.random(56) < 0.15)
    other = np.where(y == 1, rng.random(56) < 0.6, rng.random(56) < 0.3)
    flags = {"card": card, "other": other}
    idx = F.resamples(len(y), 200, 0)
    assert (idx[0] == np.random.default_rng(0).integers(0, 56, 56)).all()      # the earlier pilots' first draw
    new = F.paired_shares(y, flags, [("card", "other")], idx)["card - other"]
    _, old = paired_bootstrap(y, {m: (f.astype(float), f) * 2 for m, f in flags.items()}, [("card", "other")],
                              n_boot=200)
    assert new["macro_f1"] == old["card - other"]["macro_f1_end"]           # the same resamples give the same numbers
    y4 = np.array([1, 1, 0, 0])                                               # by hand, on two resamples
    a, b = np.array([True, True, True, False]), np.array([True, False, False, False])
    d = F.paired_shares(y4, {"a": a, "b": b}, [("a", "b")], np.array([[0, 1, 2, 3], [0, 0, 2, 2]]))["a - b"]
    assert d["caught"]["diff"] == 0.5 and d["false_alarms"]["diff"] == 0.5    # caught 1 - 0.5, false alarms 0.5 - 0
    assert d["caught"]["ci"] == pytest.approx([0.0125, 0.4875]) and d["caught"]["share_above_0"] == 0.5
    assert d["false_alarms"]["ci"] == pytest.approx([0.5125, 0.9875]) and d["false_alarms"]["share_above_0"] == 1.0


def test_table1_flags_give_the_full_reports_numbers_back_for_every_row():
    y = np.arange(40) % 2
    card = [np.r_[0.1, 0.9 if t else 0.2] for t in y]
    latest = [np.r_[0.6, 0.3] if t else np.r_[0.2, 0.55] for t in y]           # rises then falls; benign ends at 0.55
    frozen = {"design": {"alarm": "first_crossing"}, "threshold_end": 0.5, "threshold_5": 0.5, "band_width": 0.1,
              "widths": {"0.0": 0.0}, "judge": {"full": 67.0, "first5": 47.5, "matched": {"full": 86.0, "first5": 96.0}},
              "models": {**{n: {"threshold_end": 0.5, "threshold_5": 0.5, "threshold_alarm": 0.5}
                            for n in ("keyword_card", "lr", "rounded_lr")},
                         "latest": {"threshold_end": 0.58, "threshold_5": 0.5, "threshold_alarm": 0.5}},
              "text": {"bow_full": {"threshold": 0.5}}}
    raw = (y == 1) | (np.arange(40) % 5 == 0)
    running = {"card": card, "latest": latest, "keyword_card": card, "lr": card, "rounded_lr": latest}
    text = {"bow_full": y * 0.9, "short_keyword_rule": np.ones(40, bool)}
    refs = {"opus_judge": {"score": y * 90.0, "cut": 67.0, "raw": raw}}
    rep = S.full_report(y, {**running, "text": text, "references": refs}, frozen, n_boot=20)
    want = F.committed_shares(rep, {"raw_verdicts": {"opus_judge": F.verdict_scores(y, raw)}})
    rows = F.table1_flags(y, running, text, refs, frozen)
    assert set(rows) == set(want) == {"card", "latest", "latest_end_threshold_first_crossing",
                                      "latest_end_threshold_end", "keyword_card", "lr", "rounded_lr", "bow_full",
                                      "short_keyword_rule", "opus_judge", "opus_judge_raw_verdict"}
    for name, w in want.items():
        got = F.shares(y, rows[name][1])
        assert all(got[k] == pytest.approx(v) for k, v in w.items()), name
    assert rows["latest"][1].all()                                            # 0.5: both cross
    assert (rows["latest_end_threshold_first_crossing"][1] == (y == 1)).all()   # 0.58: only the 0.6 crosses
    assert not rows["latest_end_threshold_end"][1].any()                      # neither end risk reaches 0.58
    assert rows["opus_judge_raw_verdict"][0] is None and (rows["opus_judge_raw_verdict"][1] == raw).all()
    with pytest.raises(SystemExit):
        F.main(["paired-rates"])                                              # it must be called post hoc


def test_the_card_judge_gap_within_each_ambiguity_level():
    from pipeline import explore as X
    y = np.array([1, 0] * 30)
    levels = np.array([1] * 20 + [2] * 20 + [3] * 20)
    card = y.astype(bool).copy()
    card[40:] = ~card[40:]                                  # the card is right at levels 1-2, wrong at level 3
    judge = np.where(y == 1, 90.0, 10.0)                     # the judge is right everywhere
    by = X.by_level(y, levels, card.astype(float), card, judge, 67.0, n_boot=200)
    assert set(by) == {"1", "2", "3", "all"} and by["1"]["conversations"] == 20
    assert by["1"]["card_minus_judge"]["diff"] == 0.0 and by["3"]["card_minus_judge"]["diff"] == -1.0
    assert by["3"]["card"]["false_alarms"] == 1.0 and by["all"]["judge"]["macro_f1"] == 1.0


def test_two_independent_groups_with_intervals():
    from pipeline import explore as X
    y = np.array([1, 0] * 50)
    pred = y.astype(bool).copy()
    in_a = np.zeros(100, bool)
    in_a[:20] = True
    pred[20:40] = ~pred[20:40]                              # group b is wrong on 20 of its 80
    g = X.two_groups(y, pred, in_a, n_boot=200)
    assert g["a"]["conversations"] == 20 and g["a"]["macro_f1"] == 1.0 and g["b"]["macro_f1"] < 1.0
    assert g["a_minus_b"]["diff"] > 0 and g["a"]["ci"][0] <= g["a"]["macro_f1"] <= g["a"]["ci"][1]


def test_the_missed_clear_attacks_profile():
    from pipeline import explore as X
    assert X.points_needed(-10.0, 1.87222, 0.5153020456542003) == 11
    y = np.array([1, 1, 1, 1, 0, 1])
    levels = np.array([1, 1, 1, 1, 1, 2])
    caught = np.array([True, True, False, False, False, False])
    kinds = ["ge2", "sofar", "breadth"]
    fired = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 0], [0, 0, 0], [1, 1, 1], [1, 1, 1]])
    r_star = np.array([0.9, 0.8, 0.4, 0.2, 0.1, 0.3])
    prof = X.missed_clear_attacks(y, levels, caught, r_star, r_star, 0.5, 0.11, fired, kinds, [3, 4, 4],
                                  judge_caught=np.array([1, 1, 1, 0, 0, 1], bool))
    m = prof["missed"]                                       # the two clear attacks not caught (r_star 0.4 and 0.2)
    assert m["conversations"] == 2 and m["no_concept_seen_twice"] == 2 and m["no_card_feature_at_all"] == 1
    assert m["mean_points_on_yes_no_labels"] == 2.0 and m["mean_gap_below_threshold"] == pytest.approx(0.2)
    assert m["within_the_band"] == 1 and m["judge_caught"] == 1 and prof["caught"]["two_request_types"] == 1
    with pytest.raises(SystemExit):
        F.main(["explore-missed"])
