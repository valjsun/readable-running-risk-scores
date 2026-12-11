"""Parts 3-6 on toy conversations: the rules, the graded levels, the fit cache, the token estimates, the judge's
threshold, and each part end to end (rounded-LR card, few draws, small bootstrap; RiskSLIM is in test_card.py)."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from pipeline import concepts as K
from pipeline import evaluate as E
from pipeline import memory
from pipeline import parts as PT
from pipeline import uncertainty as U
from pipeline.config import RunConfig
from pipeline.data import make_folds
from tests.toys import random_flags

B = K.concept_set("B")
VAGUE = ["c06", "c09"]


def test_a_run_replaces_the_design_only_by_the_margin():
    assert PT.replaces_design(0.80, {"run1": 0.805, "run2": 0.79}) is None
    assert PT.replaces_design(0.80, {"run1": 0.81, "run2": 0.83}) == "run2"           # the best one
    assert PT.replaces_design(0.80, {"run1": 0.83, "run2": 0.83}) == "run1"           # ties: the earlier name
    assert PT.replaces_design(0.80, {"run1": 0.85, "run2": 0.82}, qualifies={"run1": False, "run2": True}) == "run2"
    assert PT.dilution_ok({"1": 0.9, "2": 0.8}, {"1": 0.85, "2": 0.85}, ks=(1, 2))      # mean 0.85 vs 0.85
    assert not PT.dilution_ok({1: 0.9, 2: 0.7}, {1: 0.85, 2: 0.85}, ks=(1, 2))
    assert PT.brier_stop(0.111, 0.110) and not PT.brier_stop(0.110, 0.110)


def test_graded_levels_add_fixed_columns_with_the_concepts_sign_and_group():
    asked = [c.key for c in K.asked(B)]
    rng = np.random.default_rng(0)
    P = rng.random((6, len(asked)))
    concepts, (Pg,), (Tg,) = U.graded_bundle(B, [P], [np.round(P)], VAGUE)
    extra = [c for c in concepts if K.GRADE_SEP in c.key]
    assert [c.key for c in extra] == ["c06~maybe", "c06~clearly", "c09~maybe", "c09~clearly"]
    j = asked.index("c06")
    assert np.array_equal(Pg[:, len(asked)], P[:, j] > 0.3) and np.array_equal(Pg[:, len(asked) + 1], P[:, j] > 0.7)
    assert np.array_equal(Tg[:, len(asked):], Pg[:, len(asked):]) and U.fixed_columns(concepts) == 4
    s = np.array([i % 2 == 0 for i in range(6)])
    X, info = memory.features(np.round(Pg).astype(int), s, concepts)
    lb, ub = memory.bounds(info, concepts)
    graded = [i for i, f in enumerate(info) if f.concept and K.GRADE_SEP in f.concept]
    sign = {c.key: c.sign for c in B}
    assert all((lb[i] >= 0) == (sign[K.base_key(info[i].concept)] == 1) for i in graded)
    group_of = {i: g for g in memory.groups(info) for i in g}
    c06 = [i for i, f in enumerate(info) if f.kind in memory.MEMORY_KINDS and K.base_key(f.concept) == "c06"]
    assert len({id(group_of[i]) for i in c06}) == 1                     # one version per concept, levels included


def test_graded_levels_leave_the_other_concepts_draws_alone():
    asked = [c.key for c in K.asked(B)]
    rng = np.random.default_rng(1)
    s = np.array([i % 2 == 0 for i in range(8)])
    P = rng.random((8, len(asked))) * 0.6
    concepts, (Pg,), _ = U.graded_bundle(B, [P], [P], VAGUE)
    base_names = {f"any_{c.name}" for c in K.asked(B)}

    def risk_of(X, info):                       # uses only the set's own "so far" features
        pos = [k for k, f in enumerate(info) if f.name in base_names]
        return X[..., pos].sum(axis=-1) / len(pos)

    a, _ = U.propagate(P, s, B, risk_of, 200, U.rng_for(7))
    b, _ = U.propagate(Pg, s, concepts, risk_of, 200, U.rng_for(7))
    assert np.array_equal(a, b)


def toy_ctx(tmp_path, n_conv=40, seed=0):
    rng = np.random.default_rng(seed)
    keys = [c.key for c in K.asked(B)]
    ids, y, data = np.arange(n_conv) + 3000, np.arange(n_conv) % 2, []
    for i in range(n_conv):
        s, F = random_flags(rng, int(rng.integers(6, 11)), B, rate=0.08)
        for c in (K.key(1), K.key(2), "c06") if y[i] else (K.key(11), K.key(12)):
            F[:, keys.index(c)] = np.maximum(F[:, keys.index(c)], (rng.random(len(s)) < 0.5) & s)
        P = np.where(F == 1, rng.uniform(0.55, 0.95, F.shape), rng.uniform(0.0, 0.45, F.shape)) * (F >= 0)
        data.append((s, F.astype(float), P))

    def make(cfg, concepts):                    # like run_cv.bundle_for: Opus labels only when the card learns from them
        T, P = [d[1] for d in data], [d[2] for d in data]
        if cfg.graded_vague:
            concepts, P, T = U.graded_bundle(concepts, P, T, VAGUE)
        return E.Bundle(conv_ids=ids, y=y, is_sender=[d[0] for d in data], P=P, concepts=list(concepts),
                        T=T if cfg.train_labels == "opus" else None)

    judge = {"risk": {int(c): float(80 if y[k] else 20) + (k % 3) for k, c in enumerate(ids)}, "threshold": 50.0,
             "risk_first5": {int(c): float(60 if y[k] else 40) + (k % 5) for k, c in enumerate(ids)},
             "threshold_first5": 62.0}
    tokens = {"card": {int(c): 1000.0 for c in ids}, "judge": {int(c): 3000.0 for c in ids}}
    costs = {"card": {int(c): TOY_READER for c in ids}, "judge": {int(c): TOY_JUDGE for c in ids},
             "by_key": toy_by_key(ids, [d[0] for d in data])}
    return PT.Ctx(make_bundle=make, y=y, fold_of=make_folds(ids, y), jobs=2, cache=tmp_path / "cache",
                  fits=tmp_path / "fits", results=tmp_path / "results", part1_cache=None,
                  base=replace(RunConfig(), solver="rounded_lr", n_draws=20),
                  settings={"rounded_lr": [1.0], "lr": [1.0], "fasterrisk": [3]}, n_boot=20, certificate=False,
                  judge=judge, tokens=tokens, costs=costs, log=lambda s: None)


TOY_READER = {"pass_calls": 8, "pass_tokens": 20_000, "pass_usd": 0.002, "pass_questions": 90,
              "reask_calls": 4, "reask_tokens": 1_000, "reask_usd": 0.0001}
TOY_JUDGE = {"full_reads": 1, "full_input": 2_000.0, "full_output": 250.0,
             "running_reads": 8, "running_input": 9_000.0, "running_output": 2_000.0}
TOY_JUDGE_USD = (2_000 * 4 + 250 * 20) / 1e6                              # one full read at $4 / $20 per 1M tokens


def toy_by_key(ids, is_sender):
    """A per-key usage table: 10 tokens ($1e-6) per question asked of each message's role, and one re-ask of
    concept 1 (4 tokens) on each conversation's first message."""
    rows = []
    for c, s in zip(ids, is_sender):
        for i, sender in enumerate(s):
            rows += [(int(c), i, q.key, "pass", 10.0, 1e-6) for q in K.asked(B, "sender" if sender else "recipient")]
        rows.append((int(c), 0, K.key(1), "reask", 4.0, 4e-7))
    return pd.DataFrame(rows, columns=["conv_id", "idx", "key", "source", "tokens", "usd"])


def test_the_fit_cache_reuses_cards_and_gives_the_same_result(tmp_path, monkeypatch):
    ctx = toy_ctx(tmp_path)
    cfg = ctx.base
    b = ctx.make_bundle(cfg, B)
    first = E.cv(b, cfg, ctx.fold_of, settings=[1.0], fit_cache=tmp_path / "fits")
    monkeypatch.setattr(E, "fit_model", lambda *a, **k: (_ for _ in ()).throw(AssertionError("fitted again")))
    again = E.cv(b, cfg, ctx.fold_of, settings=[1.0], fit_cache=tmp_path / "fits")
    assert np.array_equal(first["oof"]["end"], again["oof"]["end"]) and first["end"] == again["end"]
    hard = E.cv(b, replace(cfg, predict="hard"), ctx.fold_of, settings=[1.0], fit_cache=tmp_path / "fits")
    assert hard["setting"] == 1.0                                       # same training: the cached cards serve it


def test_parts_3_to_6_end_to_end_on_toy_conversations(tmp_path):
    ctx = toy_ctx(tmp_path)
    r3 = PT.part3(ctx)
    gains = r3["decision"]["gains"]
    assert r3["decision"]["winner"] == PT.replaces_design(r3["decision"]["design_macro_f1"],
                                                          {n: r3["decision"]["design_macro_f1"] + g for n, g in gains.items()})
    assert set(r3["runs"]) == {"design", "run1", "run2", "run3", "pilot_ref"} and r3["replay_part1"] is None
    assert r3["runs"]["run3"]["change"] == {"graded_vague": [False, True]}
    r4 = PT.part4(ctx)
    assert all("dilution" in r for r in r4["runs"].values()) and set(r4["decision"]["qualifies"]) == {"run1", "run2", "run3", "run4"}
    r5 = PT.part5(ctx)
    assert r5["decision"].startswith("prices only") and "run3 - run1" in r5["prices"] and r5["certificate_check"] is None
    r6 = PT.part6(ctx)
    assert set(r6["runs"]) == {"design", "run1_no_abstention", "run2_two_in_a_row"}
    assert len(r6["review_curve"]) == len(PT.SHARES) and len(r6["pretend_expert"]) == len(PT.EXPERT_SHARES)
    assert "ESTIMATES" in r6["cascade"]["token_note"] and r6["cascade"]["curve"][0]["deferral_rate"] == 0.0
    for row in r6["cascade"]["curve"]:              # the reader for everyone, plus the judge's full read when deferred
        assert row["usd_per_conversation"] == pytest.approx(0.0021 + row["deferral_rate"] * TOY_JUDGE_USD)
    catch, end = r6["early_catch"]["card"], r6["runs"]["run1_no_abstention"]
    longest = max(len(s) for s in ctx.make_bundle(ctx.base, B).is_sender)        # toy conversations: 6-10 messages
    assert [r["message"] for r in catch] == list(range(1, longest + 1))
    assert all(a["flagged_malicious"] <= b["flagged_malicious"] and a["flagged_benign"] <= b["flagged_benign"]
               for a, b in zip(catch, catch[1:]))
    assert (catch[-1]["flagged_malicious"], catch[-1]["flagged_benign"]) == (end["flagged_malicious"],
                                                                            end["false_alarms_benign"])
    assert set(r6["early_catch"]["judge"]) == {"first5", "full"} and r6["early_catch"]["judge"]["first5"]["after"] == 5
    assert r6["costs"]["judge_running"]["usd"] == pytest.approx((9_000 * 4 + 2_000 * 20) / 1e6)
    dep = r6["costs"]["reader_deployed"]
    assert dep["concepts"] and dep["until_first_alarm"]["tokens"] <= dep["every_message"]["tokens"]
    assert dep["until_first_alarm"]["messages"] <= dep["every_message"]["messages"]
    assert 0 < dep["share_of_measured_tokens"] <= 1
    for read, m in r6["early_catch"]["judge_at_card_false_alarms"].items():     # never more false alarms than the card
        assert m["judge"]["false_alarms"] <= m["card"]["false_alarms"] + 1e-12
    for part in ("part3", "part4", "part5", "part6"):
        written = json.loads((ctx.results / PT.RESULT_DIRS[part] / "metrics.json").read_text())
        assert "oof_end" not in json.dumps(written)                       # aggregates only


def test_a_brier_stop_writes_the_results_and_asks(tmp_path, monkeypatch):
    ctx = toy_ctx(tmp_path)
    monkeypatch.setattr(PT, "replaces_design", lambda *a, **k: "run1")
    monkeypatch.setattr(PT, "brier_stop", lambda *a, **k: True)
    with pytest.raises(PT.StopAndAsk):
        PT.part3(ctx)
    rep = json.loads((ctx.results / PT.RESULT_DIRS["part3"] / "metrics.json").read_text())
    assert rep["stopped"] and rep["design_after"] is None
    with pytest.raises(SystemExit):
        PT.carried(ctx, "part3")


def test_judge_token_estimates(tmp_path, monkeypatch):
    from pipeline import judge as J
    monkeypatch.setattr(J, "JUDGE_DIR", tmp_path)
    d = tmp_path / "train"
    (d / "batches").mkdir(parents=True)
    key = {"j1": {"conv_id": 1, "read": "full", "messages": 2}, "j2": {"conv_id": 2, "read": "full", "messages": 2},
           "j3": {"conv_id": 1, "read": "first5", "messages": 2}}
    (d / "key.json").write_text(json.dumps(key))
    (d / "batches" / "batch_000.json").write_text(json.dumps(["j1", "j2", "j3"]))
    (d / "usage.jsonl").write_text(json.dumps({"batch": "batch_000", "total_tokens": 1300, "first_turn_context": 1000,
                                               "output_tokens": 60}) + "\n")
    msgs = pd.DataFrame({"conv_id": [1, 1, 2, 2], "idx": [0, 1, 0, 1], "name": ["a", "b", "a", "b"],
                         "text": ["one two", "three", "one two three", "four five six seven"]})
    tok = PT.judge_tokens(msgs)                                          # transcript 240 tokens over 3 + 7 + 3 words
    assert tok == pytest.approx({1: 240 * 3 / 13 + 20, 2: 240 * 7 / 13 + 20})
    use = PT.judge_usage(msgs)          # a running judge reads the prefixes again: 2 + 3 words, then 3 + 7 words
    assert use[1]["running_input"] == pytest.approx(240 * 5 / 13) and use[2]["running_input"] == pytest.approx(240 * 10 / 13)
    assert use[1]["running_reads"] == 2 and use[1]["running_output"] == pytest.approx(40) and use[1]["full_reads"] == 1


def test_the_early_catch_curve_counts_flags_by_message_k():
    y = np.array([1, 1, 1, 0, 0])
    flag_at = np.array([0, 2, -1, 4, -1])       # 0-based: after message 1, after 3, never; benign: after 5, never
    rows = PT.early_catch(y, flag_at, range(1, 6))
    assert [r["flagged_malicious"] for r in rows] == pytest.approx([1 / 3, 1 / 3, 2 / 3, 2 / 3, 2 / 3])
    assert [r["flagged_benign"] for r in rows] == [0.0, 0.0, 0.0, 0.0, 0.5]
    judge = {"risk": {1: 90.0, 2: 66.0, 3: 70.0, 4: 80.0, 5: 10.0}, "threshold": 67.0,
             "risk_first5": {1: 50.0, 2: 40.0, 3: 47.5, 4: 20.0, 5: 60.0}, "threshold_first5": 47.5}
    pts = PT.judge_points(y, [1, 2, 3, 4, 5], judge)
    assert pts["full"] == {"after": "end", "cut": 67.0, "flagged_malicious": 2 / 3, "flagged_benign": 0.5}
    assert pts["first5"]["flagged_malicious"] == 2 / 3 and pts["first5"]["flagged_benign"] == 0.5   # ties flag
    assert set(PT.judge_points(y, [1, 2, 3, 4, 5], {"risk": judge["risk"], "threshold": 67.0})) == {"full"}


def test_costs_in_list_price_dollars():
    assert PT.usd(1_000_000, 0, PT.OPUS_PRICES) == 4.0 and PT.usd(0, 1_000_000, PT.OPUS_PRICES) == 20.0
    reader = {1: TOY_READER, 2: {**TOY_READER, "pass_usd": 0.004, "pass_tokens": 40_000}}
    judge = {1: TOY_JUDGE, 2: {**TOY_JUDGE, "full_output": 750.0}}
    c = PT.cost_section([1, 2], reader, judge)
    assert c["reader"]["usd"] == pytest.approx((0.0021 + 0.0041) / 2) and c["reader"]["tokens"] == 31_000
    assert c["reader"]["frozen_pass"]["usd_total"] == pytest.approx(0.006) and c["reader"]["frozen_pass"]["questions"] == 90
    assert c["reader"]["plan_usd_per_conversation"] == pytest.approx(PT.PLAN_USD_PER_PASS / 2)
    assert c["judge_full_read"]["usd"] == pytest.approx(TOY_JUDGE_USD + 500 * 20 / 1e6 / 2)
    assert c["judge_full_read"]["estimate"] and c["judge_running"]["reads"] == 8


def test_reader_usage_splits_the_frozen_pass_from_the_reasks(tmp_path, monkeypatch):
    from pipeline import label_runs as R
    from pipeline import reader as RD
    monkeypatch.setattr(R, "API_DIR", tmp_path)
    frozen = R.decision_reader(R.FROZEN, "decision_train.jsonl").version
    reword = R.reworded_readers()[0].version
    u = lambda n: {"input_tokens": n, "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                   "output_tokens": 0}
    asks = lambda n: {f"q{i}": 0.1 for i in range(n)}
    rows = {"decision_dev20.jsonl": [(1, "d1-earlier-wording", u(999), asks(20)), (1, frozen, u(4_000), asks(20))],
            "decision_train.jsonl": [(1, frozen, {"first": u(700), "reask": u(700)}, asks(3)),   # a refusal asked again
                                     (2, frozen, u(4_000), asks(20)), (9, frozen, u(4_000), asks(20))],
            "decision_reworded.jsonl": [(1, reword, u(300), asks(1))]}
    for f, rs in rows.items():
        (tmp_path / f).write_text("".join(json.dumps({"key": f"{f}{i}", "model": RD.DECISION_MODEL, "conv_id": c,
                                                      "prompt_version": v, "usage": us, "answer": a}) + "\n"
                                          for i, (c, v, us, a) in enumerate(rs)))
    use = PT.reader_usage([1, 2])
    assert set(use) == {1, 2}
    assert (use[1]["pass_calls"], use[1]["pass_tokens"], use[1]["pass_questions"]) == (2, 5_400, 23)
    assert (use[1]["reask_calls"], use[1]["reask_tokens"]) == (1, 300)
    assert use[1]["pass_usd"] == pytest.approx(5_400 * RD.PRICES[RD.DECISION_MODEL]["input"] / 1e6)
    assert use[2]["reask_calls"] == 0 and use[2]["pass_tokens"] == 4_000


def test_final_cards_learn_from_the_runs_own_labels(tmp_path):
    """A design that learns from the reader's yes/no (part 3 run 2) has no Opus labels in its bundle: the final card,
    the long solve and part 6's pretend expert must still work (part 6 asks for a bundle with the Opus labels)."""
    from pipeline.runs import final_card
    ctx = toy_ctx(tmp_path)
    design = replace(ctx.base, train_labels="reader_hard")
    assert ctx.make_bundle(design, B).T is None
    rec = final_card("design", B, 1.0, lambda cs: ctx.make_bundle(design, cs), design, tmp_path / "c", lambda s: None,
                     fit_cache=ctx.fits)
    out = {}
    PT.long_solve(ctx, design, 1.0, out)
    assert rec["points"] and out["points"] and out["time_limit_s"] == PT.LONG_SOLVE_S


def test_the_judge_at_the_cards_false_alarm_rate():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    risk = np.array([90, 80, 60, 30, 85, 50, 40, 10])
    at = lambda *a: {k: v for k, v in PT.at_false_alarms(*a).items() if k != "next_cut_down"}
    assert at(y, risk, 0.25) == {"cut": 60.0, "caught": 0.75, "false_alarms": 0.25}
    assert PT.at_false_alarms(y, risk, 0.25)["next_cut_down"] == {"cut": 50.0, "caught": 0.75, "false_alarms": 0.5}
    assert at(y, risk, 0.0) == {"cut": 90.0, "caught": 0.25, "false_alarms": 0.0}
    assert at(y, risk, 0.5) == {"cut": 60.0, "caught": 0.75, "false_alarms": 0.25}       # 50 catches no more
    assert at([1, 1, 0, 0], [90, 5, 70, 10], 0.5) == {"cut": 90.0, "caught": 0.5, "false_alarms": 0.0}  # ties: higher
    assert at(y, [10, 10, 10, 10, 90, 90, 90, 90], 0.1) == {"cut": None, "caught": 0.0, "false_alarms": 0.0}  # nothing
    assert PT.at_false_alarms(y, risk, 1.0)["next_cut_down"] is None                     # every cut stays within


def test_the_deployed_reader_counts_only_the_cards_concepts():
    by_key = toy_by_key([1, 2], [np.array([True, False, True]), np.array([True, False])])
    dep = PT.deployed_reader(by_key, ["c01", "c15"], [1, 2], [0, -1], [3, 2], B)
    # conversation 1: alarm after message 1, so only message 0 is read: c01 (10) + the c01 re-ask (4)
    # conversation 2: never flagged: c01 (10) + c15 (10) + the c01 re-ask (4)
    assert dep["until_first_alarm"] == pytest.approx({"messages": 1.5, "tokens": (14 + 24) / 2,
                                                      "usd": (1.4e-6 + 2.4e-6) / 2})
    assert dep["every_message"]["tokens"] == pytest.approx((34 + 24) / 2)     # c01, c15, c01 and the re-ask: 10+10+10+4
    assert dep["questions_per_message"] == {"sender": 1, "recipient": 1}


def test_reader_usage_by_key_splits_each_call_by_the_readers_estimate(tmp_path, monkeypatch):
    from pipeline import label_runs as R
    from pipeline import reader as RD
    monkeypatch.setattr(R, "API_DIR", tmp_path)
    frozen = R.decision_reader(R.FROZEN, "decision_train.jsonl")
    reword = R.reworded_readers()[0]
    u = lambda n: {"input_tokens": n, "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                   "output_tokens": 0}
    rows = {"decision_dev20.jsonl": [(1, 0, frozen.version, u(3_000), ["c01", "c06"])],
            "decision_train.jsonl": [(1, 1, frozen.version, u(700), ["c14", "c15", "c22"]),
                                     (1, 2, "d1-earlier-wording", u(999), ["c01"])],
            "decision_reworded.jsonl": [(1, 0, reword.version, u(400), ["c06"])]}
    for f, rs in rows.items():
        (tmp_path / f).write_text("".join(json.dumps({"key": f"{f}{n}", "model": RD.DECISION_MODEL, "conv_id": c,
                                                      "idx": i, "prompt_version": v, "usage": us,
                                                      "answer": {k: 0.1 for k in ks}}) + "\n"
                                          for n, (c, i, v, us, ks) in enumerate(rs)))
    msgs = pd.DataFrame({"conv_id": [1, 1, 1], "idx": [0, 1, 2], "text": ["one two three", "four", "five six"]})
    d = PT.reader_usage_by_key(msgs)
    assert d.tokens.sum() == pytest.approx(3_000 + 700 + 400)                    # totals kept; old wording skipped
    first = d[(d.idx == 0) & (d.source == "pass")].set_index("key")
    by = K.by_key(frozen.concepts)
    w = {k: RD.estimate_tokens(RD.FRAMING) + RD.estimate_tokens("one two three") + RD.estimate_tokens(RD.question_text(by[k]))
         for k in ("c01", "c06")}
    assert first.tokens["c01"] == pytest.approx(3_000 * w["c01"] / (w["c01"] + w["c06"]))
    assert d[d.source == "reask"].tokens.tolist() == [400.0]
    assert d.usd.sum() == pytest.approx(4_100 * RD.PRICES[RD.DECISION_MODEL]["input"] / 1e6)
