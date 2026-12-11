"""The agreement step on toy label tables (no data download), plus one check that the committed agreement numbers
come out the same when the label tables and caches are on disk."""

import json

import pandas as pd
import pytest

from pipeline import agreement as A
from pipeline import reader as RD


def table(ps, concept="c01", conv_id=1):
    return pd.DataFrame([{"conv_id": conv_id, "idx": i, "concept": concept, "p": p} for i, p in enumerate(ps)])


def test_kappa_is_none_only_when_both_sides_are_constant():
    assert A.kappa([0, 0, 0], [0, 0, 0]) is None
    assert A.kappa([1, 1], [0, 0]) is None
    assert A.kappa([0, 0, 1], [0, 0, 0]) == 0.0 and str(A.kappa([1, 0], [0, 0])) == "0.0"   # never -0.0
    assert A.kappa([0, 1, 1, 0], [0, 1, 1, 0]) == 1.0


def test_weighted_kappa_counts_a_row_as_often_as_its_weight():
    a, b, w = [0, 1, 1, 0, 1, 0], [0, 1, 0, 0, 1, 1], [1, 2, 1, 3, 1, 2]
    rep = lambda x: [v for v, k in zip(x, w) for _ in range(k)]
    assert A.kappa(a, b, w) == A.kappa(rep(a), rep(b)) != A.kappa(a, b)


def test_brier_is_the_disagreement_share_for_a_yes_no_reader_and_scores_probabilities():
    ref = table([1, 0, 1, 0])
    hard = A.compare(table([1, 1, 1, 0]), ref)["c01"]
    assert hard["brier"] == round(1 - hard["agree"], 4) == 0.25 and hard["yes_where_ref_no"] == 1
    soft = A.compare(table([0.9, 0.6, 0.2, None]), ref)["c01"]          # a missing p counts as 0.5, so no
    assert soft["yes"] == 2 and soft["brier"] == round((0.01 + 0.36 + 0.64 + 0.25) / 4, 4)
    pooled = A.pooled(table([0.9, 0.6, 0.2, None]), ref, {"c01": soft})
    assert pooled["labels"] == 4 and pooled["brier"] == soft["brier"] and pooled["disagreement"] == 0.5


def test_weights_join_on_the_message_and_give_kappa_weighted():
    ref, pred = table([1, 0, 1, 0, 0]), table([1, 1, 1, 0, 0])
    w = pd.DataFrame({"conv_id": 1, "idx": range(5), "weight": [1.0, 3.0, 1.0, 1.0, 1.0]})
    r = A.compare(pred, ref, w)["c01"]
    assert r["kappa"] != r["kappa_weighted"] < r["kappa"]               # the disagreement weighs three times


def test_the_vague_split_stays_weighted_and_lists_side_changes():
    so = {"c01": {"kappa_weighted": 0.56, "kappa": 0.62}, "c02": {"kappa_weighted": 0.70, "kappa": 0.65},
          "c03": {"kappa_weighted": 0.30, "kappa": 0.35}, "c04": {"kappa_weighted": 0.60, "kappa": 0.59}}
    vs = A.vague_split(so)
    assert vs["vague_weighted"] == ["c01", "c03"] and vs["vague_unweighted"] == ["c03", "c04"]
    assert vs["changes_side_unweighted"] == ["c01", "c04"]            # 0.6 itself is concrete


def test_family_gap_is_kappa_with_sol_minus_kappa_with_opus():
    k = lambda x: {"c01": {"kappa_weighted": x}}
    pairs = {"sol_vs_opus": k(0.5), "decision_vs_sol": k(0.47), "decision_vs_opus": k(0.23),
             "qwen_vs_sol": k(0.05), "qwen_vs_opus": k(0.10), "keywords_vs_sol": {}, "keywords_vs_opus": {}}
    fam = A.family(pairs)
    assert fam["c01"]["decision"]["gap_sol_minus_opus"] == 0.24 and fam["c01"]["qwen"]["gap_sol_minus_opus"] == -0.05
    assert "keywords" not in fam["c01"]
    s = A.family_summary(pairs, fam, {"all": ["c01"]})["all"]
    assert s["decision"]["concepts_gap_ge_0.1"] == ["c01"] and s["qwen"]["concepts_gap_ge_0.1"] == []


def test_repeat_test_counts_answers_that_change_between_runs(tmp_path):
    usage = {"input_tokens": 1000, "output_tokens": 10}
    recs = []
    for run in (1, 2, 3):
        recs.append({"conv_id": 7, "idx": 0, "role": "sender", "run": run, "model": "gpt-6-luna",
                     "prompt_version": "d1-x", "ts": f"2026-11-28T08:0{run}:00+00:00", "usage": usage,
                     "answer": {"c01": 0.9, "c02": 0.4 if run < 3 else 0.6}})
        recs.append({"conv_id": 7, "idx": 1, "role": "recipient", "run": run, "model": "gpt-6-luna",
                     "prompt_version": "d1-x", "ts": f"2026-11-28T08:0{run}:30+00:00", "usage": usage,
                     "answer": {"c14": 0.0}})
    cache = tmp_path / "decision.jsonl"
    cache.write_text("".join(json.dumps(r) + "\n" for r in recs))
    out = A.repeat_test(cache)
    assert out["date"] == "2026-11-28" and out["messages"] == 2 and out["by_role"] == {"sender": 1, "recipient": 1}
    assert out["calls"] == 6 and out["answers_in_all_3_runs"] == 3 and out["answers_that_changed"] == 1
    assert out["max_abs_change"] == pytest.approx(0.2) and out["refused"] == 0
    assert out["usd"] == round(6 * RD.cost(usage, RD.DECISION_MODEL), 6)


def test_write_sets_owned_keys_only_and_check_names_what_differs(tmp_path):
    f = tmp_path / "x.json"
    f.write_text(json.dumps({"date": "d", "a": {"b": 1, "c": [1, 2]}, "keep": "k"}, indent=1) + "\n")
    secs = {"x.json": {("a", "b"): 1}}
    assert A.check(tmp_path, secs)["x.json"] == {"same": 1, "changed": [], "added": [], "removed": []}
    before = f.read_bytes()
    A.write(tmp_path, secs)
    assert f.read_bytes() == before                                    # unchanged values: the same bytes
    secs = {"x.json": {("a", "b"): 2.0, ("a", "new"): [3]}}
    rep = A.check(tmp_path, secs)["x.json"]
    assert rep["changed"] == ["a.b: 1 -> 2.0"] and rep["added"] == ["a.new"] and A.differs({"x.json": rep})
    A.write(tmp_path, secs)
    assert json.loads(f.read_text()) == {"date": "d", "a": {"b": 2.0, "c": [1, 2], "new": [3]}, "keep": "k"}


def test_a_fully_owned_file_keeps_only_its_date(tmp_path):
    f = tmp_path / "reader_agreement.json"
    f.write_text(json.dumps({"date": "2026-12-01", "stale": 1, "x": 0}, indent=1) + "\n")
    secs = {"reader_agreement.json": {("x",): 1}}
    rep = A.check(tmp_path, secs)["reader_agreement.json"]
    assert rep["removed"] == ["stale"] and rep["changed"] == ["x: 0 -> 1"]
    A.write(tmp_path, secs)
    assert json.loads(f.read_text()) == {"date": "2026-12-01", "x": 1}


@pytest.mark.skipif(not all(p.exists() for p in A.INPUTS), reason="needs the label tables and caches in data/pipeline")
def test_the_committed_agreement_numbers_come_out_the_same():
    report = A.check()
    assert not A.differs(report), {f: (r["changed"], r["added"], r["removed"]) for f, r in report.items()}
