"""The labelling runner's pure parts on toy tables: the GPT-6.2 sample, agreement, borderline re-asks."""

import numpy as np
import pandas as pd
import pytest

from pipeline import concepts as K
from pipeline import label_runs as R
from pipeline import labels as L
from pipeline import reader as RD
from pipeline.rewordings import REWORDED, reworded

CONCEPTS = K.labelling_set()


def toy_pool(n_sender=400, n_recipient=200, seed=0):
    rng = np.random.default_rng(seed)
    rows, labs = [], []
    for i in range(n_sender + n_recipient):
        role = "sender" if i < n_sender else "recipient"
        rows.append({"conv_id": i, "idx": 0, "role": role})
        for c in K.asked(K.concept_set("B"), role):
            rate = 0.02 if c.key in ("c03", "c16") else 0.2
            labs.append({"conv_id": i, "idx": 0, "role": role, "concept": c.key, "p": float(rng.random() < rate),
                         "refused": False, "source": "qwen", "model": "m", "version": "v", "n_asks": 1,
                         "labelled_on": ""})
    return pd.DataFrame(rows), L.make(labs)


def test_sample_sizes_minimum_positives_and_weights():
    pool, qwen = toy_pool()
    s = R.draw_sample(pool, qwen, sizes={"sender": 120, "recipient": 60}, min_pos=5)
    assert s.role.value_counts().to_dict() == {"sender": 120, "recipient": 60}
    assert not s.duplicated(["conv_id", "idx"]).any()
    pos = qwen[qwen.p > 0.5].merge(s, on=["conv_id", "idx"]).groupby("concept").size()
    assert (pos.reindex([c.key for c in K.asked(K.concept_set("B"))], fill_value=0) >= 5).all()
    # weights add back to the pool's size per role, so weighted rates estimate the pool's
    assert s.groupby("role").weight.sum().round(6).to_dict() == {"recipient": 200.0, "sender": 400.0}
    again = R.draw_sample(pool, qwen, sizes={"sender": 120, "recipient": 60}, min_pos=5)
    assert again.equals(s)                                   # seeded


def test_sample_refuses_minimums_larger_than_the_quota():
    pool, qwen = toy_pool()
    with pytest.raises(ValueError):
        R.draw_sample(pool, qwen, sizes={"sender": 20, "recipient": 60}, min_pos=5)


def lab(rows, source="decision", version="d1-x"):
    return L.make([{"conv_id": c, "idx": i, "role": "sender", "concept": k, "p": p, "refused": p != p,
                    "source": source, "model": "m", "version": version, "n_asks": 1, "labelled_on": ""}
                   for c, i, k, p in rows])


def test_agreement_kappa_and_brier():
    pred = lab([(1, 0, "c01", 0.9), (2, 0, "c01", 0.2), (3, 0, "c01", 0.7), (4, 0, "c01", float("nan"))])
    ref = lab([(1, 0, "c01", 1.0), (2, 0, "c01", 0.0), (3, 0, "c01", 0.0), (4, 0, "c01", 0.0)], source="opus")
    out = R.agreement(pred, ref)["c01"]
    assert out["n"] == 4 and out["yes"] == 2 and out["yes_ref"] == 1 and out["agree"] == 0.75
    assert out["brier"] == round((0.01 + 0.04 + 0.49 + 0.25) / 4, 4)      # a refusal counts as 0.5
    assert out["kappa"] == 0.5


def test_borderline_items_and_averaging():
    frozen = lab([(1, 0, "c01", 0.5), (1, 0, "c02", 0.9), (1, 0, "c03", 0.3), (2, 0, "c01", 0.75)])
    msgs = pd.DataFrame({"conv_id": [1, 2], "idx": [0, 0], "role": ["sender", "sender"], "text": ["a", "b"]})
    todo = R.borderline_items(frozen, msgs)
    assert todo.conv_id.tolist() == [1] and sorted(todo.ask_keys.iloc[0]) == ["c01", "c03"]   # 0.75 is outside
    r1 = lab([(1, 0, "c01", 0.8), (1, 0, "c03", 0.1)], version="d1r1-y")
    r2 = lab([(1, 0, "c01", 0.2), (1, 0, "c03", float("nan"))], version="d1r2-z")       # one refusal
    out = R.combine(frozen, [r1, r2]).set_index(["conv_id", "concept"])
    assert out.loc[(1, "c01"), "p"] == pytest.approx((0.5 + 0.8 + 0.2) / 3) and out.loc[(1, "c01"), "n_asks"] == 3
    assert out.loc[(1, "c03"), "p"] == pytest.approx((0.3 + 0.1) / 2) and out.loc[(1, "c03"), "n_asks"] == 3
    assert out.loc[(1, "c02"), "p"] == 0.9 and out.loc[(1, "c02"), "n_asks"] == 1
    assert set(out.version) == {"d1-x+r2"}                    # one version for the whole table
    assert out.loc[(2, "c01"), "p"] == 0.75 and out.loc[(2, "c01"), "n_asks"] == 1


def test_rewordings_cover_every_question_and_keep_the_examples():
    keys = [c.key for c in K.asked(CONCEPTS)]
    assert sorted(REWORDED) == sorted(keys)
    for n in (1, 2):
        rw = {c.key: c for c in reworded(CONCEPTS, n)}
        for c in K.asked(CONCEPTS):
            assert rw[c.key].question != c.question and (rw[c.key].counts, rw[c.key].not_counts) == (c.counts, c.not_counts)
    fp = {RD.prompt_fingerprint(CONCEPTS), RD.prompt_fingerprint(reworded(CONCEPTS, 1)),
          RD.prompt_fingerprint(reworded(CONCEPTS, 2))}
    assert len(fp) == 3                                       # each version has its own cache keys


def test_tagged_readers_have_their_own_versions(tmp_path):
    base = R.TaggedDecisionReader(tmp_path / "a.jsonl", CONCEPTS)
    r1 = R.TaggedDecisionReader(tmp_path / "a.jsonl", reworded(CONCEPTS, 1), tag="d1r1")
    assert base.version.startswith("d1-") and r1.version.startswith("d1r1-") and base.version != r1.version


def test_spend_counts_a_shared_cache_file_once(tmp_path, monkeypatch):
    """Both reworded versions write to one cache file: the full pass's total counts that file once."""
    import json as _json
    monkeypatch.setattr(R, "API_DIR", tmp_path)
    usage = {"input_tokens": 1_000_000, "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
             "output_tokens": 0}
    r1, r2 = R.reworded_readers()
    lines = [{"key": f"k{i}", "model": RD.DECISION_MODEL, "prompt_version": v, "usage": usage}
             for i, v in enumerate((r1.version, r2.version))]
    (tmp_path / "decision_reworded.jsonl").write_text("".join(_json.dumps(x) + "\n" for x in lines))
    assert R.full_spend() == pytest.approx(2 * 0.10)          # $0.10 per call, two calls, counted once each
