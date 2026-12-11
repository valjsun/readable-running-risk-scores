"""Folds, the test-set guard and the shared labels table (toy data; real-data checks skip without data)."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline import concepts as K
from pipeline import data as D
from pipeline import labels as L
from pipeline.config import FOLDS_FILE
from pipeline.metrics import folds as stratified_folds

PIPELINE = Path(__file__).resolve().parents[1] / "pipeline"
B = K.concept_set("B")


def test_folds_are_stratified_folds_in_conv_id_order():
    rng = np.random.default_rng(0)
    ids = rng.permutation(np.arange(100, 160))
    y = (ids % 3 == 0).astype(int)
    fold_of = D.make_folds(ids, y)
    order = np.argsort(ids)
    for f, (_, te) in enumerate(stratified_folds(y[order])):
        assert {int(i) for i in ids[order][te]} == {c for c, k in fold_of.items() if k == f}
    assert sorted(fold_of) == sorted(int(i) for i in ids)
    assert D.make_folds(ids, y) == fold_of
    for k in range(5):                                   # stratified: each fold has its share of y = 1
        members = [c for c, f in fold_of.items() if f == k]
        assert abs(np.mean([c % 3 == 0 for c in members]) - y.mean()) < 0.1


def test_folds_file_round_trip_and_fingerprint(tmp_path):
    conv = pd.DataFrame({"conv_id": np.arange(50), "label": np.arange(50) % 2})
    path = tmp_path / "folds.json"
    fold_of = D.folds(conv, path)
    assert D.folds(path=path) == fold_of
    saved = json.loads(path.read_text())
    saved["fold_of"]["0"] = (saved["fold_of"]["0"] + 1) % 5
    path.write_text(json.dumps(saved))
    with pytest.raises(RuntimeError, match="fingerprint"):
        D.folds(path=path)


def test_positions_follow_the_folds():
    fold_of = {10: 0, 11: 1, 12: 0, 13: 1}
    pos = D.fold_positions(np.array([10, 11, 12, 13]), fold_of)
    assert [te.tolist() for _, te in pos] == [[0, 2], [1, 3]] and [tr.tolist() for tr, _ in pos] == [[1, 3], [0, 2]]


def test_only_the_final_test_loads_the_test_set():
    with pytest.raises(PermissionError):
        D.load_test()
    with pytest.raises(PermissionError):
        D.load_test(allow="please")
    callers = [p.name for p in PIPELINE.glob("*.py") if re.search(r"(?<!def )load_test\(allow=", p.read_text())]
    assert callers == ["final_test.py"]


@pytest.mark.skipif(not FOLDS_FILE.exists(), reason="needs data/pipeline/folds.json")
def test_real_folds_are_pinned():
    fold_of = D.folds()
    assert len(fold_of) == D.N_TRAIN_CONVERSATIONS
    assert sorted(np.bincount(list(fold_of.values())).tolist()) == [208] * 5
    assert D.fingerprint(fold_of) == "b38e3caf581ce051"


def toy_messages():
    return pd.DataFrame({"conv_id": [1, 1, 1, 2, 2], "idx": [0, 1, 2, 0, 1],
                         "role": ["sender", "recipient", "sender", "sender", "recipient"]})


def toy_labels(msgs=None, concepts=B, p=0.2):
    msgs = toy_messages() if msgs is None else msgs
    rows = [{"conv_id": m.conv_id, "idx": m.idx, "role": m.role, "concept": c.key, "p": p, "refused": False,
             "source": "decision", "model": "gpt-6-luna", "version": "d1-x", "n_asks": 1, "labelled_on": "2026-11-28"}
            for m in msgs.itertuples() for c in K.asked(concepts, m.role)]
    return L.make(rows)


def test_validate_accepts_a_complete_table_and_lists_problems():
    lab = toy_labels()
    L.validate(lab, toy_messages(), B)
    bad = pd.concat([lab, lab.head(1)], ignore_index=True)
    bad.loc[1, "p"] = 1.5
    bad.loc[2, "concept"] = K.key(13)
    bad.loc[3, ["refused", "p"]] = [True, 0.4]
    with pytest.raises(ValueError) as e:
        L.validate(bad)
    msg = str(e.value)
    assert "duplicate" in msg and "concept 13" in msg and "refused rows" in msg and "outside [0, 1]" in msg
    wrong_role = lab.copy()
    wrong_role.loc[0, "concept"] = K.key(14)              # a recipient concept on a sender message
    with pytest.raises(ValueError, match="other role"):
        L.validate(wrong_role)
    with pytest.raises(ValueError, match="missing"):
        L.validate(lab.iloc[1:], toy_messages(), B)


def test_wide_and_arrays_fill_other_roles_and_refusals():
    lab = toy_labels()
    first = (lab.conv_id == 1) & (lab.idx == 0) & (lab.concept == K.key(1))
    lab.loc[first, ["p", "refused"]] = [np.nan, True]
    w = L.wide(lab, toy_messages(), B)
    assert list(w.columns) == [c.key for c in K.asked(B)]
    assert w.loc[0, K.key(1)] == 0.5 and w.loc[0, K.key(14)] == 0.0 and w.loc[1, K.key(14)] == 0.2
    arr = L.arrays(lab, toy_messages().iloc[::-1], B)
    assert arr[1][0].tolist() == [True, False, True] and arr[1][1].shape == (3, 21)
    assert L.refusal_rate(lab) == pytest.approx(1 / len(lab))
    with pytest.raises(ValueError, match="lack a label"):
        L.wide(lab[lab.concept != K.key(2)], toy_messages(), B)


def test_flag_adapters():
    flags = pd.DataFrame({"conv_id": [1, 1], "idx": [0, 1], "role": ["sender", "recipient"],
                          **{f"c{n}": [1, 0] if n != 15 else [0, 1] for n in range(1, 16)}})
    q = L.qwen(flags)
    assert K.key(13) not in set(q.concept) and len(q) == 12 + 2
    assert q[q.concept == K.key(15)].p.tolist() == [1.0] and q.version.str.endswith("/v4").all()
    addon = pd.DataFrame({"conv_id": [1, 1], "idx": [0, 1], "role": ["sender", "recipient"],
                          **{f"c{n}": [1, 1] for n in range(16, 23)}})
    both = L.qwen(flags, addon)
    assert set(both[both.concept == K.key(22)].idx) == {1} and both[both.concept == K.key(16)].version.str.endswith("/a4").all()
    L.validate(both, flags[["conv_id", "idx", "role"]], B)
    kw = L.keywords(flags)
    assert set(kw.source) == {"keywords"} and K.key(13) not in set(kw.concept)
