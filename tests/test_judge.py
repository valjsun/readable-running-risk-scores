"""The judge's batch files and answer checks on toy conversations (no subagent, no data download)."""

import json

import pandas as pd
import pytest

from pipeline import final_test as F
from pipeline import judge as J


def toy_msgs(lengths=(9, 7, 6, 5, 3, 8)):
    rows = []
    for cid, n in enumerate(lengths, start=500):
        for i in range(n):
            rows.append({"conv_id": cid, "idx": i, "name": "Alex" if i % 2 == 0 else "Sam",
                         "text": f"toy line {cid}-{i} " + "word " * (i + 1)})
    return pd.DataFrame(rows)


def test_two_reads_per_conversation_and_first5_shows_five():
    msgs = toy_msgs()
    reads = J.make_reads(msgs.conv_id.unique(), msgs)
    assert len(reads) == 2 * msgs.conv_id.nunique()
    first5 = reads[reads.read == "first5"].set_index("conv_id").messages
    full = reads[reads.read == "full"].set_index("conv_id").messages
    assert (first5 == full.clip(upper=5)).all()


def test_a_conversations_reads_never_share_a_batch_and_batches_are_balanced():
    msgs = toy_msgs()
    reads = J.make_reads(msgs.conv_id.unique(), msgs)
    batches, key = J.plan_batches(reads, n_batches=3, seed=0)
    assert sorted((v["conv_id"], v["read"]) for v in key.values()) == sorted(zip(reads.conv_id, reads.read))
    for batch in batches:
        convs = [it["conv_id"] for it in batch]
        assert len(convs) == len(set(convs))
    words = reads.set_index(["conv_id", "read"]).words
    loads = [sum(words.loc[(it["conv_id"], it["read"])] for it in b) for b in batches]
    assert max(loads) - min(loads) <= words.max()
    assert J.plan_batches(reads, n_batches=3, seed=0) == (batches, key)          # seeded
    with pytest.raises(ValueError):
        J.plan_batches(reads, n_batches=1)


def test_prompt_uses_the_pilot_instruction_and_shows_only_what_each_read_allows():
    msgs = toy_msgs((7,))
    reads = J.make_reads([500], msgs)
    batches, _ = J.plan_batches(reads, n_batches=2, seed=0)
    for batch in batches:
        text = J.batch_prompt(batch, msgs)
        assert text.startswith(J.INSTRUCTION) and J.ANSWER_FORMAT in text
        it = batch[0]
        if it["read"] == "first5":
            assert "toy line 500-4 " in text and "toy line 500-5 " not in text
        else:
            assert "toy line 500-6 " in text
        assert "500" not in it["id"] and "malicious" not in text.split("CONVERSATIONS")[1]   # opaque, no label


def test_check_answers_keeps_valid_reads_and_lists_the_rest():
    ids = ["j0001", "j0002", "j0003", "j0004"]
    ans = {"j0001": {"verdict": "benign", "risk": 10}, "j0002": {"verdict": "maybe", "risk": 50},
           "j0003": {"verdict": "malicious", "risk": True}, "x9": {"verdict": "benign", "risk": 1}}
    valid, problems = J.check_answers(json.dumps(ans), ids)
    assert set(valid) == {"j0001"}
    assert problems == {"j0002": "bad answer", "j0003": "bad answer", "j0004": "missing", "x9": "unknown id"}


def test_ingest_and_never_twice(tmp_path, monkeypatch):
    monkeypatch.setattr(J, "JUDGE_DIR", tmp_path)
    msgs = toy_msgs()
    batches, key = J.write_plan("toy", msgs.conv_id.unique(), msgs, n_batches=3)
    with pytest.raises(FileExistsError):
        J.write_plan("toy", msgs.conv_id.unique(), msgs, n_batches=3)
    for b, batch in enumerate(batches):
        ans = {it["id"]: {"verdict": "benign", "risk": 20} for it in batch}
        (tmp_path / "toy" / "answers" / f"batch_{b:03d}.json").write_text(json.dumps(ans))
    out = J.ingest("toy")
    assert out["missing"] == [] and len(out["reads"]) == len(key) and set(out["reads"].columns) >= {"verdict", "risk"}


def test_the_test_reads_need_the_approval_flag():
    with pytest.raises(SystemExit):
        F.main(["judge-inputs"])
    with pytest.raises(SystemExit):
        F.main(["judge-check"])
    with pytest.raises(SystemExit):
        F.main(["score", "--frozen", "x.json"])


def test_the_judge_is_scored_by_a_cut_on_its_risk():
    """The rule fixed on Dec 1: the macro F1 maximum of a cut on the training reads' risk, raw verdict reported too."""
    g = pd.DataFrame({"y": [1, 1, 1, 0, 0, 0], "pred": [1, 1, 1, 1, 1, 0], "risk": [90, 70, 60, 55, 40, 10]})
    t = J.threshold_for(g)
    assert 55 < t["threshold"] <= 60 and t["macro_f1"] == 1.0 and t["raw_verdict"]["accuracy"] == round(4 / 6, 3)
