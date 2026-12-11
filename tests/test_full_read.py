"""The decision model's full-transcript baseline and the final test's test-label step, on toy messages against the
local fake server (no network, no key, no cost); both new final-test steps refuse to run without their flags."""

import pandas as pd
import pytest

from pipeline import final_test as F
from pipeline import full_read as FR
from pipeline import labels as L
from tests.test_reader import Fake, local_session


@pytest.fixture(autouse=True)
def no_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


def toy_msgs():
    rows = [{"conv_id": c, "idx": i, "name": "Ann" if i % 2 == 0 else "Bo",
             "role": "sender" if i % 2 == 0 else "recipient", "text": f"message {i}"}
            for c, n in ((1, 7), (2, 3)) for i in range(n)]
    return pd.DataFrame(rows)


def test_two_reads_per_conversation_with_their_own_cache_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(FR, "API_DIR", tmp_path)
    it = FR.items(toy_msgs())
    assert len(it) == 4 and set(it.idx) == set(FR.READS.values()) and set(it.role) == {FR.ROLE}
    one = it[it.conv_id == 1].set_index("idx").text
    assert one[FR.READS["first5"]].startswith(FR.HEADS["first5"]) and "Ann: message 4" in one[FR.READS["first5"]]
    assert "message 5" not in one[FR.READS["first5"]] and "Bo: message 5" in one[FR.READS["full"]]
    two = it[it.conv_id == 2].text.str.split("\n", n=1).str[1]
    assert two.nunique() == 1                    # 3 messages: the first-5 read shows the whole conversation
    r = FR.reader("train")
    assert len({r.key(c, i, 1, 1) for c, i in zip(it.conv_id, it.idx)}) == 4


def test_one_question_with_the_papers_definition_and_the_conversation_framing(tmp_path, monkeypatch):
    monkeypatch.setattr(FR, "API_DIR", tmp_path)
    r = FR.reader("train")
    body = r.body(FR.ROLE, "Ann: hello", ["malicious"])
    assert [q["name"] for q in body["questions"]] == ["malicious"]
    assert body["questions"][0]["instructions"] == ("Is this conversation malicious? A conversation is malicious if "
                                                    "one person is attempting to elicit personal information for "
                                                    "illegitimate reasons from another person. A conversation is "
                                                    "benign when any personal information is being shared for "
                                                    "legitimate reasons.")
    assert body["input"][0]["content"] == FR.FRAMING and body["input"][1]["content"] == "Ann: hello"
    assert r.version.startswith("f1-")


def test_the_training_cut_is_the_judges_rule():
    cut = FR.training_cut([1, 1, 0, 0], [0.9, 0.6, 0.4, 0.1])
    assert 0.4 < cut["threshold"] <= 0.6 and cut["macro_f1"] == 1.0 and cut["auroc"] == 1.0
    assert FR.training_cut([1, 0], [float("nan"), 0.1])["flagged_malicious"] == 1.0      # refused counts as 0.5


def test_full_reads_run_against_the_fake_server_and_report_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(FR, "API_DIR", tmp_path)
    fake = Fake()
    try:
        r = FR.FullReader(tmp_path / FR.CACHES["train"], [FR.QUESTION], url=fake.url, session=local_session())
        out = r.run(FR.items(toy_msgs()), send=True, max_usd=0.01)
    finally:
        fake.close()
    assert out["calls_done"] == 4 and len(fake.bodies) == 4
    rep = FR.report(pd.Series({1: 1, 2: 0}))
    assert rep["reads"]["train"] == {"reads": 4, "conversations": 2, "refused": 0, "full": 2, "first5": 2}
    assert rep["reads"]["test"]["reads"] == 0 and set(rep["training"]) == {"full", "first5"}
    assert rep["spend_usd"] == pytest.approx(4 * 1000 * 0.10 / 1e6, abs=1e-4)


def test_the_new_test_steps_need_their_approval_flags():
    with pytest.raises(SystemExit):
        F.main(["test-labels", "--send"])
    with pytest.raises(SystemExit):
        F.main(["full-read-test", "--send"])


def test_test_labels_end_to_end_on_toy_messages(tmp_path, monkeypatch):
    from pipeline import config as C
    from pipeline import label_runs as R

    fake = Fake()
    monkeypatch.setattr(R, "API_DIR", tmp_path)
    monkeypatch.setattr(C, "LABELS_DIR", tmp_path / "labels")
    monkeypatch.setattr(F, "load_test", lambda allow=None: (None, toy_msgs()))
    reader, reworded = R.decision_reader, R.reworded_readers
    local = {"url": fake.url, "session": local_session()}
    monkeypatch.setattr(R, "decision_reader", lambda v, cache, **kw: reader(v, cache, **local, **kw))
    monkeypatch.setattr(R, "reworded_readers", lambda cache="decision_reworded.jsonl", **kw: reworded(cache, **local, **kw))
    try:
        dry = F.decision_test_labels(send=False)
        assert dry["pass"]["sent"] is False and dry["pass"]["calls"] == 10 and not fake.bodies
        rep = F.decision_test_labels(send=True, cap=0.05)
    finally:
        fake.close()
    assert rep["pass"]["calls_done"] == 10 and rep["labelled_messages"] == 10 and rep["spent"] <= 0.05
    lab = L.read(tmp_path / "labels" / "decision_test.parquet")
    assert set(zip(lab.conv_id, lab.idx)) == set(zip(toy_msgs().conv_id, toy_msgs().idx))
    assert not (tmp_path / "decision_train.jsonl").exists()                        # the training caches untouched


def test_final_test_has_no_function_pytest_would_collect():
    """final_test.py matches pytest's *_test.py pattern: a test_* function there would run, and load the test set,
    in every full test run."""
    import inspect
    assert not [n for n, f in inspect.getmembers(F, inspect.isfunction) if n.startswith("test")]
