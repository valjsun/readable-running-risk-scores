"""Opus batch files and answer checks on toy messages (no subagent, no data download)."""

import json

import pandas as pd
import pytest

from pipeline import concepts as K
from pipeline import labels as L
from pipeline import opus_labels as O

CONCEPTS = K.labelling_set()


def toy_items(lengths=(5, 3, 3, 2, 1, 1)):
    rows = []
    for cid, n in enumerate(lengths, start=100):
        for i in range(n):
            rows.append({"conv_id": cid, "idx": i, "role": "sender" if i % 2 == 0 else "recipient",
                         "text": f"toy message {cid}-{i}"})
    return pd.DataFrame(rows)


def test_round3_concepts_are_signed_sender_concepts_after_the_22():
    assert [c.name for c in K.ROUND3] == ["promises_own_proof_later", "audience_appeal_reason"]
    for c in K.ROUND3:
        assert c.role == "sender" and c.question
        assert c.sign == 1 and c.group == "C" and c.key == f"d_{c.name}"
    assert [c.key for c in CONCEPTS[:22]] == [K.key(n) for n in range(1, 23)] and CONCEPTS[22:] == list(K.ROUND3)


def test_question_ids_skip_13_and_number_the_discovered_concepts():
    q = O.question_ids(CONCEPTS)
    assert K.key(13) not in q and q[K.key(1)] == "q01" and q[K.key(22)] == "q22"
    assert [q[c.key] for c in K.ROUND3] == ["q23", "q24"]
    rq = O.role_questions(CONCEPTS)
    assert len(rq["sender"]) + len(rq["recipient"]) == len(q) == 23 and "q13" not in rq["sender"]


def test_batches_hold_one_message_per_conversation_and_every_message_once():
    items = toy_items()
    batches, key = O.plan_batches(items, size=4, seed=0)
    assert len(batches) == max(-(-len(items) // 4), 5)        # at least as many batches as the longest conversation
    assert sorted(map(tuple, key.values())) == sorted(zip(items.conv_id, items.idx))
    for batch in batches:
        convs = [key[it["id"]][0] for it in batch]
        assert len(convs) == len(set(convs))
    sizes = [len(b) for b in batches]
    assert max(sizes) - min(sizes) <= 1
    again, key2 = O.plan_batches(items, size=4, seed=0)
    assert again == batches and key2 == key                 # seeded
    assert all(set(it) == {"id", "role", "message"} for b in batches for it in b)   # no conversation id shown


def test_prompt_shows_each_message_alone_with_its_roles_questions():
    items = toy_items((2, 1))
    batches, _ = O.plan_batches(items, size=10, seed=0)
    text = O.batch_prompt(batches[0], CONCEPTS)
    assert "q13" not in text and "q23:" in text and "q24:" in text
    assert "previous message" not in text.lower()
    for it in batches[0]:
        assert f"--- {it['id']} ({it['role'].upper()})\n{it['message']}\n" in text


def answer_for(batch, flip=None):
    rq = O.role_questions(CONCEPTS)
    return {it["id"]: {q: (q == flip) for q in rq[it["role"]]} for it in batch}


def test_check_answers_keeps_valid_items_and_lists_the_rest():
    batches, _ = O.plan_batches(toy_items((1, 1, 1)), size=3, seed=0)
    batch = batches[0]
    ans = answer_for(batch)
    first, second, third = (it["id"] for it in batch)
    ans[second] = {"q01": True}                            # wrong questions
    del ans[third]                                         # missing
    ans["x99999"] = {}                                     # not in the batch
    valid, problems = O.check_answers("Here it is:\n" + json.dumps(ans), batch, CONCEPTS)
    assert set(valid) == {first}
    assert problems == {second: "wrong questions", third: "missing", "x99999": "unknown id"}
    assert O.check_answers("no json here", batch, CONCEPTS)[1] == {i: "no JSON object in the answer file"
                                                                    for i in (first, second, third)}


def test_ingest_resend_and_never_twice(tmp_path, monkeypatch):
    monkeypatch.setattr(O, "OPUS_DIR", tmp_path)
    items = toy_items()
    batches, key = O.write_plan("toy", items, CONCEPTS, size=4)
    with pytest.raises(FileExistsError):
        O.write_plan("toy", items, CONCEPTS, size=4)
    d = tmp_path / "toy"
    for b, batch in enumerate(batches):
        ans = answer_for(batch, flip="q14")
        if b == 0:
            ans.pop(batch[0]["id"])                       # one item missing in the first batch
        if b != 1:                                        # batch 1 not answered yet
            (d / "answers" / f"batch_{b:03d}.json").write_text(json.dumps(ans))
    out = O.ingest("toy", items, CONCEPTS, model="opus-test")
    assert out["planned"] == len(items) and len(out["missing"]) == 1 + len(batches[1])
    assert out["per_batch"]["batch_001"] == {"items": len(batches[1]), "answered": False}
    name = O.write_resend("toy", out["missing"], CONCEPTS)
    resent = json.loads((d / "batches" / f"{name}.json").read_text())
    (d / "answers" / f"{name}.json").write_text(json.dumps(answer_for(resent)))
    out = O.ingest("toy", items, CONCEPTS, model="opus-test")
    assert out["missing"] == [] and out["labelled"] == len(items)
    lab = out["labels"]
    L.validate(lab, items[["conv_id", "idx", "role"]], CONCEPTS)
    assert set(lab.n_asks) == {1, 2} and (lab.n_asks == 2).sum() == sum(
        len(O.role_questions(CONCEPTS)[it["role"]]) for it in resent)
    first = lab[lab.n_asks == 1]
    assert (first[first.concept == K.key(14)].p == 1.0).all() and (first[first.concept != K.key(14)].p == 0.0).all()
    assert (lab[lab.n_asks == 2].p == 0.0).all() and lab.version.nunique() == 1
    with pytest.raises(ValueError):
        O.write_resend("toy", [resent[0]["id"]], CONCEPTS)  # an id is resent at most once
    (d / "answers" / "batch_001.json").write_text(json.dumps(answer_for(batches[1])))
    with pytest.raises(ValueError):                       # the same id answered validly twice
        O.ingest("toy", items, CONCEPTS, model="opus-test")


def test_spread_batches_keep_a_conversations_messages_apart():
    items = toy_items((7, 5, 4, 3, 1))
    batches, key = O.plan_spread_batches(items, n_batches=3, seed=0)
    assert len(batches) == 3 and sorted(map(tuple, key.values())) == sorted(zip(items.conv_id, items.idx))
    for batch in batches:
        by_conv = {}
        for it in batch:
            cid, idx = key[it["id"]]
            by_conv.setdefault(cid, []).append(idx)
        for idxs in by_conv.values():                   # never a message and its reply, nor the one after
            idxs = sorted(idxs)
            assert all(b - a >= 3 for a, b in zip(idxs, idxs[1:]))
    sizes = [len(b) for b in batches]
    assert max(sizes) - min(sizes) <= 1
    assert O.plan_spread_batches(items, n_batches=3, seed=0) == (batches, key)   # seeded


def test_o2_intro_is_true_for_spread_batches_and_has_its_own_version(tmp_path, monkeypatch):
    batches, _ = O.plan_spread_batches(toy_items((3, 2)), n_batches=2, seed=0)
    text = O.batch_prompt(batches[0], CONCEPTS, prompt="o2")
    assert "without the rest of its conversation" in text and "comes from a different conversation" not in text
    assert O.version(CONCEPTS) != O.version(CONCEPTS, "o2") and O.version(CONCEPTS, "o2", "medium").endswith("-medium")
    monkeypatch.setattr(O, "OPUS_DIR", tmp_path)
    items = toy_items((3, 2))
    b2, _ = O.write_plan("spread", items, CONCEPTS, prompt="o2", effort="medium", n_batches=2)
    for b, batch in enumerate(b2):
        (tmp_path / "spread" / "answers" / f"batch_{b:03d}.json").write_text(json.dumps(answer_for(batch)))
    lab = O.ingest("spread", items, CONCEPTS, model="opus-test")["labels"]
    assert set(lab.version) == {O.version(CONCEPTS, "o2", "medium")}
