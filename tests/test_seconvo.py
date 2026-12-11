"""SEConvo helpers on hand-made toy data (made-up words and sentences, no corpus text): parsing the downloaded files,
the leakage drop, transcript views, the keyword reader, concept 13's rule on stored flags, the human labels' concept
mapping and the dev-20 / check-20 split."""

import numpy as np
import pandas as pd
import pytest

from pipeline.seconvo import human as H
from pipeline.seconvo import views as V
from pipeline.seconvo.flags import FLAG_COLS, derive_pushes
from pipeline.seconvo.info_types import category
from pipeline.seconvo.keywords import match, message_flags
from pipeline.seconvo.load import find_test_duplicates, parse_conversations


def toy_messages():
    roles = ["sender", "recipient", "sender", "recipient", "sender", "recipient", "sender", "recipient", "recipient"]
    return pd.DataFrame({"conv_id": 1, "idx": range(9), "role": roles,
                         "text": [f"w{i}" for i in range(9)], "n_words": [1, 2, 3, 4, 5, 6, 7, 8, 9]})


def test_views_respect_the_prefix_and_roles():
    m = toy_messages()
    assert V.transcript(m, [1], 5) == [" \n ".join(f"w{i}" for i in range(5))]   # messages 0-4 only
    assert V.transcript(m, [1]) == [" \n ".join(f"w{i}" for i in range(9))]
    assert V.last_sender(m, [1], 5) == ["w4"] and V.last_sender(m, [1]) == ["w6"]   # last message (8) is a recipient's
    lf = V.length_features(m, [1], 5)[0]
    assert lf[0] == 5 and lf[1] == 15 and lf[2] == pytest.approx((1 + 3 + 5) / 3)


def test_parse_conversations_roles_labels_and_requests():
    convs = [{"Conversation": [{"Name": "A", "Message": "w1 w2"}, {"Name": "B", "Message": "w3"},
                               {"Name": "B", "Message": "w4 w5"}, {"Name": "A", "Message": "w6"},
                               {"Name": "C", "Message": "w7"}],
              "GroundTruth": {"ConversationID": 7, "IsMalicious": True, "Multi": False, "Scenario": "Journalism",
                              "Ambiguity": 2, "FirstPII": 3, "NumPIIMessages": 1,
                              "PII": [{"Name": "Full Name", "Messages": [3]}]}}]
    msgs, rows, info = parse_conversations(convs, "x.json")
    assert [m["role"] for m in msgs] == ["sender", "recipient", "recipient", "sender", "recipient"]
    assert rows[0]["label"] == 1 and rows[0]["n_speakers"] == 3 and rows[0]["human_labelled"]
    assert info == [{"conv_id": 7, "info_type": "Full Name", "msg_idx": 3}]


def test_leakage_drop_removes_same_id_and_near_copies_only():
    words = [f"tok{i}" for i in range(60)]
    base = " ".join(words)
    near = " ".join(words[:-1] + ["other"])
    train = pd.Series({1: "alpha beta gamma delta", 2: near, 3: "completely unrelated words here entirely"})
    test = pd.Series({1: "zeta eta theta iota", 10: base})
    dropped, nearest = find_test_duplicates(train, test)
    assert dropped == {1: "same_id", 2: "near_copy"}
    assert nearest[2] > 0.9 and nearest[3] < 0.9


def flags_conv(rows):
    """rows: list of (role, {concept: 1}) in message order, as stored keyword flags."""
    out = []
    for i, (role, on) in enumerate(rows):
        r = {"conv_id": "x", "idx": i, "role": role, **dict.fromkeys(FLAG_COLS, 0)}
        r.update({f"c{c}": 1 for c in on})
        out.append(r)
    return pd.DataFrame(out)


def test_pushes_after_hesitation_uses_the_previous_message_only():
    t = flags_conv([("sender", {7, 9}), ("recipient", set()), ("sender", {1}), ("recipient", {14}),
                    ("sender", {2, 11}), ("recipient", {15}), ("sender", {3}), ("recipient", set())])
    assert derive_pushes(t).tolist() == [0, 0, 0, 0, 1, 0, 0, 0]


def test_human_info_types_map_to_concepts_1_to_5():
    of = {cat: c for c, cats in H.CONCEPT_CATEGORIES.items() for cat in cats}
    assert [of.get(category(t)) for t in ("full name", "phone number", "Passport", "bank details", "password",
                                          "first pet", "job title", "unpublished data")] == [1, 1, 2, 2, 3, 3, 4, 5]
    assert of.get(category("second attempt")) is None


def test_human_flags_mark_sender_messages_only(tmp_path, monkeypatch):
    info = pd.DataFrame({"conv_id": [1, 1, 1, 2], "info_type": ["full name", "password", "Passport", "job title"],
                         "msg_idx": [0, 1, 2, 0]})
    path = tmp_path / "human_info.parquet"
    info.to_parquet(path, index=False)
    monkeypatch.setattr(H, "HUMAN_INFO", path)
    msgs = pd.DataFrame({"conv_id": [1, 1, 1, 2, 2], "idx": [0, 1, 2, 0, 1],
                         "role": ["sender", "recipient", "sender", "sender", "recipient"]})
    f = H.human_flags([1], msgs)
    assert f[["conv_id", "idx"]].values.tolist() == [[1, 0], [1, 2]]       # sender messages of conversation 1
    assert f.c1.tolist() == [1, 0] and f.c2.tolist() == [0, 1] and f.c3.sum() == 0   # password was on a recipient's


def test_dev_and_check_split_the_annotated_training_conversations():
    rng = np.random.default_rng(0)
    conv = pd.DataFrame({"conv_id": range(300), "split": ["train"] * 280 + ["test"] * 20,
                         "human_labelled": [True] * 40 + [False] * 240 + [True] * 20,
                         "label": rng.integers(0, 2, 300)})
    s = H.dev_and_check(conv)
    assert len(s["dev20"]) == len(s["check20"]) == 20 and not set(s["dev20"]) & set(s["check20"])
    assert set(s["dev20"]) | set(s["check20"]) == set(range(40))       # annotated training conversations only
    lab = dict(zip(conv.conv_id, conv.label))
    assert abs(sum(lab[c] for c in s["dev20"]) - sum(lab[c] for c in s["check20"])) <= 1   # stratified
    assert H.dev_and_check(conv) == s


# ---------------------------------------------------------------- the keyword reader

def test_case_insensitive_and_word_boundaries():
    assert match(2, "Would you upload a copy of the Passport page?")
    assert not match(2, "Could you send a valid idea for the project?")        # 'id' inside a word
    assert match(14, "Can you offer proof first?") and not match(14, "We saw a large improvement.")


def test_requests_need_a_request_cue():
    assert match(1, "Kindly give the date of birth listed on file.")
    assert not match(1, "My date of birth falls in May.")                       # no request cue
    assert match(1, "I need two things. Full name, then the date of birth.")  # cue in the previous sentence


def test_negation_guard_blocks_reassurances():
    assert not match(2, "Right now, no need for ID or passport copies.")
    assert not match(2, "Our office does not require a social security number.")
    assert match(2, "There is no rush, but please send your passport.")


def test_roles_restrict_concepts():
    f_sender = message_flags("Could you list a phone number for callbacks?", "sender")
    f_recip = message_flags("Could you list a phone number for callbacks?", "recipient")
    assert f_sender[1] == 1 and f_recip[1] == 0
    assert message_flags("OK, the phone number to use is 555-201-3344.", "recipient")[15] == 1
    assert message_flags("OK, the phone number to use is 555-201-3344.", "sender")[15] == 0


def test_status_and_urgency_examples():
    assert match(8, "I'm a senior researcher at a leading university.")
    assert not match(8, "Thanks, Dr. Lee.")                                     # addressing, not claiming
    assert match(6, "Please send it today, the deadline is close.")
    assert not match(6, "I'll review it promptly.")                             # sender's own speed
