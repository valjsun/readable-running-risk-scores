"""SEConvo JSON -> parquet tables (data/seconvo/), with the train/test split.

Field names checked against the downloaded files and the record's README (16 Nov 2026):
each file has a top-level "Conversations" list; each item has "Conversation" (a list of
{"Name", "Message"}) and "GroundTruth" with ConversationID, IsMalicious, Multi, Scenario;
the annotated files add Ambiguity, FirstPII, NumPIIMessages and PII (a list of
{"Name": info type, "Messages": [0-based message indices]}).

Roles: the sender is the Name of the first message (as in ConvoSentinel's code); every other
message by that Name is a sender message, and the rest are recipient messages.

Split: test = annotated_test.json (the paper's 360); train = every other file, minus the
conversations that duplicate a test conversation (same ConversationID, or TF-IDF cosine above
DUP_COSINE on the whole transcript, with the vectorizer fit on the training pool only).

Run:  python -m pipeline.seconvo.load
"""

import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from pipeline.seconvo.paths import CONVERSATIONS, DROPPED, DUP_COSINE, FILES, HUMAN_INFO, MESSAGES, RAW

DATA_FILES = [f for f in FILES if f.endswith(".json")]
TEST_FILE = "annotated_test.json"


def parse_conversations(convs, name):
    """One file's "Conversations" list -> (messages, conversation rows, human info rows)."""
    msgs, rows, info = [], [], []
    for c in convs:
        gt, conv = c["GroundTruth"], c["Conversation"]
        cid = int(gt["ConversationID"])
        sender = conv[0]["Name"]
        for i, m in enumerate(conv):
            msgs.append({"conv_id": cid, "idx": i, "name": m["Name"],
                         "role": "sender" if m["Name"] == sender else "recipient",
                         "text": m["Message"], "n_words": len(m["Message"].split())})
        annotated = "PII" in gt
        rows.append({"conv_id": cid, "file": name, "label": int(bool(gt["IsMalicious"])),
                     "scenario": gt["Scenario"], "multi": bool(gt["Multi"]),
                     "human_labelled": annotated, "n_messages": len(conv),
                     "n_speakers": len({m["Name"] for m in conv}),
                     "ambiguity": gt.get("Ambiguity"), "first_pii": gt.get("FirstPII"),
                     "num_pii_messages": gt.get("NumPIIMessages")})
        for p in gt.get("PII", []):
            for j in p["Messages"]:
                info.append({"conv_id": cid, "info_type": p["Name"], "msg_idx": int(j)})
    return msgs, rows, info


def read_file(name):
    return parse_conversations(json.loads((RAW / name).read_text())["Conversations"], name)


def transcripts(messages: pd.DataFrame) -> pd.Series:
    return messages.sort_values(["conv_id", "idx"]).groupby("conv_id").text.agg(" \n ".join)


def find_test_duplicates(train_text: pd.Series, test_text: pd.Series, cosine=DUP_COSINE):
    """Training conversations that duplicate a test conversation.

    train_text / test_text: transcripts indexed by conv_id. Returns (dropped: {conv_id: reason},
    nearest cosine to any test conversation for every training conversation).
    """
    dropped = {cid: "same_id" for cid in train_text.index.intersection(test_text.index)}
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1).fit(train_text.values)
    sims = linear_kernel(vec.transform(train_text.values), vec.transform(test_text.values))
    nearest = pd.Series(sims.max(axis=1), index=train_text.index)
    for cid, s in nearest.items():
        if s > cosine and cid not in dropped:
            dropped[cid] = "near_copy"
    return dropped, nearest


def build():
    msgs, rows, info = [], [], []
    for name in DATA_FILES:
        m, r, i = read_file(name)
        msgs += m
        rows += r
        info += i
    messages, conv, human = pd.DataFrame(msgs), pd.DataFrame(rows), pd.DataFrame(info)
    # checked on the real files: ConversationID is unique across all four files
    assert conv.conv_id.is_unique, "ConversationID repeats across files"
    assert (messages.groupby("conv_id").size().reindex(conv.conv_id).to_numpy() == conv.n_messages).all()

    # leakage: drop training conversations that duplicate a test conversation
    text = transcripts(messages)
    is_test = (conv.file == TEST_FILE).to_numpy()
    dropped, nearest = find_test_duplicates(text[conv.conv_id[~is_test]], text[conv.conv_id[is_test]])
    conv["nearest_test_cosine"] = conv.conv_id.map(nearest)
    conv["split"] = np.where(is_test, "test", np.where(conv.conv_id.isin(dropped), "dropped", "train"))

    messages = messages.merge(conv[["conv_id", "split"]], on="conv_id", validate="m:1")
    messages[["conv_id", "idx", "name", "role", "split", "n_words", "text"]].to_parquet(MESSAGES, index=False)
    conv.to_parquet(CONVERSATIONS, index=False)
    human.to_parquet(HUMAN_INFO, index=False)
    DROPPED.write_text(json.dumps({"rule": f"same ConversationID as a test conversation, or TF-IDF "
                                           f"cosine > {DUP_COSINE} to one",
                                   "dropped": {str(k): v for k, v in dropped.items()}}, indent=1))
    print(f"  {len(conv)} conversations, {len(messages)} messages, {len(human)} human info rows; "
          f"split: {conv.split.value_counts().to_dict()}")
    return messages, conv, human


if __name__ == "__main__":
    build()
