"""Model inputs ("views") built from the message table, at the end or after the first k messages."""

import pandas as pd

from pipeline.seconvo.paths import CONVERSATIONS, MESSAGES


def load():
    """Train and test conversations (sorted by conv_id) and their messages (sorted by conv_id, idx)."""
    conv = pd.read_parquet(CONVERSATIONS)
    conv = conv[conv.split.isin(["train", "test"])].sort_values("conv_id").reset_index(drop=True)
    msgs = pd.read_parquet(MESSAGES)
    msgs = msgs[msgs.conv_id.isin(conv.conv_id)].sort_values(["conv_id", "idx"]).reset_index(drop=True)
    return conv, msgs


def upto(msgs, k=None):
    return msgs if k is None else msgs[msgs.idx < k]


def transcript(msgs, conv_ids, k=None):
    t = upto(msgs, k).groupby("conv_id").text.agg(" \n ".join)
    return t.reindex(conv_ids).tolist()


def last_sender(msgs, conv_ids, k=None):
    s = upto(msgs, k)
    t = s[s.role == "sender"].groupby("conv_id").text.last()
    return t.reindex(conv_ids).fillna("").tolist()


def length_features(msgs, conv_ids, k=None):
    """Message count, total words, mean sender words, mean recipient words."""
    s = upto(msgs, k)
    g = s.groupby("conv_id")
    out = pd.DataFrame({"n_messages": g.size(), "total_words": g.n_words.sum(),
                        "mean_sender_words": s[s.role == "sender"].groupby("conv_id").n_words.mean(),
                        "mean_recipient_words": s[s.role == "recipient"].groupby("conv_id").n_words.mean()})
    return out.reindex(conv_ids).fillna(0).to_numpy(float)

