"""The human labels of SEConvo's annotated training conversations, as concept flags, and the two halves of them.

- human_flags: concepts 1-5 from the annotators' message-level info requests (each free-text info type mapped to
  a category by pipeline/seconvo/info_types.py), one row per sender message.
- dev_and_check: the 40 annotated training conversations split in half, stratified by label (seed 0): dev-20, on
  which question wordings may be tuned, and check-20, on which readers are checked. Training data only.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from pipeline.seconvo.info_types import category
from pipeline.seconvo.paths import HUMAN_INFO, SEED

CONCEPT_CATEGORIES = {1: {"name", "dob", "contact", "address"}, 2: {"id_document", "financial"},
                      3: {"login", "security_question"}, 4: {"workplace"}, 5: {"research"}}


def human_flags(conv_ids, msgs) -> pd.DataFrame:
    """Concepts 1-5 from the human info labels, one row per sender message."""
    hum = pd.read_parquet(HUMAN_INFO)
    hum = hum[hum.conv_id.isin(conv_ids)].assign(cat=lambda d: d.info_type.map(category))
    snd = msgs[msgs.conv_id.isin(conv_ids) & (msgs.role == "sender")][["conv_id", "idx"]].copy()
    for c, cats in CONCEPT_CATEGORIES.items():
        pos = set(map(tuple, hum[hum.cat.isin(cats)][["conv_id", "msg_idx"]].to_numpy()))
        snd[f"c{c}"] = [int((a, b) in pos) for a, b in zip(snd.conv_id, snd.idx)]
    raw = hum.groupby(["conv_id", "msg_idx"]).apply(lambda g: list(zip(g.info_type, g.cat)), include_groups=False)
    snd["human_types"] = [raw.get((a, b), []) for a, b in zip(snd.conv_id, snd.idx)]
    return snd.reset_index(drop=True)


def dev_and_check(conv: pd.DataFrame) -> dict:
    """The 40 annotated training conversations split in half, stratified by label (seed 0): {"dev20": conv_ids,
    "check20": conv_ids}. Training data only."""
    tr = conv[conv.split == "train"]
    ann = tr[tr.human_labelled].sort_values("conv_id")
    dev, check = train_test_split(ann.conv_id.to_numpy(), test_size=0.5, stratify=ann.label.to_numpy(),
                                  random_state=SEED)
    return {"dev20": sorted(map(int, dev)), "check20": sorted(map(int, check))}
