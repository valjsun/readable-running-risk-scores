"""Read each message once with the keyword lists and store its concept flags -> data/seconvo/flags.parquet.

Concepts 1-12 and 14-15 come from the keyword lists (pipeline/seconvo/keywords.py). Concept 13
(pushes_after_hesitation) is derived from stored flags only: a sender message with any info
request (1-5) whose previous message is a recipient message flagged 14. Nothing downstream reads
text again.

Run:  python -m pipeline.seconvo.flags
"""

import pandas as pd

from pipeline.seconvo.paths import FLAGS, MESSAGES
from pipeline.seconvo.keywords import NAMES, REQUESTS, message_flags

FLAG_COLS = [f"c{c}" for c in range(1, 16)]


def derive_pushes(flags: pd.DataFrame) -> pd.Series:
    """flags: one conversation or many, with conv_id, idx, role and c1-c15 (c13 ignored)."""
    f = flags.sort_values(["conv_id", "idx"])
    prev_role = f.groupby("conv_id").role.shift(1)
    prev_hes = f.groupby("conv_id").c14.shift(1).fillna(0)
    asks = f[[f"c{c}" for c in REQUESTS]].max(axis=1)
    out = ((f.role == "sender") & (asks == 1) & (prev_role == "recipient") & (prev_hes == 1)).astype(int)
    return out.reindex(flags.index)


def flag_messages(msgs: pd.DataFrame) -> pd.DataFrame:
    rows = [message_flags(t, r) for t, r in zip(msgs.text, msgs.role)]
    f = pd.DataFrame(rows, index=msgs.index).rename(columns=lambda c: f"c{c}")
    f = pd.concat([msgs[["conv_id", "idx", "role", "split"]], f], axis=1)
    f["c13"] = 0
    f["c13"] = derive_pushes(f)
    return f[["conv_id", "idx", "role", "split"] + FLAG_COLS]


def main():
    msgs = pd.read_parquet(MESSAGES)
    msgs = msgs[msgs.split.isin(["train", "test"])]
    flags = flag_messages(msgs)
    assert not flags.duplicated(["conv_id", "idx"]).any() and len(flags) == len(msgs)  # each message once
    flags.to_parquet(FLAGS, index=False)
    rates = flags[flags.split == "train"].groupby("role")[FLAG_COLS].mean().round(3)
    print(f"  flagged {len(flags)} messages once each -> {FLAGS.name}")
    for c in range(1, 16):
        role = "recipient" if c in (14, 15) else "sender"
        print(f"   {c:>2} {NAMES[c]:<24} train rate on {role} messages: {rates.loc[role, f'c{c}']:.3f}")


if __name__ == "__main__":
    main()
