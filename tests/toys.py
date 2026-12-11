"""Hand-made toy conversations for the pipeline tests (no corpus text anywhere)."""

import numpy as np
import pandas as pd

from pipeline import concepts as K

S, R = "sender", "recipient"


def conv(rows, concepts=None):
    """rows: [(role, {concept numbers flagged})] -> (is_sender (n,), F (n, C)) for the asked concepts."""
    concepts = concepts or K.concept_set("B")
    cols = [c.num for c in K.asked(concepts)]
    is_sender = np.array([role == S for role, _ in rows])
    F = np.array([[int(n in flagged) for n in cols] for _, flagged in rows], dtype=np.int8)
    return is_sender, F


def flags_frame(convs: dict) -> pd.DataFrame:
    """{conv_id: rows} -> a flags table in the layout of pipeline/seconvo/flags.py (conv_id, idx, role, c1-c15)."""
    out = []
    for cid, rows in convs.items():
        for i, (role, flagged) in enumerate(rows):
            out.append({"conv_id": cid, "idx": i, "role": role, **{f"c{n}": int(n in flagged) for n in range(1, 16)}})
    return pd.DataFrame(out)


def random_flags(rng, n, concepts, rate=0.15):
    """A random conversation that alternates speakers, with role-consistent random flags."""
    is_sender = np.array([i % 2 == 0 for i in range(n)])
    asked = K.asked(concepts)
    F = np.zeros((n, len(asked)), np.int8)
    for j, c in enumerate(asked):
        on_role = is_sender if c.role == S else ~is_sender
        F[:, j] = (rng.random(n) < rate) & on_role
    return is_sender, F
