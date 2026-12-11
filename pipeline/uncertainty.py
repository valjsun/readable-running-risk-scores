"""Part 3: carrying the reader's doubt into the risk (Conceptual Safeguards).

The card learns from true labels; at prediction, each concept-message is drawn as yes with the reader's
probability (independently), the memory features (and concept 13) are recomputed on every draw, and
the card's risk is averaged over N_DRAWS draws with a fixed seed. Yes/no runs cut at HARD_CUT instead.
"""

import numpy as np
import pandas as pd

from pipeline import concepts as K
from pipeline import memory
from pipeline.agreement import kappa
from pipeline.config import GRADED_LEVELS, HARD_CUT, KAPPA_CONCRETE, LABELS_DIR, N_DRAWS, PIPE, REASK_BAND, SEED


def hard(P, cut=HARD_CUT) -> np.ndarray:
    """Yes iff p > cut, so a refused concept (p = 0.5) counts as no."""
    return (np.asarray(P, float) > cut).astype(np.int8)


def rng_for(conv_id: int, seed: int = SEED) -> np.random.Generator:
    """One generator per conversation, so draws don't depend on the order conversations are scored in."""
    return np.random.default_rng([int(seed), int(conv_id)])


def draws(P, n_draws: int = N_DRAWS, rng: np.random.Generator | None = None) -> np.ndarray:
    """(n_draws, n, C) 0/1: each concept-message is yes with its probability, independently."""
    P = np.asarray(P, float)
    rng = rng if rng is not None else np.random.default_rng(SEED)
    return (rng.random((n_draws,) + P.shape) < P[None]).astype(np.int8)


def fixed_columns(concepts) -> int:
    """How many of the last columns are graded levels (part 3 run 3): fixed 0/1 values, never drawn."""
    keys = [c.key for c in K.asked(concepts)]
    k = sum(K.GRADE_SEP in key for key in keys)
    if k and any(K.GRADE_SEP not in key for key in keys[-k:]):
        raise ValueError("graded levels must be the last columns")
    return k


def propagate(P, is_sender, concepts, risk_of, n_draws: int = N_DRAWS, rng=None):
    """Mean risk after every message and its Monte Carlo standard error, both (n,).

    risk_of(X, info) -> (D, n) risks from the features X (D, n, n_features) of `memory.features`. Graded-level
    columns (fixed 0/1) are appended to every draw as they are, so the other concepts' draws use the same random
    numbers as in a run without them."""
    P = np.asarray(P, float)
    k = fixed_columns(concepts)
    if k:
        D = draws(P[:, :-k], n_draws, rng)
        fixed = np.broadcast_to((P[:, -k:] > 0.5).astype(np.int8), (D.shape[0], P.shape[0], k))
        D = np.concatenate([D, fixed], axis=2)
    else:
        D = draws(P, n_draws, rng)
    X, info = memory.features(D, is_sender, concepts)
    risk = np.asarray(risk_of(X, info), float)
    if len(risk) < 2:
        return risk.mean(axis=0), np.zeros(risk.shape[1])
    return risk.mean(axis=0), risk.std(axis=0, ddof=1) / np.sqrt(len(risk))


def predict_hard(P, is_sender, concepts, risk_of, cut=HARD_CUT) -> np.ndarray:
    """Risk after every message from the reader's yes/no labels, (n,)."""
    X, info = memory.features(hard(P, cut), is_sender, concepts)
    return np.asarray(risk_of(X, info), float)[0]


def graded(P, levels=GRADED_LEVELS) -> np.ndarray:
    """(n, C, len(levels)) 0/1: "maybe" p > 0.3 and "clearly" p > 0.7 (part 3 run 3, vague concepts)."""
    P = np.asarray(P, float)
    return np.stack([(P > lv) for lv in levels], axis=-1).astype(np.int8)


GRADE_NAMES = ("maybe", "clearly")      # the names of GRADED_LEVELS' two levels


def graded_bundle(concepts, P_list, T_list, vague_keys, levels=GRADED_LEVELS):
    """Part 3 run 3: each vague concept of the set gets one column per graded level of the reader's probability
    ("maybe" p > 0.3, "clearly" p > 0.7), with the same 0/1 values in P and T, so the card learns them and
    propagation keeps them fixed. Returns (concepts, P_list, T_list) with the new columns after the set's own."""
    asked = [c.key for c in K.asked(concepts)]
    vague = [c for c in K.asked(concepts) if c.key in set(vague_keys)]
    extra = [K.graded_concept(c, name) for c in vague for name in GRADE_NAMES]
    cols = [asked.index(c.key) for c in vague]

    def levels_of(P):
        return graded(np.asarray(P, float)[:, cols], levels).reshape(len(P), -1).astype(float)

    P_ext = [np.concatenate([np.asarray(P, float), levels_of(P)], axis=1) for P in P_list]
    T_ext = [np.concatenate([np.asarray(T, float), levels_of(P)], axis=1) for T, P in zip(T_list, P_list)]
    return list(concepts) + extra, P_ext, T_ext


def concrete_or_vague(a: dict, b: dict, weights: dict, threshold: float = KAPPA_CONCRETE) -> dict:
    """{concept: (weighted kappa, "concrete" | "vague")} from two labellers' 0/1 labels on the same messages and
    each message's sample weight. The split is weighted, as agreed (plan part 3; results/pipeline-labels/README.md):
    the weights are required, so no caller can get the unweighted split, which is only a check in
    pipeline/agreement.py."""
    out = {}
    for c in a:
        k = kappa(a[c], b[c], weights[c])
        out[c] = (k, "concrete" if k is not None and k >= threshold else "vague")
    return out


def agreed_split(labels_dir=LABELS_DIR, pipe=PIPE) -> dict:
    """The split part 3 run 3 uses: GPT-6.2 (Sol) against the final Opus labels on the GPT-6.2 sample, kappa weighted
    by the sample's weights (stratum size / sampled). {concept: (kappa, side)}."""
    from pipeline import labels as L

    sol, opus = L.read(labels_dir / "gpt62_sample.parquet"), L.read(labels_dir / "opus.parquet")
    w = pd.read_parquet(pipe / "gpt62_sample.parquet")[["conv_id", "idx", "weight"]]
    m = sol.merge(opus, on=["conv_id", "idx", "concept"], suffixes=("", "_opus")).merge(w, on=["conv_id", "idx"])
    a, b, ws = {}, {}, {}
    for c, g in m.groupby("concept"):
        a[c] = (g.p.fillna(0.5) > 0.5).astype(int).to_numpy()
        b[c] = (g.p_opus.fillna(0.5) > 0.5).astype(int).to_numpy()
        ws[c] = g.weight.to_numpy()
    return concrete_or_vague(a, b, ws)


def reask_mask(P, band=REASK_BAND) -> np.ndarray:
    """Concept-messages whose probability is strictly inside the band; these are asked again."""
    P = np.asarray(P, float)
    return (P > band[0]) & (P < band[1])
