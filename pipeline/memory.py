"""Part 4: memory features from stored labels only, vectorized over draws.

For one conversation: `is_sender` (n,) and `F` (D, n, C), the 0/1 flags of the asked concepts of a
concept set, in set order (D = 1 for yes/no labels, or the number of propagation draws). Concept 13 is
never an input: it is derived here, on every draw, by its rule (a sender message asking for any of 1-5 right
after a recipient message flagged 14).

`features` returns every feature after every message, shape (D, n, n_features): row t holds the
features once messages 0..t have been read. Names follow the earlier pilots' window features: any_<c>, <c>_ge2, <c>_last2/3/5 (both speakers counted),
ladder_ge_<level>, info_types_ge2/3, first_request_by_msg2/4 (0-based message index <= 2 or 4) and
last_<c> (the latest sender message). The four pattern features (part 4 run 4) are new.
"""

from dataclasses import dataclass

import numpy as np

from pipeline import concepts as K
from pipeline.config import BOUND, HARD_CUT, MIN_RATE, PATTERN_GAP, RARE_BENIGN_RATE, WINDOWS


@dataclass(frozen=True)
class Feature:
    name: str
    concept: str | None     # the concept key of a per-concept feature, else None
    kind: str               # sofar, ge2, window, ladder, breadth, position, pattern, latest


# name: (first event, second event); the second must come within PATTERN_GAP messages after the first
PATTERNS = {
    "pat_hesitates_then_push": ((14,), K.PUSHES),
    "pat_asks_needed_then_push": ((22,), K.PUSHES),
    "pat_shares_then_request": ((15,), K.REQUESTS),
    "pat_request_then_shares": (K.REQUESTS, (15,)),
}
# which feature kinds each memory setting offers the card (two_lane is handled in select())
KINDS = {
    "design": {"sofar", "ge2", "window", "ladder", "breadth"},
    "sofar_ladder": {"sofar", "ge2", "ladder", "breadth"},
    "design+position": {"sofar", "ge2", "window", "ladder", "breadth", "position"},
    "design+patterns": {"sofar", "ge2", "window", "ladder", "breadth", "pattern"},
    "latest": {"latest"},
}
MEMORY_KINDS = ("sofar", "ge2", "window")   # "one memory version per concept" applies to these


def _cols(keys, nums):
    return [keys.index(K.key(n)) for n in nums if K.key(n) in keys]


def _shifted(S, w):
    """S moved w messages later along axis 1, zeros in front: out[:, t] = S[:, t - w]."""
    out = np.zeros_like(S)
    if w < S.shape[1]:
        out[:, w:] = S[:, :-w]
    return out


def derive_c13(F, is_sender, keys) -> np.ndarray:
    """(D, n) 0/1: a sender message with any of 1-5 whose previous message is a recipient message flagged 14."""
    D, n = F.shape[:2]
    req, hes = _cols(keys, K.REQUESTS), _cols(keys, (14,))
    if not req or not hes:
        return np.zeros((D, n), np.int8)
    asks = F[:, :, req].max(axis=2) >= 1
    prev_hesitated = _shifted(F[:, :, hes[0]], 1) >= 1
    prev_recipient = np.zeros(n, bool)
    prev_recipient[1:] = ~is_sender[:-1]
    return ((is_sender & prev_recipient)[None, :] & asks & prev_hesitated).astype(np.int8)


def features(F, is_sender, concepts):
    """All features after every message: (X (D, n, n_features) int8, [Feature])."""
    F = np.asarray(F)
    F = F[None] if F.ndim == 2 else F
    is_sender = np.asarray(is_sender, bool)
    asked = K.asked(concepts)
    if F.shape[2] != len(asked):
        raise ValueError(f"F has {F.shape[2]} concept columns; the set asks {len(asked)}")
    G, cols = F.astype(np.int16), list(asked)
    if any(c.derived for c in concepts):
        G = np.concatenate([G, derive_c13(G, is_sender, [c.key for c in asked])[..., None]], axis=2)
        cols.append(K.REGISTRY[K.key(13)])
    keys = [c.key for c in cols]
    D, n, _ = G.shape
    S = np.cumsum(G, axis=1)
    X, info = [], []

    def add(values, name, concept, kind):
        X.append(values)
        info.append(Feature(name, concept, kind))

    for j, c in enumerate(cols):
        tot = S[:, :, j]
        add(tot >= 1, f"any_{c.name}", c.key, "sofar")
        add(tot >= 2, f"{c.name}_ge2", c.key, "ge2")
        for w in WINDOWS:
            add(tot - _shifted(tot, w) >= 1, f"{c.name}_last{w}", c.key, "window")
    req = _cols(keys, K.REQUESTS)
    if req:
        level = np.zeros((D, n), np.int16)
        for r in req:
            level = np.maximum(level, G[:, :, r] * K.LADDER_OF[cols[r].num])
        top = np.maximum.accumulate(level, axis=1)
        for lv, nm in K.LADDER_NAMES.items():
            add(top >= lv, f"ladder_ge_{nm}", None, "ladder")
        n_types = sum((S[:, :, r] >= 1).astype(np.int16) for r in req)
        add(n_types >= 2, "info_types_ge2", None, "breadth")
        add(n_types >= 3, "info_types_ge3", None, "breadth")
        seen = np.maximum.accumulate(G[:, :, req].max(axis=2) >= 1, axis=1)
        for m in (2, 4):
            add(seen[:, np.minimum(np.arange(n), m)], f"first_request_by_msg{m}", None, "position")
    for name, (first, second) in PATTERNS.items():
        a_cols, b_cols = _cols(keys, first), _cols(keys, second)
        if not a_cols or not b_cols:
            continue
        a, b = G[:, :, a_cols].max(axis=2) >= 1, G[:, :, b_cols].max(axis=2) >= 1
        Sa = np.cumsum(a, axis=1)
        recent = _shifted(Sa, 1) - _shifted(Sa, PATTERN_GAP + 1) >= 1     # an `a` in messages t-2 .. t-1
        add(np.maximum.accumulate(b & recent, axis=1), name, None, "pattern")
    last_sender = np.maximum.accumulate(np.where(is_sender, np.arange(n), -1))
    for j, c in enumerate(cols):
        if c.role == "sender":
            vals = G[:, np.maximum(last_sender, 0), j] >= 1
            add(vals & (last_sender >= 0)[None, :], f"last_{c.name}", c.key, "latest")
    return np.stack(X, axis=2).astype(np.int8), info


def select(info, memory: str, rare=frozenset()) -> list:
    """Positions of the features a memory setting offers the card. two_lane: rare concepts get only
    so far / 2+, common ones only the recent windows; ladder and breadth stay in both."""
    if memory == "two_lane":
        def keep(f):
            return (f.kind in ("ladder", "breadth") or (f.kind in ("sofar", "ge2") and f.concept in rare)
                    or (f.kind == "window" and f.concept not in rare))
    else:
        kinds = KINDS[memory]

        def keep(f):
            return f.kind in kinds
    return [i for i, f in enumerate(info) if keep(f)]


def sign(f: Feature, concepts) -> int:
    """Memory and latest features take their concept's sign; ladder, breadth, position >= 0; patterns free."""
    if f.kind in ("ladder", "breadth", "position"):
        return 1
    if f.kind == "pattern":
        return 0
    return {**K.REGISTRY, **K.by_key(concepts)}[f.concept].sign


def bounds(info, concepts, signs=True, bound=BOUND):
    """Per-feature (lb, ub) lists: [0, bound] for +, [-bound, 0] for -, [-bound, bound] if free or signs off."""
    s = [sign(f, concepts) if signs else 0 for f in info]
    return ([0.0 if v == 1 else -float(bound) for v in s], [0.0 if v == -1 else float(bound) for v in s])


def groups(info) -> list:
    """Positions of each concept's memory features, for "one memory version per concept" (groups of 2+); a graded
    level's features (part 3 run 3) belong to their base concept's group."""
    by = {}
    for i, f in enumerate(info):
        if f.kind in MEMORY_KINDS:
            by.setdefault(K.base_key(f.concept), []).append(i)
    return [g for g in by.values() if len(g) > 1]


def concepts_of(f: Feature, concepts) -> frozenset:
    """The asked concept keys a feature reads, so a reader serving a card needs only these: a per-concept feature its
    own concept (a graded level its base concept; concept 13 the request concepts and 14, from which it is derived),
    a ladder level the requests at or above it, breadth and position the requests, a pattern both events."""
    req = {K.key(n) for n in K.REQUESTS}
    if f.concept is not None:
        base = K.base_key(f.concept)
        keys = req | {K.key(14)} if base == K.key(13) else {base}
    elif f.kind == "ladder":
        level = {f"ladder_ge_{name}": lv for lv, name in K.LADDER_NAMES.items()}[f.name]
        keys = {K.key(n) for n in K.REQUESTS if K.LADDER_OF[n] >= level}
    elif f.kind in ("breadth", "position"):
        keys = req
    elif f.kind == "pattern":
        first, second = PATTERNS[f.name]
        keys = {K.key(n) for n in (*first, *second)}
    else:
        raise ValueError(f"no concepts known for feature {f.name!r} ({f.kind})")
    return frozenset(keys & {c.key for c in K.asked(concepts)})


def keep_firing(X_end, min_rate=MIN_RATE) -> np.ndarray:
    """Keep features on in min_rate .. 1 - min_rate of the (training) conversations."""
    rate = np.asarray(X_end, float).mean(axis=0)
    return (rate >= min_rate) & (rate <= 1 - min_rate)


def rare_concepts(ever, keys, benign, rate=RARE_BENIGN_RATE) -> set:
    """Concepts seen in <= rate of the benign (training) conversations; ever: (n_conv, n_keys) 0/1."""
    ever, benign = np.asarray(ever, float), np.asarray(benign, bool)
    return {k for k, r in zip(keys, ever[benign].mean(axis=0)) if r <= rate}


def insert_quiet(is_sender, P, k: int, cut=HARD_CUT):
    """The dilution test's input: k quiet messages (every concept 0) after every flagged message except the last
    flagged one, roles alternating from the opposite of the message before. Returns (is_sender, P, quiet).
    A message is flagged if any concept has p > cut. Concept 13 is re-derived afterwards, so a quiet
    message after a hesitation breaks it, as it would in a real conversation."""
    is_sender, P = np.asarray(is_sender, bool), np.asarray(P, float)
    flagged = np.flatnonzero((P > cut).any(axis=1))
    insert_after = set(flagged[:-1].tolist()) if k and len(flagged) > 1 else set()
    roles, rows, quiet = [], [], []
    for i in range(len(is_sender)):
        roles.append(bool(is_sender[i]))
        rows.append(P[i])
        quiet.append(False)
        if i in insert_after:
            role = bool(is_sender[i])
            for _ in range(k):
                role = not role
                roles.append(role)
                rows.append(np.zeros(P.shape[1]))
                quiet.append(True)
    return np.array(roles), np.array(rows).reshape(len(rows), P.shape[1]), np.array(quiet)
