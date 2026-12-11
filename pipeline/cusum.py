"""Exploratory (Dec 6; training folds only, never scored on test): a CUSUM-style version of the card.

The card on the latest message only (bar 1's baseline) gives each sender message points from that message's own
concepts. The CUSUM adds them up with an allowance k: after each sender message, S = max(0, S + points - k), and
recipient messages leave S as it is, since the latest-message card reads only sender messages. The alarm fires the
first time S reaches h.

The final card's lines are all positive, so its risk only climbs (one of the five fold cards behind the out-of-fold
numbers has a -1 line, so there it can fall back). S can forget: each quiet sender message pulls it down by k, which
is what the dilution test (part 4: quiet messages inserted after the flagged ones) probes. With k = 0 a quiet message
leaves S as it is; only a message with negative points (the latest-message card has two such lines) lowers it.

Like the card, the CUSUM predicts with the reader's probabilities. S is computed on each of the card's Monte Carlo
draws of the yes/no answers (the same draws: 1,000, seed 0, one generator per conversation) and averaged over them;
the yes/no version runs once on the reader's yes/no labels (p > 0.5).

k and h are chosen as the card's threshold is: on the training conversations' out-of-fold statistics (each
conversation scored by its fold's latest-message card), the macro F1 maximum for first crossing. For each k, h is
picked by `choose_threshold`; then the k with the highest macro F1 is kept (ties: the smaller k).
"""

import numpy as np
from sklearn.metrics import roc_auc_score

from pipeline.metrics import choose_threshold, macro_f1
from pipeline import decision as DEC
from pipeline import memory
from pipeline import uncertainty as U

K_GRID = tuple(float(k) for k in np.arange(0.0, 10.25, 0.5))   # the allowance k, in points
DILUTION_KS = (1, 2, 3, 4, 5)                                     # as part 4 (pipeline/parts.py)


def message_points(X, info, model) -> np.ndarray:
    """(D, n): the latest-message card's points (without the intercept) after every message, from the feature tensor
    of memory.features (D, n, n_features). At a recipient message they repeat the latest sender message's points."""
    names = [f.name for f in info]
    pos = [names.index(nm) for nm in model["names"]]
    return np.asarray(X, float)[..., pos] @ np.asarray(model["card"].points, float)


def cusum(x, is_sender, ks) -> np.ndarray:
    """(len(ks), D, n): S after every message for each allowance k. S starts at 0; at a sender message
    S = max(0, S + x - k); at a recipient message S stays as it is. x: (D, n), or (n,) for one sequence."""
    x = np.atleast_2d(np.asarray(x, float))
    is_sender = np.asarray(is_sender, bool)
    if x.shape[1] != len(is_sender):
        raise ValueError(f"{x.shape[1]} points for {len(is_sender)} messages")
    k = np.asarray(ks, float)[:, None]
    S = np.zeros((len(k), x.shape[0]))
    out = np.empty((len(k),) + x.shape)
    for t in range(x.shape[1]):
        if is_sender[t]:
            S = np.maximum(0.0, S + x[None, :, t] - k)
        out[:, :, t] = S
    return out


def features(P, is_sender, concepts, n_draws: int, rng=None, hard: bool = False):
    """The feature tensor (X, info) on the card's Monte Carlo draws of the reader's answers (U.draws, as
    U.propagate draws them), or once on the yes/no labels (hard=True)."""
    if U.fixed_columns(concepts):
        raise ValueError("graded levels are not supported here")
    D = U.hard(P)[None] if hard else U.draws(P, n_draws, rng)
    return memory.features(D, is_sender, concepts)


def statistic(X, info, is_sender, model, ks) -> np.ndarray:
    """(len(ks), n): the CUSUM after every message for each k, averaged over the draws in X."""
    return cusum(message_points(X, info, model), is_sender, ks).mean(axis=1)


def choose(y, highest, ks) -> dict:
    """k and h by the card's threshold rule. highest (len(ks), n_conv): each conversation's highest statistic for
    each k (first crossing flags it iff that reaches h). For each k, h = choose_threshold (the macro F1 maximum;
    ties: the lowest cut); then the k with the highest macro F1 (ties: the smaller k)."""
    y, highest = np.asarray(y), np.asarray(highest, float)
    rows = []
    for i, k in enumerate(ks):
        h = choose_threshold(y, highest[i])
        pred = highest[i] >= h
        rows.append({"k": float(k), "h": float(h), "macro_f1": float(macro_f1(y, pred)),
                     "caught": float(pred[y == 1].mean()), "false_alarms": float(pred[y == 0].mean()),
                     "auroc": float(roc_auc_score(y, highest[i])) if len(np.unique(highest[i])) > 1 else 0.5})
    best = max(range(len(rows)), key=lambda i: (rows[i]["macro_f1"], -i))
    return {"k": rows[best]["k"], "h": rows[best]["h"], "index": best, "by_k": rows}


def nested(y, highest, ks, fold_pos) -> np.ndarray:
    """Flags with k and h chosen on the other folds only: each fold's conversations are flagged by the pair chosen
    on the other four. This shows how much choosing them on the same out-of-fold statistics adds."""
    y, highest = np.asarray(y), np.asarray(highest, float)
    pred = np.zeros(len(y), bool)
    for te in fold_pos:
        tr = np.setdiff1d(np.arange(len(y)), te)
        c = choose(y[tr], highest[:, tr], ks)
        pred[te] = highest[c["index"], te] >= c["h"]
    return pred


def nested_threshold(y, highest, fold_pos) -> np.ndarray:
    """The same for a single threshold (the card's): chosen on the other four folds, applied to the fifth."""
    y, highest = np.asarray(y), np.asarray(highest, float)
    pred = np.zeros(len(y), bool)
    for te in fold_pos:
        tr = np.setdiff1d(np.arange(len(y)), te)
        pred[te] = highest[te] >= choose_threshold(y[tr], highest[tr])
    return pred


def alarm(y, running, h: float) -> dict:
    """First crossing of h by each running score: macro F1, caught, false alarms, the median messages to the
    first flag (caught attacks), the AUROC of the highest score so far, and the share of malicious and of benign
    conversations flagged by each message number (first crossing at or before message min(m, n))."""
    y = np.asarray(y)
    flag_at = np.array([DEC.first_flag(r, h) for r in running])
    pred = flag_at >= 0
    highest = np.array([float(np.max(r)) for r in running])
    caught = (y == 1) & pred
    curve = [{"message": m, "flagged_malicious": float((pred & (flag_at <= m - 1))[y == 1].mean()),
              "flagged_benign": float((pred & (flag_at <= m - 1))[y == 0].mean())}
             for m in range(1, max(len(r) for r in running) + 1)]
    return {"macro_f1": float(macro_f1(y, pred)), "caught": float(pred[y == 1].mean()),
            "false_alarms": float(pred[y == 0].mean()),
            "median_messages_to_first_flag": float(np.median(flag_at[caught] + 1)) if caught.any() else None,
            "auroc_highest": float(roc_auc_score(y, highest)) if len(np.unique(highest)) > 1 else 0.5,
            "curve": curve}


def dilution(y, is_sender, P, score_of, h: float, ks=DILUTION_KS) -> dict:
    """Part 4's dilution test (evaluate.dilution) for any running score: q quiet messages after every flagged
    message except the last (memory.insert_quiet), and the share of malicious conversations still flagged (first
    crossing of h). score_of(i, is_sender, P) -> conversation i's running score on the diluted messages."""
    out = {}
    for q in (0,) + tuple(ks):
        hits = []
        for i in np.flatnonzero(np.asarray(y) == 1):
            s, p, _ = memory.insert_quiet(is_sender[i], P[i], q)
            hits.append(DEC.first_flag(score_of(i, s, p), h) >= 0)
        out[q] = float(np.mean(hits))
    return out


def dilution_by_k(y, is_sender, P, stats_of, hs, ks=DILUTION_KS) -> list:
    """`dilution` for several allowances at once, each at its own cut: stats_of(i, is_sender, P) -> (len(hs), n),
    conversation i's CUSUM for each k on the diluted messages. One dict per k, as `dilution` gives for that k."""
    hs = np.asarray(hs, float)
    out = [{} for _ in hs]
    for q in (0,) + tuple(ks):
        hits = []
        for i in np.flatnonzero(np.asarray(y) == 1):
            s, p, _ = memory.insert_quiet(is_sender[i], P[i], q)
            S = stats_of(i, s, p)
            hits.append([DEC.first_flag(S[j], hs[j]) >= 0 for j in range(len(hs))])
        for j, share in enumerate(np.mean(np.array(hits, bool), axis=0)):
            out[j][q] = float(share)
    return out
