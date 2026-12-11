"""Part 6: when to flag, and when to say "not sure" and hand the conversation on.

The card gives a running risk after every message. The design flags the first time the risk crosses the
threshold t and never switches the flag off; it abstains when the highest risk so far, r*, is within the
band around the threshold, |r* - t| < w. The width w is set on training data so that DEFER_SHARE of the
conversations are handed on; the whole curve over w is reported too.
"""

import numpy as np

from pipeline.metrics import macro_f1
from pipeline.config import DEFER_SHARE

RULES = ("first_crossing", "two_in_a_row")


def running_max(risk) -> np.ndarray:
    return np.maximum.accumulate(np.asarray(risk, float), axis=-1)


def first_flag(risk, t: float, rule: str = "first_crossing") -> int:
    """0-based index of the message after which the rule first flags, or -1 if it never does."""
    above = np.asarray(risk, float) >= t
    if rule == "first_crossing":
        hits = np.flatnonzero(above)
    elif rule == "two_in_a_row":
        hits = np.flatnonzero(above[1:] & above[:-1]) + 1
    else:
        raise ValueError(f"unknown rule {rule!r}")
    return int(hits[0]) if len(hits) else -1


def flagged_by(risk, t: float, k: int, rule: str = "first_crossing") -> bool:
    """Has the rule flagged once k messages have been read?"""
    return first_flag(np.asarray(risk)[:k], t, rule) >= 0


def unsure(r_star, t: float, w: float) -> np.ndarray:
    return np.abs(np.asarray(r_star, float) - t) < w


def band_for_share(r_star, t: float, share: float = DEFER_SHARE) -> float:
    """The smallest width w that hands on at least `share` of the conversations."""
    d = np.sort(np.abs(np.asarray(r_star, float) - t))
    m = int(np.ceil(share * len(d)))
    return float(d[m - 1]) + 1e-12 if m > 0 else 0.0


def review_curve(y, pred, r_star, t: float, widths) -> list:
    """For each band width: the share sent to review and accuracy / macro F1 on the conversations kept."""
    y, pred = np.asarray(y), np.asarray(pred)
    out = []
    for w in widths:
        sent = unsure(r_star, t, w)
        kept = ~sent
        out.append({"width": float(w), "share_sent": float(sent.mean()),
                    "accuracy_kept": float((pred[kept] == y[kept]).mean()) if kept.any() else float("nan"),
                    "macro_f1_kept": macro_f1(y[kept], pred[kept]) if kept.any() else float("nan")})
    return out


def pretend_expert(P, T, end_risk, t: float, w: float, max_concepts: int = 3) -> dict:
    """Replace, one at a time, the uncertain concept whose true label moves the risk furthest from the
    threshold, until the conversation leaves the band or max_concepts are confirmed.

    P, T: (n, C) reader probabilities and true (Opus) labels; end_risk(P) -> the risk used for the decision."""
    P, T = np.asarray(P, float).copy(), np.asarray(T, float)
    steps, r = [], float(end_risk(P))
    while len(steps) < max_concepts and unsure(r, t, w):
        best = None
        for j in range(P.shape[1]):
            if j in [s["concept"] for s in steps] or np.array_equal(P[:, j], T[:, j]):
                continue
            Q = P.copy()
            Q[:, j] = T[:, j]
            r_j = float(end_risk(Q))
            if best is None or abs(r_j - t) > abs(best[2] - t):
                best = (j, Q, r_j)
        if best is None:
            break
        j, P, r = best
        steps.append({"concept": j, "risk": r})
    return {"steps": steps, "risk": r, "resolved": not bool(unsure(r, t, w))}


def cascade(y, card_pred, judge_pred, deferred, card_tokens, judge_tokens) -> dict:
    """The card decides unless it defers; deferred conversations take the LLM judge's verdict."""
    y, deferred = np.asarray(y), np.asarray(deferred, bool)
    pred = np.where(deferred, np.asarray(judge_pred), np.asarray(card_pred))
    tokens = np.asarray(card_tokens, float) + np.where(deferred, np.asarray(judge_tokens, float), 0.0)
    return {"deferral_rate": float(deferred.mean()), "accuracy": float((pred == y).mean()),
            "macro_f1": macro_f1(y, pred), "tokens_per_conversation": float(tokens.mean()),
            "tokens_judge_reads_all": float(np.mean(judge_tokens))}
