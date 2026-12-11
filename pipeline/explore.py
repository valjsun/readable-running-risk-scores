"""Exploratory, post hoc (Dec 2, after the final test; not part of the pass bars): how much of the card's drop from
training (macro F1 0.873, out of fold) to test (0.786) comes with the change from the generator's intended labels,
which most training conversations carry, to the human labels of the test set, rather than from the card.

The test file holds only the human labels, so two indirect looks (chosen on Dec 2):
1. the main one, on test: the card and the Opus judge within each level of the annotators' ambiguity rating
   (1 = clear ... 3 = very ambiguous, the maximum over the three annotators), with their paired gap. If the card's
   extra errors sit in the ambiguous conversations, where human and intended labels are more likely to differ, the
   drop looks more like "different labels" than "harder conversations" for the card alone;
2. a sanity check on training, not to be leaned on: the card's out-of-fold macro F1 on the 40 human-labelled
   training conversations against the 1,000 with intended labels (40 conversations are very noisy).
Everything uses the frozen settings; nothing here changes the pipeline or its results.
"""

import numpy as np

from pipeline.metrics import macro_f1
from pipeline.config import N_BOOT, SEED
from pipeline.evaluate import paired_bootstrap


def rates(y, pred) -> dict:
    y, pred = np.asarray(y), np.asarray(pred, bool)
    return {"macro_f1": float(macro_f1(y, pred)), "caught": float(pred[y == 1].mean()),
            "false_alarms": float(pred[y == 0].mean())}


def by_level(y, levels, card_score, card_pred, judge_score, judge_cut: float, n_boot: int = N_BOOT) -> dict:
    """The card and the judge within each ambiguity level (and over all conversations), with the paired bootstrap of
    card minus judge in macro F1 (pipeline.metrics.table_and_diffs, seed 0; the same resamples for both within a
    level)."""
    y, levels = np.asarray(y), np.asarray(levels)
    card_score, card_pred = np.asarray(card_score, float), np.asarray(card_pred, bool)
    judge_score = np.asarray(judge_score, float)
    out = {}
    for lv in [*sorted(set(levels.tolist())), "all"]:
        m = np.ones(len(y), bool) if lv == "all" else levels == lv
        yy, jp = y[m], judge_score[m] >= judge_cut
        _, d = paired_bootstrap(yy, {"card": (card_score[m], card_pred[m]) * 2, "judge": (judge_score[m], jp) * 2},
                                [("card", "judge")], n_boot=n_boot)
        gap = d["card - judge"]["macro_f1_end"]
        out[str(lv)] = {"conversations": int(m.sum()), "malicious": int(yy.sum()), "benign": int((1 - yy).sum()),
                        "card": rates(yy, card_pred[m]), "judge": rates(yy, jp),
                        "card_minus_judge": {"diff": gap["diff"], "ci": gap["ci"], "share_above_0": gap["share_above_0"]}}
    return out


def two_groups(y, pred, in_a, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Macro F1 in group a and in group b (independent groups), each with a bootstrap interval, and a minus b with
    the interval of the difference (each group resampled on its own, seed 0)."""
    y, pred, in_a = np.asarray(y), np.asarray(pred, bool), np.asarray(in_a, bool)
    ia, ib = np.flatnonzero(in_a), np.flatnonzero(~in_a)
    rng = np.random.default_rng(seed)
    fa, fb, dd = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        sa, sb = rng.choice(ia, len(ia)), rng.choice(ib, len(ib))
        fa[b], fb[b] = macro_f1(y[sa], pred[sa]), macro_f1(y[sb], pred[sb])
        dd[b] = fa[b] - fb[b]
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]      # noqa: E731
    a, b_ = rates(y[ia], pred[ia]), rates(y[ib], pred[ib])
    return {"a": {"conversations": len(ia), **a, "ci": ci(fa)}, "b": {"conversations": len(ib), **b_, "ci": ci(fb)},
            "a_minus_b": {"diff": a["macro_f1"] - b_["macro_f1"], "ci": ci(dd)}}


def points_needed(intercept: float, multiplier: float, threshold: float) -> int:
    """The fewest whole points at which the card's risk, sigmoid((intercept + points) / multiplier), reaches the
    threshold."""
    return int(np.ceil(multiplier * np.log(threshold / (1 - threshold)) - intercept))


def missed_clear_attacks(y, levels, caught, r_star, end, threshold: float, band_width: float, fired, kinds, points,
                         judge_caught) -> dict:
    """Exploratory, post hoc (Dec 2): the clear attacks (ambiguity 1, malicious) the card missed, against
    those it caught. fired: (conversations, card features) 0/1, the card's features on the reader's yes/no labels at
    the end of the conversation; kinds: each feature's kind ("ge2" = a concept seen at least twice, "breadth" = two
    request types, "sofar" = seen once). Counts and averages only."""
    y, levels, caught = np.asarray(y), np.asarray(levels), np.asarray(caught, bool)
    fired, points = np.asarray(fired, bool), np.asarray(points, float)
    r_star, end, judge_caught = np.asarray(r_star, float), np.asarray(end, float), np.asarray(judge_caught, bool)
    twice = np.array([k == "ge2" for k in kinds])
    breadth = np.array([k == "breadth" for k in kinds])
    pts = fired.astype(float) @ points

    def summary(m) -> dict:
        f = fired[m]
        return {"conversations": int(m.sum()),
                "no_concept_seen_twice": int((~f[:, twice].any(axis=1)).sum()),
                "two_request_types": int(f[:, breadth].any(axis=1).sum()),
                "no_card_feature_at_all": int((~f.any(axis=1)).sum()),
                "mean_card_features_on": float(f.sum(axis=1).mean()),
                "mean_points_on_yes_no_labels": float(pts[m].mean()),
                "mean_highest_risk_so_far": float(r_star[m].mean()), "mean_end_risk": float(end[m].mean()),
                "mean_gap_below_threshold": float((threshold - r_star[m]).mean()),
                "within_the_band": int((np.abs(r_star[m] - threshold) < band_width).sum()),
                "judge_caught": int(judge_caught[m].sum())}

    clear = (levels == 1) & (y == 1)
    return {"missed": summary(clear & ~caught), "caught": summary(clear & caught)}
