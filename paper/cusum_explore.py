"""Added on Dec 6, after the final test: exploratory, training folds only. It is never scored on test: the test set was used once.

A CUSUM-style version of the card (pipeline/cusum.py). After each sender message, S = max(0, S + points - k), where
the points are those of the card on the latest message only (bar 1's baseline); the alarm fires when S reaches h.

- **Inputs:** every training conversation is scored by its fold's latest-message card, from the fit cache (nothing
  is solved), on the cached reader labels (no reader call).
- **Choice:** k and h are chosen by the card's threshold rule on the out-of-fold statistics (macro F1 maximum, first
  crossing).
- **Dilution:** part 4's test, for the CUSUM and, in the same way, for the card and the latest-message card; also
  for every k in the grid at its own h, to show what an allowance does (only the chosen k is the CUSUM).
- **Checks:** before anything new is reported, the card's and the latest-message card's out-of-fold numbers are
  recomputed the same way and must give their committed numbers back, as must the card's dilution.

    PYTHONWARNINGS=ignore .venv/bin/python paper/cusum_explore.py    # writes paper/data/exploratory_cusum.json
"""

import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import cusum as C  # noqa: E402
from pipeline import evaluate as E  # noqa: E402
from pipeline import final_inputs as FI  # noqa: E402
from pipeline import freeze as FZ  # noqa: E402
from pipeline import uncertainty as U  # noqa: E402
from pipeline.config import PREFIX, RunConfig  # noqa: E402
from pipeline.data import fingerprint, fold_positions  # noqa: E402
from pipeline.parts import dilution_ok  # noqa: E402
from pipeline.run_cv import bundle_for  # noqa: E402

OUT = ROOT / "paper" / "data" / "exploratory_cusum.json"
FROZEN = ROOT / "results" / "pipeline-final" / "frozen.json"


def committed(path: str, *keys):
    v = json.loads((ROOT / path).read_text())
    for k in keys:
        v = v[k]
    return v


def git_state() -> dict:
    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    changed = [ln[3:] for ln in git("status", "--porcelain", "--untracked-files=no").splitlines()]
    untracked = [ln[3:] for ln in git("status", "--porcelain").splitlines()   # untracked code; paper/data/ is output
                 if ln.startswith("?? ") and ln[3:].startswith(("pipeline/", "paper/"))
                 and not ln[3:].startswith("paper/data/")]
    return {"commit": git("rev-parse", "HEAD").strip(), "uncommitted": sorted(changed + untracked)}


def same(a: float, b: float) -> bool:
    return round(float(a), 5) == float(b)


FULL_PRECISION = ("h", "threshold")      # cuts keep every digit, so the flags can be reproduced exactly


def rounded(o, key=None):
    """Numbers to 5 decimals, as in the other results files (pipeline.metrics.to_jsonable), except the cuts."""
    if isinstance(o, dict):
        return {str(k): rounded(v, str(k)) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [rounded(v, key) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if key in FULL_PRECISION else round(float(o), 5)
    if isinstance(o, np.integer):
        return int(o)
    return o


def main():
    frozen = json.loads(FROZEN.read_text())
    conv, msgs, fold_of = FZ.train_data()
    ids, y = conv.conv_id.to_numpy(), conv.label.to_numpy()
    fold_pos = [te for _, te in fold_positions(ids, fold_of)]     # each fold's conversations (positions)
    cards = FI.card_models(RunConfig(**frozen["design"]))
    cfg_c, cfg_l = cards["card"][3], cards["latest"][3]
    b_c = bundle_for(cfg_c, conv, msgs, FI.concepts_of(cfg_c))
    b_l = bundle_for(cfg_l, conv, msgs, FI.concepts_of(cfg_l))
    if not all(np.array_equal(p, q) for p, q in zip(b_c.P, b_l.P)):
        raise SystemExit("the card and the latest-message card should read the same labels")
    m_c = FI.fold_cards(cfg_c, b_c, fold_of, frozen["models"]["card"]["size"])
    m_l = FI.fold_cards(cfg_l, b_l, fold_of, frozen["models"]["latest"]["size"])
    concepts, n_draws, seed = b_l.concepts, cfg_l.n_draws, cfg_l.seed

    # every conversation once: the features on the card's draws, the latest-message card's running risk on them,
    # and the CUSUM for every k (averaged over the draws, and once on the yes/no labels)
    run_l, stat_p, stat_h = [], [], []
    for i in range(len(y)):
        X, info = C.features(b_l.P[i], b_l.is_sender[i], concepts, n_draws, U.rng_for(ids[i], seed))
        run_l.append(E.risk_function(m_l[i])(X, info).mean(axis=0))
        stat_p.append(C.statistic(X, info, b_l.is_sender[i], m_l[i], C.K_GRID))
        Xh, info_h = C.features(b_l.P[i], b_l.is_sender[i], concepts, 1, hard=True)
        stat_h.append(C.statistic(Xh, info_h, b_l.is_sender[i], m_l[i], C.K_GRID))
    run_c = FI.running(b_c, cfg_c, m_c)
    y_cached, cached = FZ.training_predictions(frozen)
    t_c, t_l = frozen["threshold_end"], frozen["models"]["latest"]["threshold_alarm"]
    card, latest = C.alarm(y, run_c, t_c), C.alarm(y, run_l, t_l)
    com_c = committed("results/pipeline-decision/metrics.json", "runs", "run1_no_abstention")
    com_l = committed("results/pipeline-final/training_check_inputs.json", "new_training_numbers", "latest")
    checks = {
        "labels_order": bool(np.array_equal(np.asarray(y_cached), y)),
        "card_running_equals_the_cached_training_predictions": all(
            np.allclose(a, b, rtol=0, atol=1e-12) for a, b in zip(run_c, cached["card"])),
        "latest_running_equals_the_cached_training_predictions": all(
            np.allclose(a, b, rtol=0, atol=1e-12) for a, b in zip(run_l, cached["latest"])),
        "card_out_of_fold_numbers_given_back": (
            same(card["macro_f1"], com_c["macro_f1"]) and same(card["caught"], com_c["flagged_malicious"])
            and same(card["false_alarms"], com_c["false_alarms_benign"])
            and card["median_messages_to_first_flag"] == com_c["median_messages_to_first_flag"]),
        "latest_out_of_fold_numbers_given_back": (
            same(latest["macro_f1"], com_l["macro_f1"]) and same(latest["caught"], com_l["flagged_malicious"])
            and same(latest["false_alarms"], com_l["false_alarms_benign"])
            and latest["median_messages_to_first_flag"] == com_l["median_messages_to_first_flag"]
            and same(latest["auroc_highest"], com_l["auroc_highest_risk"]))}
    if not all(checks.values()):
        raise SystemExit(f"the recomputed out-of-fold numbers differ from the committed ones: {checks}")

    def choice_and_alarm(stats):
        highest = np.array([[s[j].max() for s in stats] for j in range(len(C.K_GRID))])
        ch = C.choose(y, highest, C.K_GRID)
        running = [s[ch["index"]] for s in stats]
        nested = C.nested(y, highest, C.K_GRID, fold_pos)
        return ch, running, C.alarm(y, running, ch["h"]), nested

    ch_p, run_p, cus_p, nest_p = choice_and_alarm(stat_p)
    ch_h, run_h, cus_h, nest_h = choice_and_alarm(stat_h)

    def cusum_stats(hard):
        def stats_of(i, s, P):          # every k at once, on the same draws as the main loop
            X, info = C.features(P, s, concepts, n_draws, U.rng_for(ids[i], seed), hard=hard)
            return C.statistic(X, info, s, m_l[i], C.K_GRID)
        return stats_of

    # the dilution test for every k at its own h (the chosen k's is the CUSUM's); the cards' as part 4 runs it
    dil_k = {name: C.dilution_by_k(y, b_l.is_sender, b_l.P, cusum_stats(hard), [r["h"] for r in ch["by_k"]])
             for name, hard, ch in (("cusum", False, ch_p), ("cusum_yes_no", True, ch_h))}
    dil = {"card": C.dilution(y, b_c.is_sender, b_c.P, lambda i, s, P: E.running_risk(
               P, s, b_c.concepts, m_c[i], cfg_c, ids[i]), t_c),
           "latest_message_card": C.dilution(y, b_l.is_sender, b_l.P, lambda i, s, P: E.running_risk(
               P, s, concepts, m_l[i], cfg_l, ids[i]), t_l),
           "cusum": dil_k["cusum"][ch_p["index"]], "cusum_yes_no": dil_k["cusum_yes_no"][ch_h["index"]]}
    com_dil = committed("results/pipeline-memory/metrics.json", "runs", "run1", "dilution")
    checks["card_dilution_given_back"] = all(same(dil["card"][q], com_dil[str(q)]) for q in dil["card"])
    if not checks["card_dilution_given_back"]:
        raise SystemExit(f"the card's recomputed dilution differs from part 4's: {dil['card']} vs {com_dil}")
    # with nothing inserted, the CUSUM is the main loop's, so each k's share still flagged is its catch rate
    checks["dilution_without_insertion_equals_the_catch_rate_for_every_k"] = all(
        d[0] == r["caught"] for name, ch in (("cusum", ch_p), ("cusum_yes_no", ch_h))
        for d, r in zip(dil_k[name], ch["by_k"]))
    if not checks["dilution_without_insertion_equals_the_catch_rate_for_every_k"]:
        raise SystemExit("the dilution test without insertion differs from the catch rate")
    for name, ch in (("cusum", ch_p), ("cusum_yes_no", ch_h)):
        for d, r in zip(dil_k[name], ch["by_k"]):
            r["dilution"] = {str(q): v for q, v in d.items()}
            r["dilution_mean_1_5"] = float(np.mean([d[q] for q in C.DILUTION_KS]))

    def flags_metrics(pred) -> dict:
        from pipeline.metrics import macro_f1
        return {"macro_f1": float(macro_f1(y, pred)), "caught": float(pred[y == 1].mean()),
                "false_alarms": float(pred[y == 0].mean())}

    def summary(a: dict, d: dict, nested_pred, extra: dict) -> dict:
        return {**extra, **{k: v for k, v in a.items() if k != "curve"},
                "flagged_by_message_5": a["curve"][PREFIX - 1], "curve": a["curve"],
                "dilution": {str(q): v for q, v in d.items()},
                "dilution_mean_1_5": float(np.mean([d[q] for q in C.DILUTION_KS])),
                "dilution_passes_against_the_card": dilution_ok({str(q): v for q, v in d.items()},
                                                                {str(q): v for q, v in dil["card"].items()}),
                "nested": flags_metrics(nested_pred)}

    highest_c = np.array([r.max() for r in run_c])
    highest_l = np.array([r.max() for r in run_l])
    out = {"date": date.today().isoformat(),
           "label": ("exploratory, training folds only (out of fold), for the paper; never scored on test, since the "
                     "test set was used once"),
           **git_state(),
           "definition": ("after each sender message S = max(0, S + points - k), where the points are the latest-"
                          "message card's (each conversation's fold card, without the intercept); recipient messages "
                          "leave S as it is; the alarm is the first message with S >= h. The main version averages S "
                          "over the card's Monte Carlo draws of the reader's answers; the yes/no version runs once "
                          "on the yes/no labels (p > 0.5)."),
           "settings": {"k_grid": list(C.K_GRID), "n_draws": n_draws, "seed": seed, "folds": len(fold_pos),
                        "folds_fingerprint": fingerprint(fold_of), "latest_card_size": frozen["models"]["latest"]["size"],
                        "rule": ("for each k, h = the macro F1 maximum for first crossing on the out-of-fold highest S "
                                 "(pipeline.metrics.choose_threshold, ties: the lowest cut); then the k with the "
                                 "highest macro F1 (ties: the smaller k)"),
                        "nested": ("k and h (or a threshold) chosen on the other four folds' out-of-fold statistics "
                                   "and applied to the fifth"),
                        "dilution": ("part 4's: q = 1-5 quiet messages after every flagged message except the last, "
                                     "the share of malicious conversations still flagged; it passes if its mean over "
                                     "q = 1-5 is at least the card's (pipeline.parts.dilution_ok)"),
                        "dilution_by_k": ("the same test for every k in the grid, each at its own h (choice/<version>/"
                                          "by_k), to show what an allowance does; only the chosen k is the CUSUM")},
           "checks": checks,
           "choice": {"cusum": {k: v for k, v in ch_p.items() if k != "index"},
                      "cusum_yes_no": {k: v for k, v in ch_h.items() if k != "index"}},
           "models": {
               "card": summary(card, dil["card"], C.nested_threshold(y, highest_c, fold_pos),
                               {"threshold": t_c}),
               "latest_message_card": summary(latest, dil["latest_message_card"],
                                              C.nested_threshold(y, highest_l, fold_pos), {"threshold": t_l}),
               "cusum": summary(cus_p, dil["cusum"], nest_p, {"k": ch_p["k"], "h": ch_p["h"]}),
               "cusum_yes_no": summary(cus_h, dil["cusum_yes_no"], nest_h, {"k": ch_h["k"], "h": ch_h["h"]})}}
    out = rounded(out)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    show = ("k", "h", "threshold", "macro_f1", "caught", "false_alarms", "median_messages_to_first_flag",
            "auroc_highest", "dilution_mean_1_5", "dilution_passes_against_the_card")
    print(json.dumps({"checks": checks, **{n: {k: m[k] for k in show if k in m} | {"nested_macro_f1": m["nested"]
                                                                                   ["macro_f1"]}
                                           for n, m in out["models"].items()}}, indent=1))


if __name__ == "__main__":
    main()
