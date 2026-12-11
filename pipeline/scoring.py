"""Part 7's scoring: every number of the final report and the five pass bars (docs/preregistration.md), from the
labels, the predictions and the settings frozen on training (results/pipeline-final/frozen.json).

Nothing here loads data. The same functions score the out-of-fold training predictions (`python -m pipeline.freeze
check`, which must give part 6's numbers back) and the test predictions (`python -m pipeline.final_test score`), so
only the data changes.

Conventions (the bars' wording, fixed on Dec 2): the card flags at the first crossing of its end threshold, with no
abstention; macro F1 is at the end of the conversation unless noted; each of our references counts only at a cut
chosen on training (a raw verdict is reported, not counted); paired intervals come from pipeline.metrics'
bootstrap (1,000 resamples shared by every model, seed 0).
"""

import numpy as np

from pipeline.metrics import macro_f1, malicious_f1
from pipeline import decision as DEC
from pipeline.config import N_BOOT, PREFIX
from pipeline.evaluate import metrics, paired_bootstrap
from pipeline.parts import early_catch, rule_metrics
from pipeline.runs import EPS

HISTORY_MARGIN = 0.03         # bar 1: card minus the latest-message card, with the paired interval above 0
CLOSE_MARGIN = 0.05           # bar 2: card at least R - 0.05
READABILITY_MARGIN = 0.02     # bar 4: logistic regression minus card at most 0.02
REVIEW_GAIN = 0.01            # bar 5: the band sent to a person raises macro F1 on the kept conversations by 0.01
EARLY_READING = 0.69          # bar 3 (reported): ConvoSentinel's 0.74 after 5 messages (§5.1) minus 0.05
PAPER = {"paper_gpt4_turbo_two_shot": 0.78, "paper_convosentinel": 0.80}    # arXiv:2406.12263v2, Tables 4 and 7


def alarm_arrays(running, threshold: float, rule: str = "first_crossing") -> dict:
    """A running model's per-conversation scores and alarm: the first message whose risk reaches the threshold
    (flag_at, -1 if never), the highest risk so far at the end (r_star), the end risk and the risk after 5 messages."""
    return {"flag_at": np.array([DEC.first_flag(r, threshold, rule) for r in running]),
            "r_star": np.array([float(np.max(r)) for r in running]),
            "end": np.array([float(r[-1]) for r in running]),
            "after_5": np.array([float(r[min(len(r), PREFIX) - 1]) for r in running]),
            "n_messages": np.array([len(r) for r in running])}


def card_section(y, a: dict, frozen: dict) -> dict:
    """The card's numbers at the frozen settings: the main number (first crossing, no abstention), the person review
    of the band and its curve, and bar 3's two labelled numbers."""
    y = np.asarray(y)
    t, t5 = frozen["threshold_end"], frozen["threshold_5"]
    pred = a["flag_at"] >= 0
    main = {**rule_metrics(y, a["flag_at"]), "malicious_f1": float(malicious_f1(y, pred)),
            "auroc_highest_risk": metrics(y, a["r_star"], t)["auroc"],
            "brier_end": metrics(y, a["end"], t)["brier"], "ece_end": metrics(y, a["end"], t)["ece"]}
    band = DEC.review_curve(y, pred, a["r_star"], t, [frozen["band_width"]])[0]
    shares = list(frozen["widths"])
    curve = DEC.review_curve(y, pred, a["r_star"], t, [frozen["widths"][s] for s in shares])
    return {"main": main,
            "person_review": {"band_width": frozen["band_width"], "share_sent": band["share_sent"],
                              "macro_f1_kept": band["macro_f1_kept"],
                              "gain": band["macro_f1_kept"] - main["macro_f1"]},
            "review_curve": [{"share_on_training": float(s), **r} for s, r in zip(shares, curve)],
            "first_5_messages": {"label": "what the first 5 messages can tell", "threshold": t5,
                                 **metrics(y, a["after_5"], t5), "reading": EARLY_READING},
            "running_alarm": {"label": "what the running alarm does", "threshold": t,
                              "median_messages_to_first_flag": main["median_messages_to_first_flag"],
                              "early_catch": early_catch(y, a["flag_at"], range(1, int(a["n_messages"].max()) + 1))}}


def reference(y, score, cut: float, raw=None) -> dict:
    """A full-transcript reference at its training cut (flag when score >= cut); a raw verdict, if given, is reported
    next to it and does not count."""
    y, s = np.asarray(y), np.asarray(score, float)
    pred = s >= cut
    out = {"cut": cut, "macro_f1": float(macro_f1(y, pred)), "malicious_f1": float(malicious_f1(y, pred)),
           "auroc": metrics(y, s, cut)["auroc"], "flagged_malicious": float(pred[y == 1].mean()),
           "flagged_benign": float(pred[y == 0].mean())}
    if raw is not None:
        raw = np.asarray(raw, bool)
        out["raw_verdict"] = {"macro_f1": float(macro_f1(y, raw)), "accuracy": float((raw == y).mean())}
    return out


def judge_early(y, first5, full, frozen: dict) -> dict:
    """The judge's two reads next to the card's early-catch curve, at their training cuts and at the cuts that
    matched the card's false-alarm rates on training (both fixed on training)."""
    y = np.asarray(y)
    out = {}
    for read, score in (("first5", first5), ("full", full)):
        s = np.asarray(score, float)
        out[read] = {}
        for which, cut in (("training_cut", frozen["judge"][read]), ("matched_cut", frozen["judge"]["matched"][read])):
            p = s >= cut
            out[read][which] = {"cut": cut, "caught": float(p[y == 1].mean()), "false_alarms": float(p[y == 0].mean())}
    return out


def by_message(curve: list, k: int) -> float:
    """The share of malicious conversations flagged by message k; past the longest conversation, its last value."""
    return next((r for r in curve if r["message"] == k), curve[-1])["flagged_malicious"]


def bars(y, card: dict, latest: dict | None, lr: dict | None, refs: dict, card_report: dict, n_boot: int = N_BOOT) -> dict:
    """The five pass bars fixed on Dec 2. card, latest, lr: alarm_arrays at each model's own frozen threshold (the
    latest-message card and logistic regression flag the same way as the card); refs: {name: macro F1 at its
    training cut} for our own references (the paper's two numbers are added here)."""
    y = np.asarray(y)
    f1 = card_report["main"]["macro_f1"]
    out = {}
    models = {"card": card} | ({"latest": latest} if latest is not None else {}) | ({"lr": lr} if lr is not None else {})
    pairs = [(a, b) for a, b in (("card", "latest"), ("lr", "card")) if a in models and b in models]
    diffs = {}
    if pairs:
        arrays = {m: (v["r_star"], v["flag_at"] >= 0) * 2 for m, v in models.items()}     # the bars use the end only
        _, diffs = paired_bootstrap(y, arrays, pairs, n_boot=n_boot)
    if latest is not None:
        d = diffs["card - latest"]["macro_f1_end"]
        out["1_history"] = {"diff": d["diff"], "ci": d["ci"], "share_above_0": d["share_above_0"],
                            "margin": HISTORY_MARGIN, "pass": d["diff"] >= HISTORY_MARGIN - EPS and d["ci"][0] > 0}
    if refs:
        every = {**refs, **PAPER}
        name = max(every, key=lambda k: (every[k], k))
        out["2_close_to_a_full_read"] = {"card": f1, "R": every[name], "R_from": name, "references": every,
                                         "margin": CLOSE_MARGIN, "pass": f1 >= every[name] - CLOSE_MARGIN - EPS}
    out["3_how_early"] = {"reported_only": True,
                          "what_the_first_5_messages_can_tell": card_report["first_5_messages"]["macro_f1"],
                          "reading": EARLY_READING,
                          "what_the_running_alarm_does": {
                              "median_messages_to_first_flag": card_report["running_alarm"]["median_messages_to_first_flag"],
                              "caught_by_message_5": by_message(card_report["running_alarm"]["early_catch"], PREFIX)}}
    if lr is not None:
        d = diffs["lr - card"]["macro_f1_end"]
        out["4_price_of_readability"] = {"diff": d["diff"], "ci": d["ci"], "margin": READABILITY_MARGIN,
                                         "pass": d["diff"] <= READABILITY_MARGIN + EPS}
    g = card_report["person_review"]["gain"]
    out["5_person_review"] = {"gain": g, "share_sent": card_report["person_review"]["share_sent"],
                              "margin": REVIEW_GAIN, "pass": g >= REVIEW_GAIN - EPS}
    return out


def report(y, card_running, frozen: dict, judge: dict | None = None, refs: dict | None = None,
           latest_running=None, lr_running=None, n_boot: int = N_BOOT) -> dict:
    """The final report from the predictions: the card, the judge next to the early-catch curve, the references at
    their training cuts, and the bars (those whose inputs are given). judge: {"first5": risks, "full": risks};
    refs: {name: {"score", "cut", "raw"}} for our own full-transcript references."""
    y = np.asarray(y)
    rule = frozen["design"]["alarm"]
    card = alarm_arrays(card_running, frozen["threshold_end"], rule)
    out = {"card": card_section(y, card, frozen)}
    if judge is not None:
        out["judge_early"] = judge_early(y, judge["first5"], judge["full"], frozen)
    out["references"] = {k: reference(y, v["score"], v["cut"], v.get("raw")) for k, v in (refs or {}).items()}
    models = frozen.get("models", {})
    latest = (None if latest_running is None       # bar 1, clarified on Dec 2: a threshold picked for first crossing
              else alarm_arrays(latest_running, models["latest"]["threshold_alarm"], rule))
    lr = None if lr_running is None else alarm_arrays(lr_running, models["lr"]["threshold_end"], rule)
    out["bars"] = bars(y, card, latest, lr, {k: v["macro_f1"] for k, v in out["references"].items()}, out["card"],
                       n_boot)
    return out


def running_metrics(y, running, threshold: float, rule: str = "first_crossing", threshold_5=None) -> tuple:
    """A running model (a card-type baseline or ablation run) at its own frozen threshold, flagging the way the card
    does; also its end macro F1 (and, given its after-5 threshold, its after-5 macro F1), the numbers its
    cross-validation reported. Returns (metrics, (score, pred))."""
    y = np.asarray(y)
    a = alarm_arrays(running, threshold, rule)
    pred = a["flag_at"] >= 0
    out = {"threshold": threshold, **rule_metrics(y, a["flag_at"]), "malicious_f1": float(malicious_f1(y, pred)),
           "auroc_highest_risk": metrics(y, a["r_star"], threshold)["auroc"],
           "end_macro_f1": metrics(y, a["end"], threshold)["macro_f1"]}
    if threshold_5 is not None:
        out["after_5_macro_f1"] = metrics(y, a["after_5"], threshold_5)["macro_f1"]
    return out, (a["r_star"], pred)


def flag_metrics(y, flags) -> dict:
    y, f = np.asarray(y), np.asarray(flags, bool)
    return {"macro_f1": float(macro_f1(y, f)), "malicious_f1": float(malicious_f1(y, f)),
            "flagged_malicious": float(f[y == 1].mean()), "flagged_benign": float(f[y == 0].mean())}


def full_report(y, preds: dict, frozen: dict, n_boot: int = N_BOOT) -> dict:
    """The whole final report: `report` (the card, the judge's points, the references, the bars), the baselines, the
    ablation table (report-only, plus part 6's two-in-a-row rule on the card), and the card's paired comparisons with
    every baseline and reference. preds: "card", "latest", "keyword_card", "lr", "rounded_lr" (running risks),
    "text" ({name: score}, and "short_keyword_rule": flags), "references", "judge", "ablation" ({name: running})."""
    y = np.asarray(y)
    models = frozen["models"]
    out = report(y, preds["card"], frozen, judge=preds.get("judge"), refs=preds.get("references"),
                 latest_running=preds.get("latest"), lr_running=preds.get("lr"), n_boot=n_boot)
    rule = frozen["design"]["alarm"]
    card = alarm_arrays(preds["card"], frozen["threshold_end"], rule)
    pairs, base = {}, {}
    if "latest" in preds:           # bar 1's baseline (clarified on Dec 2), with its end threshold's two numbers next to it
        m = models["latest"]
        base["latest"], pairs["latest"] = running_metrics(y, preds["latest"], m["threshold_alarm"], rule, m["threshold_5"])
        at_end = running_metrics(y, preds["latest"], m["threshold_end"], rule)[0]
        base["latest"]["at_its_end_threshold"] = {"threshold": m["threshold_end"],
                                                  "first_crossing_macro_f1": at_end["macro_f1"],
                                                  "first_crossing_false_alarms": at_end["false_alarms_benign"],
                                                  "end_macro_f1": at_end["end_macro_f1"]}
    for name in ("keyword_card", "lr", "rounded_lr"):
        if name in preds:
            base[name], pairs[name] = running_metrics(y, preds[name], models[name]["threshold_end"], rule,
                                                      models[name]["threshold_5"])
    for name, score in preds.get("text", {}).items():
        if name == "short_keyword_rule":
            base[name], pairs[name] = flag_metrics(y, score), (np.asarray(score, float), np.asarray(score, bool))
        else:
            cut = frozen["text"][name]["threshold"]
            base[name], pairs[name] = reference(y, score, cut), (np.asarray(score, float), np.asarray(score) >= cut)
    for name, r in (preds.get("references") or {}).items():
        pairs[name] = (np.asarray(r["score"], float), np.asarray(r["score"], float) >= r["cut"])
    ablation = {name: running_metrics(y, run, models[name]["threshold_end"], rule, models[name]["threshold_5"])[0]
                for name, run in preds.get("ablation", {}).items()}
    ablation["part6_two_in_a_row"] = running_metrics(y, preds["card"], frozen["threshold_end"], "two_in_a_row")[0]
    arrays = {"card": (card["r_star"], card["flag_at"] >= 0) * 2,
              **{n: (s, p) * 2 for n, (s, p) in pairs.items()}}
    _, diffs = paired_bootstrap(y, arrays, [("card", n) for n in pairs], n_boot=n_boot) if pairs else (None, {})
    out.update(baselines=base, ablation=ablation,
               comparisons={k: {m: d[m] for m in ("macro_f1_end", "auroc_end")} for k, d in diffs.items()})
    return out
