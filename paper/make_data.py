"""Paper data: every number the course paper uses, read from committed results files, each with the file and the
commit it came from. Nothing is run again here: no test-set scoring and no reader call. The numbers
computed from saved test scores after the test (item 9) are written by `python -m pipeline.final_test
added-after-test --post-hoc` (the only module that may read the test labels) to paper/data/added_after_test.json,
and only read here. Item 12 (exploratory, training folds only) is computed by paper/cusum_explore.py into
paper/data/exploratory_cusum.json, also only read here.

    .venv/bin/python paper/make_data.py            # writes paper/data/
    .venv/bin/python paper/make_data.py --check    # fails if any file in paper/data/ would change

Provenance: every number in every CSV is listed in paper/data/numbers.csv with its source file, the commit of this
repository it was read at (the last commit that changed the file; "uncommitted" if the working copy differs from it)
and its key in the file (a JSON path with "/" between keys, or a code constant). Derived numbers (counts from shares,
per-conversation dollars, the risk table) say how they were derived. Aggregates only: no conversation text from the
data. Commits of the development repository (where the results were made) are named as such in reproducibility.csv.

Two files in paper/data are records, not built here: environment_pipeline.txt and environment_riskslim.txt list the
packages of the two environments the results were made in.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "paper" / "data"

from pipeline import concepts as K  # noqa: E402
from pipeline import label_runs as LR  # noqa: E402
from pipeline import memory  # noqa: E402
from pipeline import reader as RD  # noqa: E402
from pipeline.config import PREFIX  # noqa: E402

PAPER = "arXiv:2406.12263v2"
PAPER_REF = (f"{PAPER} (SEConvo / ConvoSentinel), Table 7: 'Mal F1' and 'Overall F1' (overall macro F1); "
             "the macro F1 also in Table 8 (and Table 4 for GPT-4-Turbo two-shot); Table 3: 191 malicious and 169 "
             "benign test conversations")
BARS_COMMIT, CLARIFIED_COMMIT = "d362a0a", "b6d971a"          # commits of the development repository
PLAN = "docs/pipeline-plan.md"                                    # the development repository's plan
PLAN_LINES = (203, 224)                                           # the bars' lines in PLAN at BARS_COMMIT
PREREG = "docs/preregistration.md"                                # this repository's frozen copy of the plan's part 7
BLOCK_SHA256 = {"bars": "f4a8f9555965550a2b185668e01e66486a994ec93defa0fee188c838969522ba",       # from git show
                "clarification": "62f7d55d3fb278e629baae8bfedf134601f7584eee51fd01c9024fff46a340c7"}
DEV = "development repository"


def git(*a) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def commit_of(path: str) -> str:
    """The commit a file is read at: the last commit that changed it, or "uncommitted" if the working copy differs
    from it or the file is not tracked."""
    if git("status", "--porcelain", "--", path):
        return "uncommitted"
    return git("log", "-1", "--format=%h", "--", path) or "uncommitted"


@dataclass
class Num:
    """A number with where it came from: [(file, commit, key)], and how it was derived if it was."""
    value: object
    refs: list = field(default_factory=list)
    how: str = ""


def derive(value, *nums, how: str) -> Num:
    refs = []
    for n in nums:
        refs += [r for r in n.refs if r not in refs]
    return Num(value, refs, how)


class Source:
    """A committed JSON results file; calling it with keys returns a Num that records the file, commit and key."""

    def __init__(self, path: str):
        self.path, self.commit = path, commit_of(path)
        self.data = json.loads((ROOT / path).read_text())

    def __call__(self, *keys) -> Num:
        v = self.data
        for k in keys:
            v = v[k]
        if isinstance(v, (dict, list)):
            raise TypeError(f"{self.path}: {'/'.join(map(str, keys))} is not a number")
        return Num(v, [(self.path, self.commit, "/".join(map(str, keys)))])

    def has(self, *keys) -> bool:
        v = self.data
        for k in keys:
            if not isinstance(v, (dict, list)) or (isinstance(v, dict) and k not in v):
                return False
            v = v[k]
        return True


def const(value, path: str, name: str) -> Num:
    """A constant read from code (or a committed text file) at its commit."""
    return Num(value, [(path, commit_of(path), name)])


def published(value, where: str) -> Num:
    return Num(value, [(PAPER, "published", where)])


# ------------------------------------------------------------------ the sources

FINAL = Source("results/pipeline-final/metrics.json")
FROZEN = Source("results/pipeline-final/frozen.json")
EXPL = Source("results/pipeline-final/exploratory.json")
MISSED = Source("results/pipeline-final/exploratory_missed.json")
INPUTS = Source("results/pipeline-final/training_check_inputs.json")
P1 = Source("results/pipeline-concepts/metrics.json")
P3 = Source("results/pipeline-uncertainty/metrics.json")
P4 = Source("results/pipeline-memory/metrics.json")
P5 = Source("results/pipeline-card/metrics.json")
P6 = Source("results/pipeline-decision/metrics.json")
TEST_LABELS = Source("results/pipeline-labels/test_labels.json")
FULL_READ = Source("results/pipeline-labels/full_read_run.json")
JUDGE_RUN = Source("results/pipeline-labels/judge_run.json")
ADDED = Source("paper/data/added_after_test.json")
PAIRED = Source("paper/data/paired_rates.json")
CUSUM = Source("paper/data/exploratory_cusum.json")

N_MAL = EXPL("by_ambiguity", "levels", "all", "malicious")        # 191
N_BEN = EXPL("by_ambiguity", "levels", "all", "benign")           # 169
N_TEST = EXPL("by_ambiguity", "levels", "all", "conversations")   # 360


def count(share: Num, n: Num, what: str) -> Num:
    """A count from a share rounded to 5 decimals: share x n, which must be within 0.01 of a whole number."""
    c = share.value * n.value
    if abs(c - round(c)) > 0.01:
        raise SystemExit(f"{what}: {share.value} x {n.value} = {c} is not a whole count")
    return derive(int(round(c)), share, n, how=f"share x {n.value}, rounded")


# ------------------------------------------------------------------ item 1: Table 1

CARD_TYPE = {"card": "The card (final design)",
             "latest": "Card on the latest message only (bar 1's baseline)",
             "keyword_card": "Keyword card (concept set A, keyword flags)",
             "lr": "Logistic regression on every feature offered to the card",
             "rounded_lr": "Rounded logistic regression on every feature offered to the card"}
FULL_READS = {"opus_judge": "Opus judge, full transcript",
              "decision_full_read": "Decision model (the reader's model), full transcript",
              "qwen_zero_shot": "Qwen3-14B zero-shot, full transcript",
              "qwen_two_shot": "Qwen3-14B two-shot, full transcript"}
TEXT = {"bow_full": "Bag of words, whole transcript",
        "bow_last_sender": "Bag of words, last sender message",
        "length_only": "Length only",
        "short_keyword_rule": "Short keyword rule (10 words picked on training)"}
TABLE1_COLS = ["row", "model", "family", "scored_as", "cut", "macro_f1", "caught_share", "caught_n",
               "false_alarm_share", "false_alarm_n", "median_messages_to_first_flag", "auroc", "auroc_on",
               "card_minus_row_macro_f1", "card_minus_row_macro_f1_ci_low", "card_minus_row_macro_f1_ci_high",
               "card_minus_row_auroc", "card_minus_row_auroc_ci_low", "card_minus_row_auroc_ci_high",
               "card_minus_row_caught", "card_minus_row_caught_ci_low", "card_minus_row_caught_ci_high",
               "card_minus_row_false_alarms", "card_minus_row_false_alarms_ci_low",
               "card_minus_row_false_alarms_ci_high", "counts_in_bar2_R", "note"]


def paired(row: str) -> dict:
    """The card minus a row: macro F1 and AUROC as the final test saved them, caught and false alarms from
    paired_rates.json (the same resamples)."""
    k = f"card - {row}"
    return {"card_minus_row_macro_f1": FINAL("comparisons", k, "macro_f1_end", "diff"),
            "card_minus_row_macro_f1_ci_low": FINAL("comparisons", k, "macro_f1_end", "ci", 0),
            "card_minus_row_macro_f1_ci_high": FINAL("comparisons", k, "macro_f1_end", "ci", 1),
            "card_minus_row_auroc": FINAL("comparisons", k, "auroc_end", "diff"),
            "card_minus_row_auroc_ci_low": FINAL("comparisons", k, "auroc_end", "ci", 0),
            "card_minus_row_auroc_ci_high": FINAL("comparisons", k, "auroc_end", "ci", 1),
            **paired_rates(row)}


def paired_rates(row: str, macro_f1: bool = False) -> dict:
    """The card minus a row in caught and false alarms, and in macro F1 for the rows the final test did not compare,
    from paired_rates.json (the final test's resamples)."""
    out = {}
    for k in ("macro_f1",) * macro_f1 + ("caught", "false_alarms"):
        out[f"card_minus_row_{k}"] = PAIRED("card_minus_row", row, k, "diff")
        out[f"card_minus_row_{k}_ci_low"] = PAIRED("card_minus_row", row, k, "ci", 0)
        out[f"card_minus_row_{k}_ci_high"] = PAIRED("card_minus_row", row, k, "ci", 1)
    return out


def paired_agree():
    """paired_rates.json must give the final test's saved macro F1 comparisons back (it checks this before writing)."""
    for key, saved in FINAL.data["comparisons"].items():
        new = PAIRED.data["card_minus_row"][key.split(" - ", 1)[1]]["macro_f1"]
        if (new["diff"], new["ci"]) != (saved["macro_f1_end"]["diff"], saved["macro_f1_end"]["ci"]):
            raise SystemExit(f"paired_rates.json and metrics.json disagree on {key}")


def shares(caught: Num, fa: Num, what: str) -> dict:
    return {"caught_share": caught, "caught_n": count(caught, N_MAL, what + " caught"),
            "false_alarm_share": fa, "false_alarm_n": count(fa, N_BEN, what + " false alarms")}


def table1() -> list:
    paired_agree()
    rows = []
    base = ("card", "main")
    rows.append({"row": "card", "model": CARD_TYPE["card"], "family": "readable card",
                 "scored_as": "first crossing of the running risk (flagged if the risk ever reaches the threshold), "
                              "no abstention",
                 "cut": FROZEN("threshold_end"), "macro_f1": FINAL(*base, "macro_f1"),
                 **shares(FINAL(*base, "flagged_malicious"), FINAL(*base, "false_alarms_benign"), "card"),
                 "median_messages_to_first_flag": FINAL(*base, "median_messages_to_first_flag"),
                 "auroc": FINAL(*base, "auroc_highest_risk"),
                 "auroc_on": ("highest risk so far at the end (equal to the end risk: the final card's lines are all "
                              "positive, so its risk only climbs)"),
                 "counts_in_bar2_R": "the card", "note": "threshold picked out of fold on training (macro F1 maximum)"})
    for name, label in FULL_READS.items():
        r = ("references", name)
        cut_note = {"opus_judge": "risk 0-100 >= cut", "decision_full_read": "probability >= cut"}.get(
            name, "probability >= its training threshold (near 0: Qwen's probabilities are very peaked)")
        rows.append({"row": name, "model": label, "family": "full-transcript LLM reference",
                     "scored_as": f"one read of the whole transcript; flagged when {cut_note}, cut picked on training",
                     "cut": (FROZEN("judge", "full") if name == "opus_judge" else FROZEN("full_read", "full")
                             if name == "decision_full_read" else FROZEN("qwen", "ref0" if "zero" in name else "ref2")),
                     "macro_f1": FINAL(*r, "macro_f1"),
                     **shares(FINAL(*r, "flagged_malicious"), FINAL(*r, "flagged_benign"), name),
                     "auroc": FINAL(*r, "auroc"),
                     "auroc_on": "risk 0-100" if name == "opus_judge" else "probability of malicious",
                     **paired(name), "counts_in_bar2_R": "yes",
                     "note": "sets R (the highest reference)" if name == "opus_judge" else ""})
        if name in ("opus_judge", "qwen_zero_shot", "qwen_two_shot"):
            a = ("raw_verdicts", name)
            rows.append({"row": f"{name}_raw_verdict", "model": f"{label}, raw verdict",
                         "family": "full-transcript LLM reference", "scored_as": "the model's own verdict",
                         "macro_f1": FINAL(*r, "raw_verdict", "macro_f1"),
                         **shares(ADDED(*a, "caught"), ADDED(*a, "false_alarms"), name + " raw"),
                         **paired_rates(f"{name}_raw_verdict", macro_f1=True),
                         "counts_in_bar2_R": "no (reported, not counted)",
                         "note": "caught and false alarms added after the test, from the saved verdicts "
                                 "(added_after_test.json); the macro F1 is the final test's"})
    for name, key, value in (("paper_gpt4_turbo_two_shot", "paper_gpt4_turbo_two_shot",
                              "SEConvo paper: GPT-4-Turbo two-shot (published)"),
                             ("paper_convosentinel", "paper_convosentinel", "SEConvo paper: ConvoSentinel (published)")):
        rows.append({"row": name, "model": value, "family": "published (SEConvo paper)",
                     "scored_as": "as published, on the same 360 human-labelled test conversations",
                     "macro_f1": FINAL("bars", "2_close_to_a_full_read", "references", key),
                     "counts_in_bar2_R": "yes", "note": PAPER_REF})
    for name in ("latest", "keyword_card", "lr", "rounded_lr"):
        b = ("baselines", name)
        rows.append({"row": name, "model": CARD_TYPE[name], "family": "card-type baseline",
                     "scored_as": "first crossing of its running risk at its own training threshold, like the card",
                     "cut": FINAL(*b, "threshold"), "macro_f1": FINAL(*b, "macro_f1"),
                     **shares(FINAL(*b, "flagged_malicious"), FINAL(*b, "false_alarms_benign"), name),
                     "median_messages_to_first_flag": FINAL(*b, "median_messages_to_first_flag"),
                     "auroc": FINAL(*b, "auroc_highest_risk"), "auroc_on": "highest risk so far at the end",
                     **paired(name),
                     "note": ("threshold picked on training for first crossing (bar 1, clarified on Dec 2)"
                              if name == "latest" else "")})
        if name == "latest":
            e = ("baselines", "latest", "at_its_end_threshold")
            rows.append({"row": "latest_end_threshold_first_crossing",
                         "model": "Card on the latest message only, at its end-of-conversation threshold",
                         "family": "card-type baseline", "scored_as": "first crossing of that threshold",
                         "cut": FINAL(*e, "threshold"), "macro_f1": FINAL(*e, "first_crossing_macro_f1"),
                         **shares(PAIRED("rows", "latest_end_threshold_first_crossing", "caught"),
                                  FINAL(*e, "first_crossing_false_alarms"), "latest end first crossing"),
                         **paired_rates("latest_end_threshold_first_crossing", macro_f1=True),
                         "note": "reported next to bar 1; its caught share was not saved by the final test and "
                                 "comes from paired_rates.json"})
            rows.append({"row": "latest_end_threshold_end",
                         "model": "Card on the latest message only, end risk at its end-of-conversation threshold",
                         "family": "card-type baseline", "scored_as": "the risk after the last message only",
                         "cut": FINAL(*e, "threshold"), "macro_f1": FINAL(*e, "end_macro_f1"),
                         **shares(PAIRED("rows", "latest_end_threshold_end", "caught"),
                                  PAIRED("rows", "latest_end_threshold_end", "false_alarms"), "latest end risk"),
                         **paired_rates("latest_end_threshold_end", macro_f1=True),
                         "note": "reported next to bar 1 (its cross-validation number); its shares were not saved by "
                                 "the final test and come from paired_rates.json"})
    for name, label in TEXT.items():
        b = ("baselines", name)
        row = {"row": name, "model": label, "family": "text baseline (unreadable)" if name.startswith("bow")
               else "text baseline", "macro_f1": FINAL(*b, "macro_f1"),
               **shares(FINAL(*b, "flagged_malicious"), FINAL(*b, "flagged_benign"), name), **paired(name)}
        if name == "short_keyword_rule":
            row.update(scored_as="flagged if any of its words appears in the transcript",
                       note="no score, so no AUROC (its paired AUROC treats the flag as the score)")
        else:
            row.update(scored_as="probability >= cut picked on training", cut=FINAL(*b, "cut"),
                       auroc=FINAL(*b, "auroc"), auroc_on="probability of malicious")
            if name == "bow_full":
                row["note"] = "cheap but unreadable; not counted in bar 2's R"
        rows.append(row)
    return rows


# ------------------------------------------------------------------ item 2: the final card

def wording() -> dict:
    """The frozen wording (v3) of every concept the reader is asked, as sent (reader.question_text)."""
    return {c.key: c for c in LR.wording(LR.FROZEN)}


def card_features() -> dict:
    """The card's features from the code (memory.features on set B): {name: Feature}."""
    import numpy as np
    B = K.concept_set("B")
    _, info = memory.features(np.zeros((2, len(K.asked(B))), np.int8), np.array([True, False]), B)
    return {f.name: f for f in info}


ROLE_WORD = {"sender": "sender", "recipient": "recipient"}


def what_it_counts(f, concepts) -> str:
    if f.kind == "breadth":
        return ("at least two of the five request concepts (1-5) answered yes so far, each in any sender message "
                "(a concept counts once however often it is seen)")
    c = concepts[f.concept]
    times = "at least two {} messages" if f.kind == "ge2" else "at least one {} message"
    return f"concept {c.num} ({c.name}) answered yes in {times.format(ROLE_WORD[c.role])} so far"


def final_card() -> tuple:
    words, feats = wording(), card_features()
    reg = K.REGISTRY
    csv_points = {r["feature"]: int(r["points"]) for r in
                  csv.DictReader((ROOT / "results/pipeline-card/points_design_5min.csv").open())}
    csv_commit = commit_of("results/pipeline-card/points_design_5min.csv")
    lines = []
    for i, p in enumerate(FROZEN.data["final_card"]["points"]):
        f = feats[p["feature"]]
        keys = sorted(memory.concepts_of(f, K.concept_set("B")))
        pts = FROZEN("final_card", "points", i, "points")
        if csv_points[p["feature"]] != pts.value:
            raise SystemExit(f"{p['feature']}: frozen.json and points_design_5min.csv disagree")
        pts.refs.append(("results/pipeline-card/points_design_5min.csv", csv_commit, f"{p['feature']}/points"))
        lines.append({"line": i + 1, "feature": p["feature"], "points": pts, "kind": f.kind,
                      "role": reg[keys[0]].role, "concepts_read": " ".join(keys),
                      "what_it_counts": what_it_counts(f, reg),
                      "question_wording_v3": " | ".join(f"{k}: {RD.question_text(words[k])}" for k in keys)})
    if MISSED.data["features"] != [{"feature": ln["feature"], "kind": ln["kind"], "points": ln["points"].value}
                                   for ln in lines]:
        raise SystemExit("the card's feature kinds differ from exploratory_missed.json")
    fc = ("final_card",)
    intercept, mult, t = FROZEN(*fc, "intercept"), FROZEN(*fc, "multiplier"), FROZEN("threshold_end")
    need = MISSED("points_needed")
    calc = math.ceil(mult.value * math.log(t.value / (1 - t.value)) - intercept.value)
    if calc != need.value:
        raise SystemExit("points needed: the formula and exploratory_missed.json disagree")
    risk = lambda pts: 1 / (1 + math.exp(-(intercept.value + pts) / mult.value))    # noqa: E731
    total = derive(sum(ln["points"].value for ln in lines), *[ln["points"] for ln in lines], how="sum of the points")
    settings = [
        ("size (number of lines)", FROZEN(*fc, "size"), ""),
        ("intercept", intercept, ""),
        ("multiplier", mult, "5 decimals as stored; the final test used the cached card itself"),
        ("risk formula", None, "risk = 1 / (1 + exp(-(intercept + points) / multiplier)) "
                               "= 1 / (1 + exp(-(points - 10) / 1.87222))"),
        ("threshold (risk), full precision", t, "picked out of fold on training (macro F1 maximum); shown as 0.515"),
        ("threshold (points) on yes/no labels", need,
         "the fewest whole points whose risk reaches the threshold: 10 points give 0.5, 11 give 0.630"),
        ("risk at 10 points", derive(round(risk(10), 6), intercept, mult, how="risk formula"), ""),
        ("risk at 11 points", derive(round(risk(11), 6), intercept, mult, how="risk formula"), ""),
        ("highest possible points", total, ""),
        ("highest possible risk", derive(round(risk(total.value), 6), intercept, mult, total, how="risk formula"), ""),
        ("after-5 threshold (risk), full precision", FROZEN("threshold_5"),
         "for 'what the first 5 messages can tell' only; the alarm uses the one threshold above"),
        ("person-review band width", FROZEN("band_width"),
         "conversations whose highest risk is within this distance of the threshold are sent to a person (bar 5); "
         "the width that sends 10% of the training conversations"),
        ("Monte Carlo draws per conversation", FROZEN("design", "n_draws"),
         "the running risk is the mean, over the draws, of the card's risk on each draw's features; each answer is "
         "drawn yes with the reader's probability, independently"),
        ("Monte Carlo seed", FROZEN("design", "seed"),
         "one generator per conversation: numpy default_rng([seed, conversation id]) (pipeline/uncertainty.py "
         "rng_for), so the draws do not depend on scoring order"),
        ("features offered to the solver", P5("final_card", "features_offered"), "after the 1% / 99% filter"),
        ("RiskSLIM optimality gap at the 5-minute limit", P5("final_card", "certificate", "gap"),
         "not certified optimal: the best card found within 5 minutes"),
        ("RiskSLIM optimality gap at the 1-hour check", P5("certificate_check", "one_hour", "certificate", "gap"),
         "the 1-hour solve found a different card; the 5-minute card is the one used"),
    ]
    table = [{"points": p, "risk": derive(round(risk(p), 6), intercept, mult, how="risk formula"),
              "reachable_on_yes_no_labels": "yes" if p in subset_sums([ln["points"].value for ln in lines]) else "no",
              "at_or_above_threshold": "yes" if risk(p) >= t.value else "no"}
             for p in range(total.value + 1)]
    return lines, [{"setting": s, "value": v if v is not None else "", "note": n} for s, v, n in settings], table


def subset_sums(points) -> set:
    sums = {0}
    for p in points:
        sums |= {s + p for s in sums}
    return sums


# ------------------------------------------------------------------ item 3: early catch by message number

def early_catch() -> list:
    rows = []
    t = FROZEN("threshold_end")
    for i, r in enumerate(FINAL.data["card"]["running_alarm"]["early_catch"]):
        k = ("card", "running_alarm", "early_catch", i)
        rows.append({"split": "test", "series": "card", "message": FINAL(*k, "message"), "cut": t,
                     "flagged_malicious": FINAL(*k, "flagged_malicious"), "flagged_benign": FINAL(*k, "flagged_benign"),
                     "note": "first crossing at or before message min(k, n); the longest test conversation has 20 "
                             "messages, so k = 20 is the end"})
    for read, at in (("first5", 5), ("full", "end")):
        for which, label in (("training_cut", "its training cut"),
                             ("matched_cut", "the cut matched on training to the card's false-alarm rate")):
            j = ("judge_early", read, which)
            rows.append({"split": "test", "series": f"judge_{read}_{which}", "message": at, "cut": FINAL(*j, "cut"),
                         "flagged_malicious": FINAL(*j, "caught"), "flagged_benign": FINAL(*j, "false_alarms"),
                         "note": f"the Opus judge's {'first-5' if read == 'first5' else 'full-transcript'} read at "
                                 f"{label}; it has no per-message reads"})
    b = ("baselines", "latest")
    rows.append({"split": "test", "series": "latest_message_card", "message": "end", "cut": FINAL(*b, "threshold"),
                 "flagged_malicious": FINAL(*b, "flagged_malicious"), "flagged_benign": FINAL(*b, "false_alarms_benign"),
                 "note": "ever flagged by the end only: its per-message curve on test was not saved, and computing it "
                         "would mean scoring the test set again; median messages to its first flag: "
                         f"{FINAL.data['baselines']['latest']['median_messages_to_first_flag']:g}"})
    t6 = P6("threshold_end")
    for i, r in enumerate(P6.data["early_catch"]["card"]):
        k = ("early_catch", "card", i)
        rows.append({"split": "training (out of fold)", "series": "card", "message": P6(*k, "message"), "cut": t6,
                     "flagged_malicious": P6(*k, "flagged_malicious"), "flagged_benign": P6(*k, "flagged_benign"),
                     "note": "part 6; the longest training conversation has 23 messages"})
    for read, at in (("first5", 5), ("full", "end")):
        j = ("early_catch", "judge", read)
        rows.append({"split": "training (in sample)", "series": f"judge_{read}_training_cut", "message": at,
                     "cut": P6(*j, "cut"), "flagged_malicious": P6(*j, "flagged_malicious"),
                     "flagged_benign": P6(*j, "flagged_benign"), "note": "cut picked on these same training reads"})
        j = ("early_catch", "judge_at_card_false_alarms", read, "judge")
        rows.append({"split": "training (in sample)", "series": f"judge_{read}_matched_cut", "message": at,
                     "cut": P6(*j, "cut"), "flagged_malicious": P6(*j, "caught"), "flagged_benign": P6(*j, "false_alarms"),
                     "note": "cut moved on these same training reads to the card's false-alarm rate"})
    return rows


# ------------------------------------------------------------------ item 4: costs

def costs() -> list:
    c = ("costs",)
    d = ("costs", "reader_deployed")
    reader_note = ("measured usage of the decision model on the training conversations (mean per conversation); "
                   "one call per message asks one question per concept of the message's role")
    deployed_note = ("only the card's 9 concepts (8 sender questions, 1 recipient question); measured usage split "
                     "by an estimate (each call's tokens split over its questions in proportion to the reader's "
                     "per-question estimate); a reader asking only these questions was not run")
    judge_note = ("ESTIMATE: each batch's transcript tokens split over its reads by words, plus the batch's output per "
                  "read; leaves out the fixed subagent context and any prompt caching")
    rows = [
        {"item": "deployed reader, every message", "tokens": P6(*d, "every_message", "tokens"),
         "usd": P6(*d, "every_message", "usd"), "messages_or_reads": P6(*d, "every_message", "messages"),
         "kind": "measured, split by an estimate", "note": deployed_note},
        {"item": "deployed reader, stopping at the first alarm", "tokens": P6(*d, "until_first_alarm", "tokens"),
         "usd": P6(*d, "until_first_alarm", "usd"), "messages_or_reads": P6(*d, "until_first_alarm", "messages"),
         "kind": "measured, split by an estimate",
         "note": deployed_note + "; stops at the out-of-fold first alarm, a conversation never flagged is read in full"},
        {"item": "all 23 questions: frozen pass", "tokens": P6(*c, "reader", "frozen_pass", "tokens"),
         "usd": P6(*c, "reader", "frozen_pass", "usd"), "messages_or_reads": P6(*c, "reader", "frozen_pass", "calls"),
         "questions": P6(*c, "reader", "frozen_pass", "questions"), "kind": "measured", "note": reader_note},
        {"item": "all 23 questions: borderline re-asks", "tokens": P6(*c, "reader", "borderline_reasks", "tokens"),
         "usd": P6(*c, "reader", "borderline_reasks", "usd"),
         "messages_or_reads": P6(*c, "reader", "borderline_reasks", "calls"), "kind": "measured",
         "note": "answers between 0.25 and 0.75 asked again with two rewordings (one call per message and rewording)"},
        {"item": "all 23 questions: total (as run on training)", "tokens": P6(*c, "reader", "tokens"),
         "usd": P6(*c, "reader", "usd"), "kind": "measured", "note": "frozen pass plus re-asks"},
        {"item": "all 23 questions on test (check)",
         "usd": derive(round(TEST_LABELS("spent").value / N_TEST.value, 7), TEST_LABELS("spent"), N_TEST,
                       how="total test spend / 360 conversations"),
         "messages_or_reads": derive(round(TEST_LABELS("messages").value / N_TEST.value, 5), TEST_LABELS("messages"),
                                     N_TEST, how="test messages / 360 conversations"),
         "kind": "measured (total spend of the test labels)",
         "note": "the same reader on the 4,149 test messages, pass plus re-asks; tokens per conversation not saved"},
        {"item": "Opus judge, single read of the full transcript", "tokens": P6(*c, "judge_full_read", "tokens"),
         "input_tokens": P6(*c, "judge_full_read", "input_tokens"),
         "output_tokens": P6(*c, "judge_full_read", "output_tokens"), "usd": P6(*c, "judge_full_read", "usd"),
         "messages_or_reads": P6(*c, "judge_full_read", "reads"), "kind": "estimate", "note": judge_note},
        {"item": "Opus judge, re-reading the conversation after every message",
         "tokens": P6(*c, "judge_running", "tokens"), "input_tokens": P6(*c, "judge_running", "input_tokens"),
         "output_tokens": P6(*c, "judge_running", "output_tokens"), "usd": P6(*c, "judge_running", "usd"),
         "messages_or_reads": P6(*c, "judge_running", "reads"), "kind": "estimate",
         "note": judge_note + "; built from its full reads, since per-message reads were never run"},
        {"item": "Opus judge, measured subagent tokens per read (whole run)",
         "tokens": derive(round(JUDGE_RUN("tokens", "total").value / (JUDGE_RUN("tokens", "train", "reads").value
                                                                      + JUDGE_RUN("tokens", "test", "reads").value), 1),
                          JUDGE_RUN("tokens", "total"), JUDGE_RUN("tokens", "train", "reads"),
                          JUDGE_RUN("tokens", "test", "reads"), how="all subagent tokens / all 2,800 reads"),
         "output_tokens": derive(round((JUDGE_RUN("tokens", "train", "output_tokens").value
                                        + JUDGE_RUN("tokens", "test", "output_tokens").value)
                                       / (JUDGE_RUN("tokens", "train", "reads").value
                                          + JUDGE_RUN("tokens", "test", "reads").value), 1),
                                 JUDGE_RUN("tokens", "train", "output_tokens"),
                                 JUDGE_RUN("tokens", "test", "output_tokens"), JUDGE_RUN("tokens", "train", "reads"),
                                 JUDGE_RUN("tokens", "test", "reads"), how="all output tokens / all 2,800 reads"),
         "messages_or_reads": "1 read", "kind": "measured (whole run)",
         "note": "includes each subagent's fixed context (about 62.8k tokens per subagent, 30 subagents), which the "
                 "estimates above leave out; mean over full and first-5 reads; run under a subscription, so no "
                 "per-token dollars"},
        {"item": "decision model, single read of the full transcript (reference)",
         "usd": derive(round(FULL_READ("spend_usd").value / (FULL_READ("reads", "train", "reads").value
                                                             + FULL_READ("reads", "test", "reads").value), 7),
                       FULL_READ("spend_usd"), FULL_READ("reads", "train", "reads"), FULL_READ("reads", "test", "reads"),
                       how="total spend / all reads (training and test, full and first-5 reads)"),
         "messages_or_reads": "1 read", "kind": "measured (total spend / reads)",
         "note": "mean over its full and first-5 reads; tokens not saved per read"},
    ]
    pr = ("costs", "prices_usd_per_million_tokens")
    rows += [
        {"item": "list price: decision model, input (per 1M tokens)", "usd": P6(*pr, "reader", "input"),
         "kind": "list price", "prices_date": const("28 Nov 2026", "pipeline/reader.py", "PRICES (comment)"),
         "note": "developers.openai.com/api/docs/pricing and the Decisions guide"},
        {"item": "list price: decision model, cached input (per 1M tokens)", "usd": P6(*pr, "reader", "cached"),
         "kind": "list price", "prices_date": const("28 Nov 2026", "pipeline/reader.py", "PRICES (comment)")},
        {"item": "list price: decision model, cache write (per 1M tokens)", "usd": P6(*pr, "reader", "cache_write"),
         "kind": "list price", "prices_date": const("28 Nov 2026", "pipeline/reader.py", "PRICES (comment)")},
        {"item": "list price: decision model, output (per 1M tokens)", "usd": P6(*pr, "reader", "output"),
         "kind": "list price", "prices_date": const("28 Nov 2026", "pipeline/reader.py", "PRICES (comment)")},
        {"item": "list price: Opus (judge), input (per 1M tokens)", "usd": P6(*pr, "judge", "input"),
         "kind": "list price", "prices_date": const("3 Nov 2026", "pipeline/parts.py", "OPUS_PRICES (comment)"),
         "note": "Anthropic's model table, as cached on that date"},
        {"item": "list price: Opus (judge), output (per 1M tokens)", "usd": P6(*pr, "judge", "output"),
         "kind": "list price", "prices_date": const("3 Nov 2026", "pipeline/parts.py", "OPUS_PRICES (comment)")},
    ]
    return rows


# ------------------------------------------------------------------ item 5: ablations

def run_row(part, run, what, chosen, train=None, test=None, test_end_key=None, note="") -> dict:
    """train: (Source, run key) of a part's cross-validation run; test: the final test's ablation or baseline key."""
    row = {"part": part, "run": run, "what_changes": what, "chosen_on_training": chosen, "note": note}
    if train:
        src, key = train
        row.update(training_end_macro_f1=src("runs", key, "end", "macro_f1"),
                   training_after_5_macro_f1=src("runs", key, "after_5", "macro_f1"),
                   training_threshold=src("runs", key, "threshold_end"))
    if test:
        t = test
        row.update(test_first_crossing_macro_f1=FINAL(*t, "macro_f1"),
                   test_end_macro_f1=FINAL(*(test_end_key or (*t, "end_macro_f1"))),
                   test_auroc_highest_risk=FINAL(*t, "auroc_highest_risk"))
        if FINAL.has(*t, "after_5_macro_f1"):
            row["test_after_5_macro_f1"] = FINAL(*t, "after_5_macro_f1")
    return row


def ablations() -> list:
    card_test = ("card", "main")
    card_end = ("ablation", "part6_two_in_a_row", "end_macro_f1")     # the card's own running risk, end at its threshold
    rows = [
        run_row("1", "A", "concept set A (concepts 1-15), part 1's setup (Opus labels to learn from and predict with)",
                "no", (P1, "A")),
        run_row("1", "B", "concept set B (A + concepts 16-22), part 1's setup", "yes", (P1, "B")),
        run_row("1", "B + promises_own_proof_later", "B + round 3's first candidate, part 1's setup",
                "no (not admitted)", (P1, "B+d_promises_own_proof_later")),
        run_row("1", "B + audience_appeal_reason", "B + round 3's second candidate, part 1's setup",
                "no (not admitted)", (P1, "B+d_audience_appeal_reason")),
    ]
    a = INPUTS
    rows.append({**run_row("1 (final design)", "set A under the final design", "concept set A with every later choice",
                           "no", test=("ablation", "set_A")),
                 "training_first_crossing_macro_f1": a("new_training_numbers", "set_A", "macro_f1"),
                 "training_end_macro_f1": a("new_training_numbers", "set_A", "end_macro_f1"),
                 "training_after_5_macro_f1": a("new_training_numbers", "set_A", "after_5_macro_f1"),
                 "training_threshold": a("new_training_numbers", "set_A", "threshold"),
                 "note": "part 7's ablation run (training numbers from the inputs check)"})
    rows.append({**run_row("1 (final design)", "set B under the final design (the card)", "the card", "yes",
                           (P5, "design"), card_test, card_end),
                 "training_first_crossing_macro_f1": P6("runs", "run1_no_abstention", "macro_f1"),
                 "test_after_5_macro_f1": FINAL("card", "first_5_messages", "macro_f1"),
                 "note": "test end macro F1 read from the two-in-a-row row, which scores the card's own running risk"})
    p3 = {"design": ("learns from Opus labels, predicts with the reader's probabilities, propagated", "no"),
          "run1": ("predicts with the reader's yes/no labels (no propagation)", "no"),
          "run2": ("learns from the reader's yes/no labels (part 3's winner)", "yes"),
          "run3": ("graded levels for the vague concepts", "no"),
          "pilot_ref": ("learns from and predicts with the reader's yes/no labels (the earlier pilots' setup)", "no (reference)")}
    for run, (what, chosen) in p3.items():
        rows.append(run_row("3", run, what, chosen, (P3, run), ("ablation", f"part3_{run}")))
    p4 = {"design": ("memory: so far, 2+, recent windows (2, 3, 5), ladder, breadth (= part 3's winner)", "no",
                     ("ablation", "part3_run2"), "same configuration as part 3 run 2, so the same test numbers"),
          "run1": ("memory: so far, 2+, ladder, breadth (no windows)", "yes", None, "the card"),
          "run2": ("design memory + position features", "no", ("ablation", "part4_run2"), ""),
          "run3": ("two-lane memory", "no", ("ablation", "part4_run3"), ""),
          "run4": ("design memory + pattern features", "no", ("ablation", "part4_run4"), "")}
    for run, (what, chosen, test, note) in p4.items():
        if run == "run1":
            rows.append({**run_row("4", run, what, chosen, (P4, run), card_test, card_end), "note": note,
                         "test_after_5_macro_f1": FINAL("card", "first_5_messages", "macro_f1")})
        else:
            rows.append(run_row("4", run, what, chosen, (P4, run), test, note=note))
    p5 = {"design": ("RiskSLIM, size 7, with signs and one version per concept", "yes", None),
          "run1": ("no 'one version per concept'", "no", ("ablation", "part5_run1")),
          "run2": ("no signs", "no", ("ablation", "part5_run2")),
          "run3": ("FasterRisk instead of RiskSLIM (constraints as run 1)", "no", ("ablation", "part5_run3")),
          "lr": ("logistic regression on every offered feature (reference, unreadable)", "reference",
                 ("baselines", "lr")),
          "rounded_lr": ("rounded logistic regression (reference)", "reference", ("baselines", "rounded_lr"))}
    for run, (what, chosen, test) in p5.items():
        if run == "design":
            rows.append({**run_row("5", run, what, chosen, (P5, run), card_test, card_end), "note": "the card",
                         "test_after_5_macro_f1": FINAL("card", "first_5_messages", "macro_f1")})
        else:
            rows.append(run_row("5", run, what, chosen, (P5, run), test))
    rows += [
        {"part": "6", "run": "run1", "what_changes": "first crossing, no abstention (the main number)", "chosen_on_training":
         "yes (the pre-registered bars)", "training_first_crossing_macro_f1": P6("runs", "run1_no_abstention", "macro_f1"),
         "test_first_crossing_macro_f1": FINAL("card", "main", "macro_f1"),
         "training_threshold": P6("threshold_end"), "note": "the card"},
        {"part": "6", "run": "design", "what_changes": "first crossing, the 10% band sent to a person",
         "chosen_on_training": "yes, as bar 5 (person review)",
         "training_macro_f1_kept": P6("runs", "design", "macro_f1_kept"),
         "training_share_sent": P6("runs", "design", "deferred_share"),
         "test_macro_f1_kept": FINAL("card", "person_review", "macro_f1_kept"),
         "test_share_sent": FINAL("card", "person_review", "share_sent"),
         "note": "macro F1 on the conversations kept (not sent to a person)"},
        {"part": "6", "run": "run2", "what_changes": "two crossings in a row", "chosen_on_training": "no",
         "training_first_crossing_macro_f1": P6("runs", "run2_two_in_a_row", "macro_f1"),
         "test_first_crossing_macro_f1": FINAL("ablation", "part6_two_in_a_row", "macro_f1"),
         "test_auroc_highest_risk": FINAL("ablation", "part6_two_in_a_row", "auroc_highest_risk"),
         "note": "the alarm needs two messages in a row at or above the threshold"},
    ]
    return rows


# ------------------------------------------------------------------ item 6: exploratory tables

LEVEL = {"1": "1, clear", "2": "2, slightly ambiguous", "3": "3, very ambiguous", "all": "all"}


def exploratory() -> tuple:
    amb = []
    for lv, label in LEVEL.items():
        k = ("by_ambiguity", "levels", lv)
        amb.append({"ambiguity": label, "conversations": EXPL(*k, "conversations"),
                    "malicious": EXPL(*k, "malicious"), "benign": EXPL(*k, "benign"),
                    "card_macro_f1": EXPL(*k, "card", "macro_f1"), "card_caught": EXPL(*k, "card", "caught"),
                    "card_false_alarms": EXPL(*k, "card", "false_alarms"),
                    "judge_macro_f1": EXPL(*k, "judge", "macro_f1"), "judge_caught": EXPL(*k, "judge", "caught"),
                    "judge_false_alarms": EXPL(*k, "judge", "false_alarms"),
                    "card_minus_judge": EXPL(*k, "card_minus_judge", "diff"),
                    "ci_low": EXPL(*k, "card_minus_judge", "ci", 0), "ci_high": EXPL(*k, "card_minus_judge", "ci", 1),
                    "share_above_0": EXPL(*k, "card_minus_judge", "share_above_0")})
    t = ("training_human_vs_intended",)
    train = [{"group": "40 human-labelled training conversations", "conversations": EXPL(*t, "a", "conversations"),
              "macro_f1": EXPL(*t, "a", "macro_f1"), "ci_low": EXPL(*t, "a", "ci", 0), "ci_high": EXPL(*t, "a", "ci", 1),
              "caught": EXPL(*t, "a", "caught"), "false_alarms": EXPL(*t, "a", "false_alarms")},
             {"group": "1,000 training conversations with intended labels",
              "conversations": EXPL(*t, "b", "conversations"), "macro_f1": EXPL(*t, "b", "macro_f1"),
              "ci_low": EXPL(*t, "b", "ci", 0), "ci_high": EXPL(*t, "b", "ci", 1), "caught": EXPL(*t, "b", "caught"),
              "false_alarms": EXPL(*t, "b", "false_alarms")},
             {"group": "difference (human - intended)", "macro_f1": EXPL(*t, "a_minus_b", "diff"),
              "ci_low": EXPL(*t, "a_minus_b", "ci", 0), "ci_high": EXPL(*t, "a_minus_b", "ci", 1)}]
    q = {"conversations": "clear attacks (ambiguity 1, malicious)",
         "no_concept_seen_twice": "never had a concept seen twice",
         "two_request_types": "two request types (info_types_ge2 on)",
         "no_card_feature_at_all": "no card feature at all",
         "mean_card_features_on": "mean card features on",
         "mean_points_on_yes_no_labels": "mean points on the yes/no labels (11 needed)",
         "mean_highest_risk_so_far": "mean highest risk so far (equal to the end risk)",
         "mean_gap_below_threshold": "mean gap below the threshold (0.515; negative = above)",
         "within_the_band": "within the 10% band (sent to a person)",
         "judge_caught": "caught by the Opus judge (full read, cut 67)"}
    missed = [{"quantity": label, "missed_by_card": MISSED("missed", key), "caught_by_card": MISSED("caught", key)}
              for key, label in q.items()]
    return amb, train, missed


# ------------------------------------------------------------------ item 7: the bars, exactly as committed

def bars_text() -> str:
    """The bars and bar 1's clarification, cut from the frozen copy of the plan by the same rule that cut them from
    the development repository's history, and checked against the hashes of the blocks read there with git show."""
    doc = (ROOT / PREREG).read_text().split("\n")
    start = doc.index("**Pass bars, fixed on Dec 2 before any test score (Valerie).**")
    end = next(i for i in range(start, len(doc)) if doc[i].startswith("5. **Person review.**"))
    block = "\n".join(doc[start:end + 1])
    c0 = doc.index(next(ln for ln in doc if ln.startswith("**Clarified on Dec 2, before any test score")))
    c1 = c0 + 1
    while c1 < len(doc) and doc[c1].startswith("- "):
        c1 += 1
    clar = "\n".join(doc[c0:c1])
    sha = lambda t: hashlib.sha256(t.encode()).hexdigest()  # noqa: E731
    if sha(block) != BLOCK_SHA256["bars"] or sha(clar) != BLOCK_SHA256["clarification"]:
        raise SystemExit("the bars text is not verbatim")
    return (f"<!-- The five pass bars exactly as committed in {BARS_COMMIT} ({PLAN}, lines {PLAN_LINES[0]}-{PLAN_LINES[1]}), "
            f"then the clarification added in {CLARIFIED_COMMIT}, before any test score. Both blocks are copied "
            "verbatim by paper/make_data.py; nothing else in this file is part of them. -->\n\n"
            f"## The bars ({BARS_COMMIT}, verbatim)\n\n{block}\n\n"
            f"## The clarification of bar 1 ({CLARIFIED_COMMIT}, verbatim)\n\n{clar}\n")


def bars_results() -> list:
    b, bars = ("bars",), FINAL.data["bars"]
    result = lambda k: "pass" if bars[k]["pass"] else "fail"           # noqa: E731
    early = bars["3_how_early"]["what_the_running_alarm_does"]
    return [
        {"bar": "1. History matters", "rule": "card - latest-message card >= +0.03, paired interval above 0",
         "value": FINAL(*b, "1_history", "diff"), "ci_low": FINAL(*b, "1_history", "ci", 0),
         "ci_high": FINAL(*b, "1_history", "ci", 1), "result": result("1_history")},
        {"bar": "2. Close to a full read", "rule": "card >= R - 0.05",
         "value": FINAL(*b, "2_close_to_a_full_read", "card"),
         "compared_with": f"R: the highest reference macro F1 ({bars['2_close_to_a_full_read']['R_from']})",
         "compared_value": FINAL(*b, "2_close_to_a_full_read", "R"), "result": result("2_close_to_a_full_read")},
        {"bar": "3a. What the first 5 messages can tell", "rule": "reported: macro F1 after 5 messages at 0.061",
         "value": FINAL(*b, "3_how_early", "what_the_first_5_messages_can_tell"),
         "compared_with": "an earlier pilot's reading (ConvoSentinel's 0.74 after 5 messages, minus 0.05)",
         "compared_value": FINAL(*b, "3_how_early", "reading"), "result": "reported"},
        {"bar": "3b. What the running alarm does", "rule": "reported: share of malicious conversations caught by "
                                                          "message 5, at 0.515",
         "value": FINAL(*b, "3_how_early", "what_the_running_alarm_does", "caught_by_message_5"),
         "note": f"median messages to the first flag: {early['median_messages_to_first_flag']:g}; the whole curve is "
                 "in early_catch.csv", "result": "reported"},
        {"bar": "4. Price of readability", "rule": "LR - card <= 0.02 (point estimate)",
         "value": FINAL(*b, "4_price_of_readability", "diff"), "ci_low": FINAL(*b, "4_price_of_readability", "ci", 0),
         "ci_high": FINAL(*b, "4_price_of_readability", "ci", 1), "result": result("4_price_of_readability")},
        {"bar": "5. Person review", "rule": "gain in macro F1 on the kept conversations >= 0.01 (point estimate)",
         "value": FINAL(*b, "5_person_review", "gain"),
         "compared_with": "share of test conversations sent to a person",
         "compared_value": FINAL(*b, "5_person_review", "share_sent"), "result": result("5_person_review")},
    ]


# ------------------------------------------------------------------ item 8: the concepts

SIGN = {1: "+", -1: "-", 0: "free"}


def concepts() -> list:
    words, used = wording(), set()
    feats = card_features()
    by_concept = {}
    for p in FROZEN.data["final_card"]["points"]:
        for k in memory.concepts_of(feats[p["feature"]], K.concept_set("B")):
            used.add(k)
            by_concept.setdefault(k, []).append(p["feature"])
    deployed = P6.data["costs"]["reader_deployed"]["concepts"]
    if sorted(used) != sorted(deployed):
        raise SystemExit("the card's concepts differ from part 6's deployed reader")
    set_b = {c.key for c in K.concept_set("B")}
    v2 = set(LR.WORDINGS["v3"])
    rows = []
    for c in words.values():
        rows.append({"key": c.key, "number": c.num if c.num is not None else "", "name": c.name,
                     "asked_of": "never asked (a rule)" if c.derived else c.role,
                     "sign": SIGN[c.sign], "group": c.group,
                     "in_set_B": "yes" if c.key in set_b else "no (round 3 candidate, not admitted; asked, never used)",
                     "used_by_card": "yes" if c.key in used else "no",
                     "card_lines": " ".join(by_concept.get(c.key, [])),
                     "wording": ("rule" if c.derived else "v2 (kept in the frozen v3)" if c.key in v2
                                 else "v1 (kept in the frozen v3)"),
                     "question_or_rule": ("derived, never asked: a sender message that asks for any of concepts 1-5 "
                                          "right after a recipient message flagged 14 (pipeline/memory.py derive_c13)"
                                          if c.derived else RD.question_text(c))})
    asked = [r for r in rows if r["asked_of"] in ("sender", "recipient")]
    if (len(asked), sum(r["asked_of"] == "sender" for r in asked)) != (23, 20) or len(used) != 9:
        raise SystemExit("expected 23 questions (20 sender, 3 recipient) and 9 card concepts")
    return rows


# ------------------------------------------------------------------ item 9: added after the test

def added_after_test() -> list:
    in_test = "in the final test run (metrics.json); saved, not reported until now"
    after = "after the test, on Dec 6, from saved test scores (added_after_test.json)"
    rows = [{"row": "card", "model": CARD_TYPE["card"], "quantity": "F1, malicious class",
             "value": FINAL("card", "main", "malicious_f1"), "computed": in_test}]
    for name, label in FULL_READS.items():
        rows.append({"row": name, "model": label, "quantity": "F1, malicious class",
                     "value": FINAL("references", name, "malicious_f1"), "computed": in_test})
        if name in ("opus_judge", "qwen_zero_shot", "qwen_two_shot"):
            rows.append({"row": f"{name}_raw_verdict", "model": f"{label}, raw verdict",
                         "quantity": "F1, malicious class", "value": ADDED("raw_verdicts", name, "malicious_f1"),
                         "computed": after})
    for name, label in {**{k: v for k, v in CARD_TYPE.items() if k != "card"}, **TEXT}.items():
        rows.append({"row": name, "model": label, "quantity": "F1, malicious class",
                     "value": FINAL("baselines", name, "malicious_f1"), "computed": in_test})
    for name in FINAL.data["ablation"]:
        rows.append({"row": f"ablation: {name}", "model": f"ablation run {name}", "quantity": "F1, malicious class",
                     "value": FINAL("ablation", name, "malicious_f1"), "computed": in_test})
    rows += [
        {"row": "paper_gpt4_turbo_two_shot", "model": "SEConvo paper: GPT-4-Turbo two-shot",
         "quantity": "F1, malicious class", "value": published(0.77, "Table 7, 2-shot, GPT-4-Turbo, Mal F1"),
         "computed": "published", "note": PAPER_REF},
        {"row": "paper_convosentinel", "model": "SEConvo paper: ConvoSentinel (GPT-4-Turbo)",
         "quantity": "F1, malicious class", "value": published(0.81, "Table 7, ConvoSentinel, GPT-4-Turbo, Mal F1"),
         "computed": "published", "note": PAPER_REF},
        {"row": "card", "model": CARD_TYPE["card"], "quantity": "Brier score, end risk",
         "value": FINAL("card", "main", "brier_end"), "computed": in_test},
        {"row": "card", "model": CARD_TYPE["card"], "quantity": "AUROC, highest risk so far (= end risk)",
         "value": FINAL("card", "main", "auroc_highest_risk"), "computed": in_test + "; also in Table 1"},
        {"row": "card", "model": CARD_TYPE["card"], "quantity": "ECE, end risk",
         "value": FINAL("card", "main", "ece_end"), "computed": in_test},
        {"row": "card", "model": CARD_TYPE["card"], "quantity": "Brier score, risk after 5 messages",
         "value": FINAL("card", "first_5_messages", "brier"), "computed": in_test},
        {"row": "card", "model": CARD_TYPE["card"], "quantity": "AUROC, risk after 5 messages",
         "value": FINAL("card", "first_5_messages", "auroc"), "computed": in_test},
        {"row": "opus_judge", "model": FULL_READS["opus_judge"], "quantity": "Brier score, risk / 100",
         "value": ADDED("judge_reads", "full", "brier"), "computed": after,
         "note": "the judge's 0-100 risk read as a probability; it was not trained to be calibrated"},
        {"row": "opus_judge", "model": FULL_READS["opus_judge"], "quantity": "AUROC, risk",
         "value": FINAL("references", "opus_judge", "auroc"), "computed": in_test + "; also in Table 1"},
        {"row": "opus_judge_first5", "model": "Opus judge, first 5 messages", "quantity": "Brier score, risk / 100",
         "value": ADDED("judge_reads", "first5", "brier"), "computed": after},
        {"row": "opus_judge_first5", "model": "Opus judge, first 5 messages", "quantity": "AUROC, risk",
         "value": ADDED("judge_reads", "first5", "auroc"), "computed": after},
        {"row": "opus_judge_first5", "model": "Opus judge, first 5 messages",
         "quantity": "macro F1 at its training cut (47.5)", "value": ADDED("judge_reads", "first5", "macro_f1"),
         "computed": after, "note": "a by-product of the check; compare 'what the first 5 messages can tell' (0.652)"},
    ]
    for r in rows:
        r["label"] = "added after the test"
    return rows


# ------------------------------------------------------------------ item 11: reproducibility

# Commits of the development repository, where the results were made (its history is available on request).
DEV_FROZEN_COMMITS = ("bf3aad0 Part 7: the scoring code, checked on the training predictions; 3065860 Part 7: every "
                      "model's predictions for the final test, checked on training; b6d971a Part 7: bar 1's "
                      "latest-message card flags at a threshold for first crossing")
DEV_RESULTS_COMMIT, DEV_TEST_LABELS_COMMIT = "2a80ce4", "d0deae4"


def reproducibility() -> list:
    test_run = FINAL("commit")
    rows = [
        {"item": "final test: command", "value": "PYTHONPATH=. .venv/bin/python -m pipeline.final_test score --frozen "
                                                 "results/pipeline-final/frozen.json --i-have-approval",
         "note": "run once, on 2 Dec 2026"},
        {"item": "final test: code commit (recorded by the run)", "value": test_run, "note": DEV},
        {"item": "final test: tree clean (recorded by the run)", "value": FINAL("tree_clean")},
        {"item": "final test: results commit", "value": DEV_RESULTS_COMMIT, "note": DEV},
        {"item": "frozen settings: commits that wrote frozen.json", "value": DEV_FROZEN_COMMITS,
         "note": f"{DEV}: scoring code and frozen settings; every model's predictions; bar 1's first-crossing "
                 "threshold"},
        {"item": "pass bars: commit", "value": BARS_COMMIT, "note": f"{DEV}; written before any test score ({PREREG})"},
        {"item": "pass bars: bar 1 clarification commit", "value": CLARIFIED_COMMIT,
         "note": f"{DEV}; before any test score ({PREREG})"},
        {"item": "test labels: commit and reader version",
         "value": f"{DEV_TEST_LABELS_COMMIT}; {TEST_LABELS.data['version']}",
         "note": f"commit in the {DEV}; re-asks: " + ", ".join(r["version"] for r in TEST_LABELS.data["borderline"]["runs"])},
        {"item": "reader model and prompt version", "value": f"{RD.DECISION_MODEL}; {TEST_LABELS.data['version']}",
         "note": "frozen wording v3 (pipeline/label_runs.py)"},
        {"item": "Opus judge model", "value": "the Opus subagent model (default effort)",
         "note": "exact model identifier recorded in the git-ignored data/pipeline/opus/*/model.json "
                 "(results/pipeline-labels/README.md)"},
        {"item": "Monte Carlo: draws per conversation", "value": FROZEN("design", "n_draws")},
        {"item": "Monte Carlo: seed", "value": FROZEN("design", "seed"),
         "note": "numpy default_rng([seed, conversation id]) per conversation (pipeline/uncertainty.py rng_for)"},
        {"item": "paired bootstrap: resamples", "value": const(1000, "pipeline/config.py", "N_BOOT"),
         "note": "the paired bootstrap of pipeline/metrics.py (bootstrap_preds), the same resamples for every model; "
                 "95% intervals from the 2.5th and 97.5th percentiles"},
        {"item": "paired bootstrap: seed", "value": const(0, "pipeline/config.py", "SEED"),
         "note": "numpy default_rng(0), resampling conversations with replacement"},
        {"item": "folds: number and seed", "value": "5 folds, seed 0 (pipeline/config.py N_FOLDS, SEED)"},
        {"item": "folds: fingerprint", "value": const("b38e3caf581ce051", "tests/test_data_labels.py",
                                                      "test_real_folds_are_pinned"),
         "note": "208 conversations per fold, 1,040 training conversations"},
        {"item": "points bound", "value": const(5, "pipeline/config.py", "BOUND"), "note": "points in [-5, 5]"},
        {"item": "feature filter", "value": const(0.01, "pipeline/config.py", "MIN_RATE"),
         "note": "features on in < 1% or > 99% of the training conversations are dropped"},
        {"item": "RiskSLIM: time limit and cores", "value": "5 minutes, one CPLEX core per solve",
         "note": "results/pipeline-concepts/README.md"},
        {"item": "RiskSLIM: code", "value": "risk-slim at b767a5e", "note": "results/pipeline-concepts/README.md"},
        {"item": "test set", "value": f"{N_TEST.value} conversations ({N_MAL.value} malicious, {N_BEN.value} benign), "
                                      "annotated_test.json, human labels (majority of 3 annotators)"},
    ]
    return rows


# ------------------------------------------------------------------ item 12: a CUSUM-style card (training only)

CUSUM_ROWS = {"card": "The card (final design)",
              "latest_message_card": "Card on the latest message only (bar 1's baseline)",
              "cusum": "CUSUM on the latest-message card's points, averaged over the card's draws",
              "cusum_yes_no": "CUSUM on the latest-message card's points, on the yes/no labels"}
TRAINING_ONLY = "exploratory, training folds only (out of fold); never scored on test"


def dilution_summary(dil: dict) -> dict:
    """The share still flagged averaged over 1-5 quiet messages, and its change from no insertion (both rounded to 5
    decimals; adding 0.0 turns a rounded -0.0 into 0.0)."""
    mean_1_5 = sum(dil[q].value for q in range(1, 6)) / 5
    return {"still_flagged_mean_1_5": derive(round(mean_1_5, 5) + 0.0, *[dil[q] for q in range(1, 6)],
                                             how="mean over 1-5 quiet messages, rounded to 5 decimals"),
            "still_flagged_change": derive(round(mean_1_5 - dil[0].value, 5) + 0.0, *[dil[q] for q in range(6)],
                                           how="mean over 1-5 quiet messages minus no insertion (0), rounded")}


def exploratory_cusum() -> tuple:
    """Item 12: the CUSUM next to the card's and the latest-message card's out-of-fold numbers. The cards' numbers
    are read from their committed results where those exist (the CUSUM run recomputed them and got them back)."""
    rows = []
    for name, label in CUSUM_ROWS.items():
        m = ("models", name)
        r = {"row": name, "model": label}
        if name == "card":
            run = ("runs", "run1_no_abstention")
            r.update(alarm="first crossing of the risk", threshold=FROZEN("threshold_end"),
                     macro_f1=P6(*run, "macro_f1"), caught_share=P6(*run, "flagged_malicious"),
                     false_alarm_share=P6(*run, "false_alarms_benign"),
                     median_messages_to_first_flag=P6(*run, "median_messages_to_first_flag"),
                     flagged_by_message_5_malicious=P6("early_catch", "card", PREFIX - 1, "flagged_malicious"),
                     flagged_by_message_5_benign=P6("early_catch", "card", PREFIX - 1, "flagged_benign"))
            dil = {q: P4("runs", "run1", "dilution", str(q)) for q in range(6)}
            r["note"] = "part 6's main number on training; dilution from part 4 (run 1 is the card)"
        elif name == "latest_message_card":
            lt = ("new_training_numbers", "latest")
            r.update(alarm="first crossing of the risk", threshold=FROZEN("models", "latest", "threshold_alarm"),
                     macro_f1=INPUTS(*lt, "macro_f1"), caught_share=INPUTS(*lt, "flagged_malicious"),
                     false_alarm_share=INPUTS(*lt, "false_alarms_benign"),
                     median_messages_to_first_flag=INPUTS(*lt, "median_messages_to_first_flag"),
                     flagged_by_message_5_malicious=CUSUM(*m, "flagged_by_message_5", "flagged_malicious"),
                     flagged_by_message_5_benign=CUSUM(*m, "flagged_by_message_5", "flagged_benign"))
            dil = {q: CUSUM(*m, "dilution", str(q)) for q in range(6)}
            r["note"] = "bar 1's threshold for first crossing (0.772)"
        else:
            r.update(alarm="first message with S >= h", k=CUSUM(*m, "k"), h=CUSUM(*m, "h"),
                     macro_f1=CUSUM(*m, "macro_f1"), caught_share=CUSUM(*m, "caught"),
                     false_alarm_share=CUSUM(*m, "false_alarms"),
                     median_messages_to_first_flag=CUSUM(*m, "median_messages_to_first_flag"),
                     flagged_by_message_5_malicious=CUSUM(*m, "flagged_by_message_5", "flagged_malicious"),
                     flagged_by_message_5_benign=CUSUM(*m, "flagged_by_message_5", "flagged_benign"))
            dil = {q: CUSUM(*m, "dilution", str(q)) for q in range(6)}
            r["note"] = ("k and h chosen on these same out-of-fold statistics (the macro F1 maximum), as the card's "
                         "threshold is")
        r.update(auroc_highest=CUSUM(*m, "auroc_highest"),
                 nested_macro_f1=CUSUM(*m, "nested", "macro_f1"), nested_caught_share=CUSUM(*m, "nested", "caught"),
                 nested_false_alarm_share=CUSUM(*m, "nested", "false_alarms"),
                 **{f"still_flagged_{q}": dil[q] for q in range(6)}, **dilution_summary(dil),
                 dilution_passes_against_the_card=("reference" if name == "card"
                                                   else CUSUM(*m, "dilution_passes_against_the_card")),
                 label=TRAINING_ONLY)
        rows.append(r)
    by_k = []
    for version in ("cusum", "cusum_yes_no"):
        chosen = CUSUM.data["choice"][version]["k"]
        for i, row in enumerate(CUSUM.data["choice"][version]["by_k"]):
            c = ("choice", version, "by_k", i)
            by_k.append({"version": version, "k": CUSUM(*c, "k"), "h": CUSUM(*c, "h"),
                         "macro_f1": CUSUM(*c, "macro_f1"), "caught_share": CUSUM(*c, "caught"),
                         "false_alarm_share": CUSUM(*c, "false_alarms"), "auroc_highest": CUSUM(*c, "auroc"),
                         **dilution_summary({q: CUSUM(*c, "dilution", str(q)) for q in range(6)}),
                         "chosen": "yes" if row["k"] == chosen else "", "label": TRAINING_ONLY})
    curve = []
    for name in CUSUM_ROWS:
        if name == "card":
            for i, _ in enumerate(P6.data["early_catch"]["card"]):
                c = ("early_catch", "card", i)
                curve.append({"series": name, "message": P6(*c, "message"),
                              "flagged_malicious": P6(*c, "flagged_malicious"),
                              "flagged_benign": P6(*c, "flagged_benign"), "label": TRAINING_ONLY})
        else:
            for i, _ in enumerate(CUSUM.data["models"][name]["curve"]):
                c = ("models", name, "curve", i)
                curve.append({"series": name, "message": CUSUM(*c, "message"),
                              "flagged_malicious": CUSUM(*c, "flagged_malicious"),
                              "flagged_benign": CUSUM(*c, "flagged_benign"), "label": TRAINING_ONLY})
    return rows, by_k, curve


# ------------------------------------------------------------------ writing

def fmt(v) -> str:
    if isinstance(v, Num):
        v = v.value
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return repr(v)
    return "" if v is None else str(v)


def to_csv(rows: list, cols: list | None = None) -> str:
    cols = cols or list(dict.fromkeys(k for r in rows for k in r))
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(cols + ["sources"])
    for r in rows:
        srcs = []
        for c in cols:
            v = r.get(c)
            if isinstance(v, Num):
                for f, cm, k in v.refs:
                    srcs.append(f"{c}={f}@{cm}:{k}")
        w.writerow([fmt(r.get(c)) for c in cols] + ["; ".join(srcs)])
    return buf.getvalue()


def provenance(tables: dict) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["table", "row", "column", "value", "source_file", "source_commit", "source_key", "derivation"])
    for name, (rows, key) in tables.items():
        for i, r in enumerate(rows):
            rid = fmt(r.get(key)) if key else str(i + 1)
            for c, v in r.items():
                if isinstance(v, Num):
                    w.writerow([name, rid, c, fmt(v), "; ".join(f for f, _, _ in v.refs),
                                "; ".join(cm for _, cm, _ in v.refs), "; ".join(k for _, _, k in v.refs), v.how])
    return buf.getvalue()


def build() -> dict:
    t1 = table1()
    lines, settings, risk_table = final_card()
    catch, cost, abl = early_catch(), costs(), ablations()
    amb, train, missed = exploratory()
    conc, added, repro, bres = concepts(), added_after_test(), reproducibility(), bars_results()
    cus, cus_k, cus_curve = exploratory_cusum()
    tables = {"table1.csv": (t1, "row"), "final_card.csv": (lines, "feature"),
              "final_card_settings.csv": (settings, "setting"), "final_card_risk_table.csv": (risk_table, None),
              "early_catch.csv": (catch, None), "costs.csv": (cost, "item"), "ablations.csv": (abl, None),
              "exploratory_ambiguity.csv": (amb, "ambiguity"), "exploratory_training_labels.csv": (train, "group"),
              "exploratory_missed.csv": (missed, "quantity"), "concepts.csv": (conc, "key"),
              "added_after_test.csv": (added, None), "reproducibility.csv": (repro, "item"),
              "bars_results.csv": (bres, "bar"), "exploratory_cusum.csv": (cus, "row"),
              "exploratory_cusum_by_k.csv": (cus_k, None), "exploratory_cusum_curve.csv": (cus_curve, None)}
    cols = {"table1.csv": TABLE1_COLS}
    files = {name: to_csv(rows, cols.get(name)) for name, (rows, _) in tables.items()}
    files["numbers.csv"] = provenance(tables)
    files["bars_d362a0a.md"] = bars_text()
    return files


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true", help="fail if any file would change")
    a = p.parse_args(argv)
    files = build()
    stale = [n for n, text in files.items() if not (OUT / n).exists() or (OUT / n).read_text() != text]
    if a.check:
        if stale:
            raise SystemExit(f"paper/data is out of date: {', '.join(stale)}")
        print(f"paper/data is up to date ({len(files)} files)")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    for n in stale:
        (OUT / n).write_text(files[n])
    print(f"wrote {len(stale)} of {len(files)} files to paper/data")


if __name__ == "__main__":
    main()
