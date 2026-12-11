"""Parts 3-6 under rules fixed before any run (Dec 1, 2026), on the training conversations.

    python -m pipeline.parts part3 [--jobs 4]   uncertainty: the design against runs 1-3, and the earlier pilots' setup
    python -m pipeline.parts part4 [--jobs 4]   memory: the carried design against runs 1-4, with the dilution test
    python -m pipeline.parts part5 [--jobs 4]   card: the prices of the constraints, the solver and readability, and a
                                                1-hour certificate check of the final card
    python -m pipeline.parts part6 [--jobs 4]   decision: the alarm rules and the unsure-set curves (reported only),
                                                the early-catch curve, and the costs in tokens and list-price dollars

Rules (fixed on Dec 1):
  parts 3, 4   a run replaces the design only if it beats it by at least RUN_MARGIN out-of-fold macro F1 at the end
               (the best qualifying run if several do); in part 4 a run also has to pass the dilution test (its share
               of malicious conversations still flagged, averaged over 1-5 inserted quiet messages, at least the
               design's). If the winner's out-of-fold Brier is higher than the design's, the part stops and asks.
               Each part's choice is the next part's design.
  part 5       prices only: the design stays.
  part 6       reported only (the author chooses).
Part 3 first replays part 1's set-B run with the fit cache: if the out-of-fold scores match part 1's exactly, the
design's cards are part 1's, and part 1 -> part 3 measures only the swap from Opus labels to the reader at
prediction time; if not, the gap (macro F1, AUROC) is the solver's own noise and is reported.
Results: results/pipeline-{uncertainty,memory,card,decision}/ (aggregates only). Caches (git-ignored):
data/pipeline/parts/<part>/ for runs, data/pipeline/fits/ for cards.
"""

import argparse
import json
import threading
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Callable

import numpy as np

from pipeline.metrics import to_jsonable
from pipeline.metrics import macro_f1
from pipeline import concepts as K
from pipeline import decision as DEC
from pipeline import evaluate as E
from pipeline import memory
from pipeline import uncertainty as U
from pipeline.config import DEFER_SHARE, N_BOOT, PIPE, PREFIX, ROOT, RUN_MARGIN, RunConfig, changes, get_run
from pipeline.data import fold_positions
from pipeline.runs import EPS, cv_run, final_card

DILUTION_KS = (1, 2, 3, 4, 5)
LONG_SOLVE_S = 3600                     # part 5's certificate check: one solve of the final card
SHARES = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40)     # part 6: band widths, by the share sent on
EXPERT_SHARES = (0.05, 0.10, 0.20, 0.30)
OPUS_PRICES = {"input": 4.00, "output": 20.00}   # $ per 1M tokens: list price of the Opus model the judge ran on
                                                  # (Anthropic's model table, cached 3 Nov 2026)
PLAN_USD_PER_PASS = 2.84    # the Nov 28 repeat test's projection of one reader pass over training
RESULT_DIRS = {"part3": "pipeline-uncertainty", "part4": "pipeline-memory", "part5": "pipeline-card",
               "part6": "pipeline-decision"}


class StopAndAsk(Exception):
    """A rule says stop and ask the author (a winning run with a worse Brier score)."""


# ---------------------------------------------------------------- the rules (fixed before any run)

def replaces_design(design_f1: float, runs_f1: dict, margin: float = RUN_MARGIN, qualifies: dict | None = None):
    """The best run that beats the design by at least the margin (and qualifies, when a test is given); None keeps
    the design. Ties: the earlier name."""
    ok = {n: f for n, f in runs_f1.items()
          if f - design_f1 >= margin - EPS and (qualifies is None or qualifies.get(n, False))}
    return min(ok, key=lambda n: (-ok[n], n)) if ok else None


def dilution_ok(run_dil: dict, design_dil: dict, ks=DILUTION_KS) -> bool:
    """Passes the dilution test: the share still flagged, averaged over 1-5 inserted quiet messages, is at least
    the design's."""
    mean = lambda d: float(np.mean([d[str(k)] if str(k) in d else d[k] for k in ks]))
    return mean(run_dil) >= mean(design_dil) - EPS


def brier_stop(winner_brier: float, design_brier: float) -> bool:
    """Stop and ask when the winning run's out-of-fold Brier score is higher (worse) than the design's."""
    return winner_brier > design_brier


# ---------------------------------------------------------------- context and helpers

@dataclass
class Ctx:
    make_bundle: Callable              # (cfg, concepts) -> evaluate.Bundle
    y: np.ndarray
    fold_of: dict
    jobs: int = 4
    cache: Path = PIPE / "parts"
    fits: Path = PIPE / "fits"
    results: Path = ROOT / "results"
    part1_cache: Path | None = PIPE / "part1"
    base: RunConfig = field(default_factory=RunConfig)      # the design entering part 3
    settings: dict | None = None       # solver -> settings (toy tests); None: each solver's own grid
    n_boot: int = N_BOOT
    budget_s: float = 3 * 3600
    certificate: bool = True           # part 5's 1-hour solve (needs RiskSLIM)
    judge: dict | None = None          # part 6: {"risk": {conv_id: risk}, "threshold": t} for full reads, and
                                       # "risk_first5", "threshold_first5" for the first-5 reads
    tokens: dict | None = None         # part 6: {"card": {conv_id: n}, "judge": {conv_id: n}}
    costs: dict | None = None          # part 6: {"card": reader_usage(...), "judge": judge_usage(...),
                                       #          "by_key": reader_usage_by_key(...)}
    log: Callable = print


def concepts_of(cfg: RunConfig) -> list:
    return K.concept_set(cfg.concept_set)


def run(ctx: Ctx, part: str, name: str, cfg: RunConfig, after=None) -> dict:
    settings = ctx.settings.get(cfg.solver) if ctx.settings else None
    return cv_run(f"{part}.{name}", concepts_of(cfg), lambda cs: ctx.make_bundle(cfg, cs), cfg, ctx.fold_of,
                  ctx.jobs, ctx.cache / part, settings, ctx.budget_s, ctx.log, fit_cache=ctx.fits, after=after)


def summary(rec: dict, design_cfg: RunConfig, cfg: RunConfig) -> dict:
    keep = ("setting", "auroc_by_setting", "threshold_end", "threshold_5", "end", "after_5", "alarm", "abstain",
            "riskslim_fits", "dilution", "wall_s")
    return {"change": {k: list(v) for k, v in changes(design_cfg, cfg).items()}, **{k: rec[k] for k in keep if k in rec}}


def bootstrap(ctx: Ctx, recs: dict, diffs) -> dict:
    models = {n: (np.array(r["oof_end"]), np.array(r["oof_end"]) >= r["threshold_end"],
                  np.array(r["oof_after_5"]), np.array(r["oof_after_5"]) >= r["threshold_5"]) for n, r in recs.items()}
    _, d = E.paired_bootstrap(np.asarray(ctx.y), models, diffs, n_boot=ctx.n_boot)
    return d


def write(ctx: Ctx, part: str, report: dict) -> dict:
    out = ctx.results / RESULT_DIRS[part]
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(to_jsonable({"date": date.today().isoformat(),
                                                              "split": "training conversations only (shared 5-fold split)",
                                                              **report}), indent=1) + "\n")
    return report


def carried(ctx: Ctx, part: str) -> RunConfig:
    """The design after a finished part (its chosen run), as written in its metrics.json."""
    path = ctx.results / RESULT_DIRS[part] / "metrics.json"
    if not path.exists():
        raise SystemExit(f"{part} has no results yet ({path}); run it first")
    rep = json.loads(path.read_text())
    if rep.get("stopped"):
        raise SystemExit(f"{part} stopped and asked; it needs the author's decision first")
    return RunConfig(**rep["design_after"])


def decide(ctx, part, recs, names, candidates, qualifies=None) -> dict:
    f1 = {n: recs[n]["end"]["macro_f1"] for n in recs}
    winner = replaces_design(f1["design"], {n: f1[n] for n in candidates}, qualifies=qualifies)
    stop = winner is not None and brier_stop(recs[winner]["end"]["brier"], recs["design"]["end"]["brier"])
    return {"design_macro_f1": f1["design"], "gains": {n: f1[n] - f1["design"] for n in candidates},
            "qualifies": qualifies, "winner": winner, "brier_stop": stop,
            "brier": {"design": recs["design"]["end"]["brier"], "winner": recs[winner]["end"]["brier"] if winner else None}}


# ---------------------------------------------------------------- part 3

def replay_part1(ctx: Ctx) -> dict | None:
    """Part 1's set-B run again, with the fit cache: these cards predicting from the Opus labels must give part 1's
    out-of-fold scores exactly; if not, the gap is the time-limited solver's own noise."""
    path = None if ctx.part1_cache is None else ctx.part1_cache / "cv_B.json"
    if path is None or not path.exists():
        return None
    p1 = json.loads(path.read_text())
    rep = run(ctx, "part3", "replay_part1_B", get_run("p1_opus"))
    a, b = np.array(p1["oof_end"]), np.array(rep["oof_end"])
    return {"oof_end_identical": bool(np.array_equal(a, b)),
            "oof_after_5_identical": bool(np.array_equal(np.array(p1["oof_after_5"]), np.array(rep["oof_after_5"]))),
            "conversations_differing": int((a != b).sum()), "max_abs_oof_difference": float(np.abs(a - b).max()),
            "macro_f1": {"part1": p1["end"]["macro_f1"], "replay": rep["end"]["macro_f1"],
                         "difference": rep["end"]["macro_f1"] - p1["end"]["macro_f1"]},
            "auroc": {"part1": p1["end"]["auroc"], "replay": rep["end"]["auroc"],
                      "difference": rep["end"]["auroc"] - p1["end"]["auroc"]},
            "size": {"part1": p1["setting"], "replay": rep["setting"]}}


def part3(ctx: Ctx) -> dict:
    replay = replay_part1(ctx)
    design = ctx.base
    names = {"design": design, "run1": get_run("p3_run1", design), "run2": get_run("p3_run2", design),
             "run3": get_run("p3_run3", design), "pilot_ref": get_run("p3_pilot_ref", design)}
    recs = {n: run(ctx, "part3", n, c) for n, c in names.items()}
    dec = decide(ctx, "part3", recs, names, ("run1", "run2", "run3"))
    chosen = names[dec["winner"]] if dec["winner"] and not dec["brier_stop"] else design
    report = {"replay_part1": replay, "runs": {n: summary(recs[n], design, c) for n, c in names.items()},
              "decision": dec, "stopped": dec["brier_stop"], "design_after": None if dec["brier_stop"] else asdict(chosen),
              "bootstrap": bootstrap(ctx, recs, [(n, "design") for n in ("run1", "run2", "run3", "pilot_ref")])}
    write(ctx, "part3", report)
    if dec["brier_stop"]:
        raise StopAndAsk(f"part 3: {dec['winner']} wins on macro F1 but its Brier is worse than the design's")
    ctx.log(f"part 3 decided: {dec['winner'] or 'the design stays'}")
    return report


# ---------------------------------------------------------------- part 4

def part4(ctx: Ctx) -> dict:
    design = carried(ctx, "part3")
    names = {"design": design, **{f"run{i}": get_run(f"p4_run{i}", design) for i in (1, 2, 3, 4)}}

    def dilution_after(cfg):
        return lambda res, bundle: {"dilution": E.dilution(bundle, cfg, ctx.fold_of, res, ks=DILUTION_KS)}

    recs = {n: run(ctx, "part4", n, c, after=dilution_after(c)) for n, c in names.items()}
    cands = tuple(n for n in names if n != "design")
    qualifies = {n: dilution_ok(recs[n]["dilution"], recs["design"]["dilution"]) for n in cands}
    dec = decide(ctx, "part4", recs, names, cands, qualifies)
    chosen = names[dec["winner"]] if dec["winner"] and not dec["brier_stop"] else design
    report = {"runs": {n: summary(recs[n], design, c) for n, c in names.items()}, "decision": dec,
              "stopped": dec["brier_stop"], "design_after": None if dec["brier_stop"] else asdict(chosen),
              "bootstrap": bootstrap(ctx, recs, [(n, "design") for n in cands])}
    write(ctx, "part4", report)
    if dec["brier_stop"]:
        raise StopAndAsk(f"part 4: {dec['winner']} wins on macro F1 but its Brier is worse than the design's")
    ctx.log(f"part 4 decided: {dec['winner'] or 'the design stays'}")
    return report


# ---------------------------------------------------------------- part 5

def long_solve(ctx: Ctx, design: RunConfig, size, out: dict):
    """The final card on all training conversations at the design's size, with a 1-hour RiskSLIM limit (cached)."""
    b = ctx.make_bundle(design, concepts_of(design))
    y = np.asarray(b.y)
    X_all, info_all = E.end_table(E.train_flags(b, design), b.is_sender, b.concepts)
    sel = E.fold_features(X_all, info_all, y, np.arange(len(y)), design)
    info = [info_all[j] for j in sel]
    t0 = time.time()
    model = E.cached_fit(ctx.fits, X_all[:, sel], y, info, design, size, b.concepts, time_limit=LONG_SOLVE_S)
    card, concept_of = model["card"], {i.name: i.concept for i in info}
    out.update({"size": size, "time_limit_s": LONG_SOLVE_S, "wall_s": round(time.time() - t0, 1),
                "intercept": float(card.intercept), "multiplier": float(card.multiplier),
                "certificate": model["certificate"],
                "points": [{"feature": f, "concept": concept_of.get(f), "points": int(round(float(p)))}
                           for f, p in zip(card.features, card.points) if p != 0]})


def part5(ctx: Ctx) -> dict:
    design = carried(ctx, "part4")
    names = {"design": design, "run1": get_run("p5_run1", design), "run2": get_run("p5_run2", design),
             "run3": get_run("p5_run3", design), "lr": get_run("p5_ref_lr", design),
             "rounded_lr": get_run("p5_ref_rounded_lr", design)}
    recs = {"design": run(ctx, "part5", "design", design)}
    long, thread = {}, None
    if ctx.certificate:                 # one core for the long solve; the other runs share the rest
        thread = threading.Thread(target=long_solve, args=(ctx, design, recs["design"]["setting"], long), daemon=True)
        thread.start()
        ctx = replace(ctx, jobs=max(1, ctx.jobs - 1))
    for n, c in names.items():
        if n != "design":
            recs[n] = run(ctx, "part5", n, c)
    five = final_card("design", concepts_of(design), recs["design"]["setting"],
                      lambda cs: ctx.make_bundle(design, cs), design, ctx.cache / "part5", ctx.log, fit_cache=ctx.fits)
    certificate = None
    if thread is not None:
        thread.join()
        same = ({(r["feature"], r["points"]) for r in long["points"]} == {(r["feature"], r["points"]) for r in five["points"]}
                and long["intercept"] == five["intercept"])
        certificate = {"five_minutes": five, "one_hour": long, "card_changes": not same,
                       "gap_five_minutes": (five["certificate"] or {}).get("gap"),
                       "gap_one_hour": (long["certificate"] or {}).get("gap")}
    diffs = [("run1", "design"), ("run2", "design"), ("run3", "run1"), ("lr", "design"), ("rounded_lr", "design")]
    report = {"runs": {n: summary(recs[n], design, c) for n, c in names.items()},
              "prices": {f"{a} - {b}": {m: recs[a]["end"][m] - recs[b]["end"][m] for m in ("macro_f1", "auroc", "brier")}
                         for a, b in diffs},
              "decision": "prices only: the design stays", "stopped": False, "design_after": asdict(design),
              "final_card": five, "certificate_check": certificate, "bootstrap": bootstrap(ctx, recs, diffs)}
    write(ctx, "part5", report)
    cards = {"design_5min": five, **({"design_1h": long} if certificate else {})}
    for name, card in cards.items():
        lines = ["feature,concept,points"] + [f"{r['feature']},{r['concept'] or ''},{r['points']}" for r in card["points"]]
        (ctx.results / RESULT_DIRS["part5"] / f"points_{name}.csv").write_text("\n".join(lines) + "\n")
    ctx.log("part 5 done: prices reported, the design stays")
    return report


# ---------------------------------------------------------------- part 6

def first_flags(running, t, rule):
    return np.array([DEC.first_flag(r, t, rule) for r in running])


def rule_metrics(y, flag_at) -> dict:
    pred = flag_at >= 0
    mal = (y == 1) & pred
    return {"macro_f1": float(macro_f1(y, pred)), "accuracy": float((pred == y).mean()),
            "flagged_malicious": float(pred[y == 1].mean()), "false_alarms_benign": float(pred[y == 0].mean()),
            "median_messages_to_first_flag": float(np.median(flag_at[mal] + 1)) if mal.any() else None}


def early_catch(y, flag_at, ks) -> list:
    """For each message number k, the share of malicious and of benign conversations flagged by message k: the first
    flag at or before message min(k, n), both parties' messages counted."""
    y, f = np.asarray(y), np.asarray(flag_at)
    by = lambda k: (f >= 0) & (f < k)
    return [{"message": int(k), "flagged_malicious": float(by(k)[y == 1].mean()),
             "flagged_benign": float(by(k)[y == 0].mean())} for k in ks]


def judge_points(y, ids, judge: dict) -> dict:
    """The judge's two reads as points next to the early-catch curve, each scored by its cut on risk."""
    y, out = np.asarray(y), {}
    for read, risk, cut, after in (("first5", "risk_first5", "threshold_first5", 5), ("full", "risk", "threshold", "end")):
        if risk in judge:
            p = np.array([judge[risk][c] >= judge[cut] for c in ids])
            out[read] = {"after": after, "cut": judge[cut], "flagged_malicious": float(p[y == 1].mean()),
                         "flagged_benign": float(p[y == 0].mean())}
    return out


def usd(tokens_in, tokens_out, prices: dict) -> np.ndarray:
    """List-price dollars for input and output tokens, at prices in $ per 1M tokens."""
    return (np.asarray(tokens_in, float) * prices["input"] + np.asarray(tokens_out, float) * prices["output"]) / 1e6


def cost_section(ids, reader: dict, judge: dict) -> dict:
    """Per-conversation means over the conversations given: the card's reader from its own usage counts (priced with
    reader.cost when they were read, see reader_usage), and the judge's full read and running judge as ESTIMATES
    (judge_usage) at OPUS_PRICES."""
    from pipeline import reader as RD

    r = lambda k: np.array([reader[c][k] for c in ids], float)
    j = lambda k: np.array([judge[c][k] for c in ids], float)
    calls = lambda p: {"calls": float(r(f"{p}_calls").mean()), "tokens": float(r(f"{p}_tokens").mean()),
                       "usd": float(r(f"{p}_usd").mean()), "usd_total": float(r(f"{p}_usd").sum())}
    reads = lambda p: {"reads": float(j(f"{p}_reads").mean()), "input_tokens": float(j(f"{p}_input").mean()),
                       "output_tokens": float(j(f"{p}_output").mean()),
                       "tokens": float((j(f"{p}_input") + j(f"{p}_output")).mean()),
                       "usd": float(usd(j(f"{p}_input"), j(f"{p}_output"), OPUS_PRICES).mean()), "estimate": True}
    return {"per": "conversation (mean over the training conversations)",
            "prices_usd_per_million_tokens": {"reader": RD.PRICES[RD.DECISION_MODEL], "judge": OPUS_PRICES},
            "reader": {"frozen_pass": {**calls("pass"), "questions": float(r("pass_questions").mean())},
                       "borderline_reasks": calls("reask"),
                       "tokens": float((r("pass_tokens") + r("reask_tokens")).mean()),
                       "usd": float((r("pass_usd") + r("reask_usd")).mean()),
                       "plan_usd_per_conversation": PLAN_USD_PER_PASS / len(ids),
                       "note": "the decision model's own usage counts. One call per message asks one question per "
                               "concept of the message's role, and the API counts the framing and the message once "
                               "per question; a borderline answer is asked again once per rewording"},
            "judge_full_read": reads("full"),
            "judge_running": reads("running"),
            "judge_note": "ESTIMATES: each batch's transcript tokens split over its reads by words, plus the batch's "
                          "output per read, leaving out the fixed subagent context and any prompt caching. The running "
                          "judge reads the conversation so far again after every message."}


def at_false_alarms(y, score, max_fa: float) -> dict:
    """The cut on a score (flag when score >= cut) that catches the most malicious conversations while flagging at
    most max_fa of the benign ones; ties go to the higher cut, and a cut of None flags nothing. A coarse score can't
    hit max_fa exactly, so the next cut down (past max_fa) is reported too (None if every cut stays within it)."""
    y, s = np.asarray(y), np.asarray(score, float)
    best, beyond = {"cut": None, "caught": 0.0, "false_alarms": 0.0}, None
    for cut in np.unique(s)[::-1]:              # from the highest cut down, catches and false alarms only grow
        fa, caught = float((s[y == 0] >= cut).mean()), float((s[y == 1] >= cut).mean())
        if fa > max_fa + EPS:
            beyond = {"cut": float(cut), "caught": caught, "false_alarms": fa}
            break
        if caught > best["caught"]:
            best = {"cut": float(cut), "caught": caught, "false_alarms": fa}
    return {**best, "next_cut_down": beyond}    # the first cut past max_fa: what one more step of the score gives


def judge_matched(y, ids, judge: dict, card_rows: list) -> dict:
    """The judge's catch rate at the card's false-alarm rate, moving its cut on the training reads: its first-5 read
    against the card at message 5, its full read against the card at the end."""
    at = {r["message"]: r for r in card_rows}
    out = {}
    for read, risk, row in (("first5", "risk_first5", at[PREFIX]), ("full", "risk", card_rows[-1])):
        if risk in judge:
            out[read] = {"card": {"caught": row["flagged_malicious"], "false_alarms": row["flagged_benign"]},
                         "judge": at_false_alarms(y, [judge[risk][c] for c in ids], row["flagged_benign"])}
    return out


def card_concepts(ctx: "Ctx", bundle) -> list:
    """The asked concepts the final card reads: part 5's card, its features mapped with memory.concepts_of."""
    card = json.loads((ctx.results / RESULT_DIRS["part5"] / "metrics.json").read_text())["final_card"]
    _, info = memory.features(np.round(bundle.P[0]).astype(int), bundle.is_sender[0], bundle.concepts)
    by_name = {f.name: f for f in info}
    used = [p["feature"] for p in card["points"] if p["points"] != 0]
    return sorted(set().union(*(memory.concepts_of(by_name[n], bundle.concepts) for n in used)))


def deployed_reader(by_key, keys, ids, flag_at, n_messages, concepts) -> dict:
    """The card's reader as deployed, asking only the card's concepts: their share of the measured calls (by_key),
    for every message, and stopping after the message where the alarm first fires (out of fold; a conversation
    never flagged is read to the end)."""
    stop = dict(zip(ids, [int(f) if f >= 0 else np.inf for f in flag_at]))
    d = by_key[by_key.key.isin(keys) & by_key.conv_id.isin(ids)]
    until = d[d.idx <= d.conv_id.map(stop)]
    total = lambda frame, col: frame.groupby("conv_id")[col].sum().reindex(ids, fill_value=0.0)
    read = np.array([min(stop[c] + 1, n) for c, n in zip(ids, n_messages)], float)
    per_role = {role: len([c for c in K.asked(concepts, role) if c.key in keys]) for role in ("sender", "recipient")}
    return {"concepts": list(keys), "questions_per_message": per_role,
            "every_message": {"messages": float(np.mean(n_messages)), "tokens": float(total(d, "tokens").mean()),
                              "usd": float(total(d, "usd").mean())},
            "until_first_alarm": {"messages": float(read.mean()), "tokens": float(total(until, "tokens").mean()),
                                  "usd": float(total(until, "usd").mean())},
            "share_of_measured_tokens": float(d.tokens.sum() / by_key[by_key.conv_id.isin(ids)].tokens.sum()),
            "note": "measured usage split by an estimate: each call's tokens and dollars are split over the questions "
                    "it asked in proportion to the reader's own per-question estimate (the framing and the message "
                    "once per question, plus the question). A reader asking only these questions was not run."}


def part6(ctx: Ctx) -> dict:
    design = carried(ctx, "part5")
    # the bundle always carries the Opus labels: the pretend expert confirms concepts against them, whatever the card
    # learns from (cv picks the training labels from the config, so the cards are the design's)
    bundle = ctx.make_bundle(replace(design, train_labels="opus"), concepts_of(design))
    settings = ctx.settings.get(design.solver) if ctx.settings else None
    res = E.cv(bundle, design, ctx.fold_of, settings=settings, jobs=ctx.jobs, fit_cache=ctx.fits)
    y, t = np.asarray(ctx.y), res["threshold_end"]
    running, r_star = res["oof"]["running"], np.asarray(res["oof"]["r_star"])
    flags = {rule: first_flags(running, t, rule) for rule in ("first_crossing", "two_in_a_row")}
    pred = flags["first_crossing"] >= 0
    widths = {s: (0.0 if s == 0 else DEC.band_for_share(r_star, t, s)) for s in SHARES}
    w10 = widths[DEFER_SHARE]
    deferred10 = DEC.unsure(r_star, t, w10)
    runs = {"design": {**rule_metrics(y, flags["first_crossing"]), "deferred_share": float(deferred10.mean()),
                       "macro_f1_kept": float(macro_f1(y[~deferred10], pred[~deferred10]))},
            "run1_no_abstention": rule_metrics(y, flags["first_crossing"]),
            "run2_two_in_a_row": rule_metrics(y, flags["two_in_a_row"])}
    review = DEC.review_curve(y, pred, r_star, t, list(widths.values()))

    fold_of_pos = {i: f for f, (_, te) in enumerate(fold_positions(bundle.conv_ids, ctx.fold_of)) for i in te}
    def r_star_of(i):
        risk_of = E.risk_function(res["models"][fold_of_pos[i]])
        return lambda P: float(U.propagate(P, bundle.is_sender[i], bundle.concepts, risk_of, design.n_draws,
                                           U.rng_for(int(bundle.conv_ids[i]), design.seed))[0].max())
    expert = []
    for s in EXPERT_SHARES:
        w = widths[s]
        unsure = np.flatnonzero(DEC.unsure(r_star, t, w))
        decided, steps = pred.copy(), []
        still = np.zeros(len(y), bool)
        for i in unsure:
            out = DEC.pretend_expert(bundle.P[i], bundle.T[i], r_star_of(i), t, w)
            steps.append(len(out["steps"]))
            if out["resolved"]:
                decided[i] = out["risk"] >= t
            else:
                still[i] = True
        expert.append({"share_unsure": float(len(unsure) / len(y)), "width": w,
                       "resolved_share_of_unsure": float(1 - still[unsure].mean()) if len(unsure) else None,
                       "still_deferred_share": float(still.mean()), "mean_concepts_confirmed": float(np.mean(steps)) if steps else 0.0,
                       "macro_f1_decided": float(macro_f1(y[~still], decided[~still]))})

    ids = [int(c) for c in bundle.conv_ids]
    cascade = None
    if ctx.judge is not None and ctx.tokens is not None:
        judge_pred = np.array([ctx.judge["risk"][c] >= ctx.judge["threshold"] for c in ids])
        card_tok = np.array([ctx.tokens["card"][c] for c in ids], float)
        judge_tok = np.array([ctx.tokens["judge"][c] for c in ids], float)
        if ctx.costs is not None:       # dollars: the card's reader for everyone, the judge's full read when deferred
            card_usd = np.array([ctx.costs["card"][c]["pass_usd"] + ctx.costs["card"][c]["reask_usd"] for c in ids])
            judge_usd = usd([ctx.costs["judge"][c]["full_input"] for c in ids],
                            [ctx.costs["judge"][c]["full_output"] for c in ids], OPUS_PRICES)
        curve = []
        for s, w in widths.items():
            deferred = DEC.unsure(r_star, t, w)
            curve.append({"share": s, **DEC.cascade(y, pred, judge_pred, deferred, card_tok, judge_tok)})
            if ctx.costs is not None:
                curve[-1]["usd_per_conversation"] = float(np.mean(card_usd + np.where(deferred, judge_usd, 0.0)))
        cascade = {"judge_alone": {"macro_f1": float(macro_f1(y, judge_pred)), "accuracy": float((judge_pred == y).mean())},
                   "token_note": "card tokens: the decision model's own usage; judge tokens are ESTIMATES (each batch's "
                                 "transcript tokens split by words, plus its output per read)",
                   "curve": curve}
        if ctx.costs is not None:
            cascade["usd_note"] = "list prices; the judge's dollars are ESTIMATES (see costs)"
    catch = {"note": "out of fold: the share flagged by message k, the first crossing of the end threshold at or "
                     "before message min(k, n); the judge's reads are scored by their cuts on risk",
             "card": early_catch(y, flags["first_crossing"], range(1, max(len(s) for s in bundle.is_sender) + 1)),
             "judge": judge_points(y, ids, ctx.judge) if ctx.judge is not None else None}
    if ctx.judge is not None:
        catch["judge_at_card_false_alarms"] = judge_matched(y, ids, ctx.judge, catch["card"])
        catch["judge_at_card_false_alarms_note"] = ("the judge's cuts are moved on the same training reads they are "
                                                    "scored on, while the card's numbers are out of fold")
    costs = cost_section(ids, ctx.costs["card"], ctx.costs["judge"]) if ctx.costs is not None else None
    if ctx.costs is not None and ctx.costs.get("by_key") is not None:
        costs["reader_deployed"] = deployed_reader(ctx.costs["by_key"], card_concepts(ctx, bundle), ids,
                                                   flags["first_crossing"], [len(s) for s in bundle.is_sender],
                                                   bundle.concepts)
    report = {"design": asdict(design), "threshold_end": t, "headline_band": {"share": DEFER_SHARE, "width": w10},
              "runs": runs, "review_curve": [{"share": s, **r} for s, r in zip(widths, review)],
              "pretend_expert": expert, "cascade": cascade, "early_catch": catch, "costs": costs,
              "decision": "reported only: the author chooses", "stopped": False, "design_after": asdict(design)}
    write(ctx, "part6", report)
    ctx.log("part 6 done: runs and curves reported")
    return report


# ---------------------------------------------------------------- real data

def reader_usage(conv_ids) -> dict:
    """The decision model's usage per conversation, from its own usage counts in the caches (no call): calls, input +
    output tokens and list-price dollars (reader.cost at reader.PRICES) for the frozen wording's pass (one call per
    message; "questions" counts the questions those calls asked) and for the borderline re-asks (one call per message
    and rewording, asking that message's borderline concepts)."""
    from pipeline import label_runs as R
    from pipeline import reader as RD

    frozen = R.decision_reader(R.FROZEN, "decision_train.jsonl").version
    reworded = {r.version for r in R.reworded_readers()}
    out = {int(c): {f"{p}_{k}": 0 for p in ("pass", "reask") for k in ("calls", "tokens", "usd")} | {"pass_questions": 0}
           for c in conv_ids}
    for f in ("decision_dev20.jsonl", "decision_train.jsonl", "decision_reworded.jsonl"):
        for line in (R.API_DIR / f).read_text().splitlines():
            rec = json.loads(line)
            v, c = rec.get("prompt_version"), int(rec["conv_id"])
            if c not in out or (v != frozen and v not in reworded):
                continue
            p, o = ("pass" if v == frozen else "reask"), out[c]
            us = [rec["usage"]["first"], rec["usage"]["reask"]] if "first" in rec["usage"] else [rec["usage"]]
            o[f"{p}_calls"] += 1
            o[f"{p}_tokens"] += sum(u.get("input_tokens", 0) + u.get("output_tokens", 0) for u in us)
            o[f"{p}_usd"] += sum(RD.cost(u, rec.get("model", RD.DECISION_MODEL)) for u in us)
            if p == "pass":
                o["pass_questions"] += len(rec["answer"])
    return out


def reader_usage_by_key(msgs):
    """The decision model's measured usage split by the concept asked, from its caches (no call): one row per
    (conversation, message, key, source) with tokens and list-price dollars. A call's usage covers every question it
    asked, so each call's tokens and dollars are split over its questions in proportion to the reader's own
    per-question estimate (reader.DecisionReader.estimate): the framing and the message, counted once per question,
    plus the question in that call's wording (the frozen one, or a rewording for the borderline re-asks)."""
    import pandas as pd

    from pipeline import label_runs as R
    from pipeline import reader as RD

    readers = [R.decision_reader(R.FROZEN, "decision_train.jsonl"), *R.reworded_readers()]
    frozen = readers[0].version
    q_tokens = {r.version: {c.key: RD.estimate_tokens(RD.question_text(c)) for c in r.concepts} for r in readers}
    text = {(int(c), int(i)): t for c, i, t in msgs[["conv_id", "idx", "text"]].itertuples(index=False)}
    framing = RD.estimate_tokens(RD.FRAMING)
    rows = []
    for f in ("decision_dev20.jsonl", "decision_train.jsonl", "decision_reworded.jsonl"):
        for line in (R.API_DIR / f).read_text().splitlines():
            rec = json.loads(line)
            v = rec.get("prompt_version")
            if v not in q_tokens:
                continue
            c, i = int(rec["conv_id"]), int(rec["idx"])
            us = [rec["usage"]["first"], rec["usage"]["reask"]] if "first" in rec["usage"] else [rec["usage"]]
            tokens = sum(u.get("input_tokens", 0) + u.get("output_tokens", 0) for u in us)
            dollars = sum(RD.cost(u, rec.get("model", RD.DECISION_MODEL)) for u in us)
            keys = list(rec["answer"])
            w = np.array([framing + RD.estimate_tokens(text[(c, i)]) + q_tokens[v][k] for k in keys], float)
            src = "pass" if v == frozen else "reask"
            rows += [(c, i, k, src, tokens * s, dollars * s) for k, s in zip(keys, w / w.sum())]
    return pd.DataFrame(rows, columns=["conv_id", "idx", "key", "source", "tokens", "usd"])


def judge_usage(msgs) -> dict:
    """ESTIMATED judge usage per conversation (no call), for its full read and for a running judge that reads the
    conversation so far again after every message. Each batch's transcript tokens (its final context minus the fixed
    context and the output) are split over its reads by words, and each read gets the batch's output per read. The
    running judge pays for every prefix of the conversation at its full read's batch rate, with one output per
    message; the fixed subagent context and any prompt caching are left out."""
    from pipeline import judge as J

    d = J.run_dir("train")
    key = json.loads((d / "key.json").read_text())
    usage = {u["batch"]: u for u in map(json.loads, (d / "usage.jsonl").read_text().splitlines())}
    words = J.make_reads(sorted({v["conv_id"] for v in key.values()}), msgs).set_index(["conv_id", "read"]).words
    out = {}
    for bpath in sorted((d / "batches").glob("batch_*.json")):
        ids, u = json.loads(bpath.read_text()), usage[bpath.stem]
        transcript = u["total_tokens"] - u["first_turn_context"] - u["output_tokens"]
        w = {j: int(words.loc[(key[j]["conv_id"], key[j]["read"])]) for j in ids}
        total_w, per_read = sum(w.values()), u["output_tokens"] / len(ids)
        for j in ids:
            if key[j]["read"] == "full":
                c = int(key[j]["conv_id"])
                prefix = np.cumsum(J.shown(msgs, c, "full").text.str.split().str.len().to_numpy())
                assert prefix[-1] == w[j], f"conversation {c}: the prefixes' words do not end at the full read's"
                out[c] = {"full_reads": 1, "full_input": transcript * w[j] / total_w, "full_output": per_read,
                          "running_reads": len(prefix), "running_input": transcript * float(prefix.sum()) / total_w,
                          "running_output": per_read * len(prefix)}
    return out


def judge_tokens(msgs) -> dict:
    """ESTIMATED judge tokens per conversation for its full read (judge_usage)."""
    return {c: u["full_input"] + u["full_output"] for c, u in judge_usage(msgs).items()}


def real_ctx(jobs: int) -> Ctx:
    import pandas as pd

    from pipeline import judge as J
    from pipeline.data import folds, load_train
    from pipeline.run_cv import bundle_for

    conv, msgs = load_train()
    reads = pd.read_parquet(J.run_dir("train") / "reads.parquet")
    risk = {read: {int(c): float(v) for c, v in g.set_index("conv_id").risk.items()} for read, g in reads.groupby("read")}
    judge = None
    try:                                # the cuts on the judge's risk, from `python -m pipeline.judge report --write`
        cut = json.loads((ROOT / "results" / "pipeline-labels" / "judge_run.json").read_text())["thresholds"]
        judge = {"risk": risk["full"], "threshold": float(cut["full"]["threshold"]),
                 "risk_first5": risk["first5"], "threshold_first5": float(cut["first5"]["threshold"])}
    except (KeyError, FileNotFoundError):
        pass                            # part 6 needs the judge report first
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)
    card, judge_use, by_key = reader_usage(conv.conv_id), judge_usage(msgs), reader_usage_by_key(msgs)
    split = by_key.groupby("conv_id").tokens.sum()
    whole = {c: u["pass_tokens"] + u["reask_tokens"] for c, u in card.items()}
    if not np.allclose([split.get(c, 0.0) for c in whole], list(whole.values())):
        raise RuntimeError("the per-key split does not add up to the measured tokens")
    return Ctx(make_bundle=lambda cfg, concepts: bundle_for(cfg, conv, msgs, concepts), y=conv.label.to_numpy(),
               fold_of=folds(conv), jobs=jobs, judge=judge, log=log,
               tokens={"card": {c: u["pass_tokens"] + u["reask_tokens"] for c, u in card.items()},
                       "judge": {c: u["full_input"] + u["full_output"] for c, u in judge_use.items()}},
               costs={"card": card, "judge": judge_use, "by_key": by_key})


def main(argv=None):
    ap = argparse.ArgumentParser(description="Parts 3-6 under rules fixed before any run.")
    ap.add_argument("part", choices=["part3", "part4", "part5", "part6"])
    ap.add_argument("--jobs", type=int, default=4, help="RiskSLIM solves side by side (one core each)")
    a = ap.parse_args(argv)
    ctx = real_ctx(a.jobs)
    if a.part == "part6" and ctx.judge is None:
        raise SystemExit("part 6 needs the judge's thresholds: python -m pipeline.judge report --write")
    from pipeline.runs import Stop
    try:
        {"part3": part3, "part4": part4, "part5": part5, "part6": part6}[a.part](ctx)
    except StopAndAsk as e:
        raise SystemExit(f"stop and ask: {e}")
    except Stop as e:
        raise SystemExit(f"stopped: {e}")


if __name__ == "__main__":
    main()
