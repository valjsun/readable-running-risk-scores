"""Part 2's agreement numbers, recomputed from the label tables and caches on disk (no API calls).

    python -m pipeline.agreement           compare with results/pipeline-labels/; exit 1 if anything differs
    python -m pipeline.agreement --write   write the numbers into results/pipeline-labels/

The numbers it owns (file: keys); every other key of the first three files is left as it is:
  labelling.json         decision.dev20_wording_check, decision.unchanged_questions_identical_across_calls,
                         decision.repeat_test, agreement (check-20 against the human labels; the GPT-6.2 sample)
  opus_setup.json        the setup tests' agreement with the dev-20 pilot, with each other and with the human labels
  opus_run.json          agreement, opus_vs_decision_per_concept, per_batch_check
  reader_agreement.json  all of it (its date is kept): Brier; Qwen and the keywords against Opus; the family check;
                         the vague split, weighted (the one used) and unweighted (a check)

Conventions, as in label_runs.agreement: a label is yes when p > 0.5 (a missing p counts as 0.5, so no); kappa is
None only when both sides are constant; Brier compares a reader's p with the reference's 0/1, so for a yes/no reader
it is the share of disagreements; weighted kappa uses the GPT-6.2 sample's weights (stratum size / sampled), and
the concrete/vague split (plan part 3) is weighted Sol-vs-Opus kappa >= KAPPA_CONCRETE.
Not here: run measurements (tokens, minutes, spend, validity counts) and the judge's numbers.
"""

import argparse
import json
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from pipeline import label_runs as R
from pipeline import labels as L
from pipeline import reader as RD
from pipeline.config import KAPPA_CONCRETE, LABELS_DIR, PIPE

RESULTS = Path(__file__).resolve().parents[1] / "results" / "pipeline-labels"
KEY = ["conv_id", "idx", "concept"]
FULLY_OWNED = {"reader_agreement.json"}
BASH_BATCHES = ("batch_001", "batch_008")      # the two main-run batches that wrote through Bash (results README)
TABLES = ("opus", "decision", "qwen", "keywords", "gpt62_sample", "human_check20", "human_dev20", "opus_dev20",
          "opus_dev20_b100", "opus_dev20_b100_medium", "opus_dev20_b100_medium_rerun", "opus_dev20_b200_medium")
INPUTS = ([LABELS_DIR / f"{t}.parquet" for t in TABLES]
          + [PIPE / "gpt62_sample.parquet", PIPE / "api" / "decision.jsonl", PIPE / "api" / "decision_dev20.jsonl",
             PIPE / "opus" / "main" / "key.json"])


# ---------------------------------------------------------------- comparisons

def kappa(a, b, w=None):
    """Cohen's kappa of two 0/1 arrays (weighted when w is given), rounded to 3; None when both are constant."""
    a, b = np.asarray(a), np.asarray(b)
    if len(set(a.tolist())) < 2 and len(set(b.tolist())) < 2:
        return None
    try:
        return round(float(cohen_kappa_score(a, b, sample_weight=w)), 3) + 0.0
    except ValueError:
        return None


def compare(pred: pd.DataFrame, ref: pd.DataFrame, weights: pd.DataFrame | None = None) -> dict:
    """Per concept: n, yes, yes_ref, agree, kappa and brier (label_runs.agreement's fields), yes_where_ref_no, and
    with the sample's weights kappa_weighted."""
    m = pred.merge(ref, on=KEY, suffixes=("", "_ref"))
    if weights is not None:
        m = m.merge(weights, on=["conv_id", "idx"])
    out = {}
    for c, g in m.groupby("concept"):
        p = g.p.fillna(0.5).to_numpy(float)
        a, b = (p > 0.5).astype(int), (g.p_ref.fillna(0.5).to_numpy(float) > 0.5).astype(int)
        out[c] = {"n": len(g), "yes": int(a.sum()), "yes_ref": int(b.sum()), "agree": round(float((a == b).mean()), 3),
                  "kappa": kappa(a, b), "brier": round(float(np.mean((p - b) ** 2)), 4),
                  "yes_where_ref_no": int(((a == 1) & (b == 0)).sum())}
        if weights is not None:
            out[c]["kappa_weighted"] = kappa(a, b, g.weight.to_numpy())
    return out


def pick(res: dict, *fields) -> dict:
    return {c: {f: v[f] for f in fields} for c, v in res.items()}


def summary(res: dict, key: str = "kappa") -> dict:
    ks = {c: v[key] for c, v in res.items() if v.get(key) is not None}
    return {"median": round(float(np.median(list(ks.values()))), 3) if ks else None,
            "below_0.4": sorted(c for c, k in ks.items() if k < 0.4),
            "0.4_to_0.6": sorted(c for c, k in ks.items() if 0.4 <= k < 0.6)}


def pooled(pred: pd.DataFrame, ref: pd.DataFrame, res: dict, concepts=None) -> dict:
    """Brier and disagreement over every label of the given concepts; median kappa over those concepts."""
    m = pred.merge(ref, on=KEY, suffixes=("", "_ref"))
    if concepts is not None:
        m = m[m.concept.isin(concepts)]
    p = m.p.fillna(0.5).to_numpy(float)
    b = (m.p_ref.fillna(0.5).to_numpy(float) > 0.5).astype(int)
    ks = [v["kappa"] for c, v in res.items() if (concepts is None or c in concepts) and v["kappa"] is not None]
    return {"concepts": int(m.concept.nunique()), "labels": len(m), "brier": round(float(np.mean((p - b) ** 2)), 4),
            "disagreement": round(float(np.mean((p > 0.5).astype(int) != b)), 4),
            "median_kappa": round(float(np.median(ks)), 3) if ks else None}


def side(k):
    return None if k is None else ("concrete" if k >= KAPPA_CONCRETE else "vague")


def vague_split(sol_vs_opus: dict) -> dict:
    """The plan's split on weighted kappa (the one used), and which concepts would change side unweighted."""
    return {"rule": f"GPT-6.2 (Sol) vs Opus on the sample, kappa >= {KAPPA_CONCRETE} concrete; weighted kappa is the "
                    "split used",
            "vague_weighted": sorted(c for c, v in sol_vs_opus.items() if side(v["kappa_weighted"]) == "vague"),
            "vague_unweighted": sorted(c for c, v in sol_vs_opus.items() if side(v["kappa"]) == "vague"),
            "changes_side_unweighted": sorted(c for c, v in sol_vs_opus.items()
                                              if side(v["kappa"]) != side(v["kappa_weighted"]))}


def family(pairs: dict, readers=("decision", "qwen", "keywords")) -> dict:
    """Per concept and reader: weighted kappa against Sol and against Opus, and the gap (Sol minus Opus)."""
    out = {}
    for c in sorted(pairs["sol_vs_opus"]):
        row = {}
        for r in readers:
            a = pairs[f"{r}_vs_sol"].get(c, {}).get("kappa_weighted")
            b = pairs[f"{r}_vs_opus"].get(c, {}).get("kappa_weighted")
            if a is not None and b is not None:
                row[r] = {"vs_sol": a, "vs_opus": b, "gap_sol_minus_opus": round(a - b, 3)}
        out[c] = row
    return out


def family_summary(pairs: dict, fam: dict, concept_sets: dict, readers=("decision", "qwen", "keywords")) -> dict:
    def med(res, cs):
        ks = [res[c]["kappa_weighted"] for c in cs if c in res and res[c]["kappa_weighted"] is not None]
        return round(float(np.median(ks)), 3) if ks else None

    out = {}
    for name, cs in concept_sets.items():
        out[name] = {}
        for r in readers:
            gaps = {c: fam[c][r]["gap_sol_minus_opus"] for c in cs if r in fam.get(c, {})}
            if gaps:
                out[name][r] = {"median_vs_sol": med(pairs[f"{r}_vs_sol"], cs),
                                "median_vs_opus": med(pairs[f"{r}_vs_opus"], cs),
                                "median_gap": round(float(np.median(list(gaps.values()))), 3),
                                "concepts_gap_ge_0.1": sorted(c for c, g in gaps.items() if g >= 0.1),
                                "concepts_gap_le_-0.1": sorted(c for c, g in gaps.items() if g <= -0.1)}
    return out


def changed_vs(x: pd.DataFrame, y: pd.DataFrame) -> dict:
    """Two Opus runs on the same messages: answers compared, share the same, number changed, median kappa."""
    both = x.merge(y, on=KEY, suffixes=("", "_y"))
    eq = (both.p > 0.5) == (both.p_y > 0.5)
    ks = [v["kappa"] for v in R.agreement(x, y).values() if v["kappa"] is not None]
    return {"answers": len(both), "same": round(float(eq.mean()), 4), "changed": int((~eq).sum()),
            "kappa_median": round(float(np.median(ks)), 3)}


# ---------------------------------------------------------------- sections

def repeat_test(cache: Path) -> dict:
    """The plan's repeat test (part 3, "Asking again"), from its cache: each message sent 3 times, unchanged."""
    recs = [json.loads(x) for x in cache.read_text().splitlines() if x.strip()]
    usages = [u for r in recs for u in ([r["usage"]["first"], r["usage"]["reask"]] if "first" in r["usage"]
                                        else [r["usage"]])]
    by = defaultdict(dict)
    for r in recs:
        for k, v in r["answer"].items():
            by[(r["conv_id"], r["idx"], k)][r["run"]] = v
    full = {key: d for key, d in by.items() if len(d) == 3}
    dp = [max(d.values()) - min(d.values()) for d in full.values() if None not in d.values()]
    p_all = np.array([v for d in full.values() for v in d.values() if v is not None])
    msgs = {(r["conv_id"], r["idx"]) for r in recs}
    return {"date": min(r["ts"] for r in recs)[:10], "model": sorted({r["model"] for r in recs}),
            "prompt_version": sorted({r["prompt_version"] for r in recs}), "messages": len(msgs),
            "by_role": {k: len({(r["conv_id"], r["idx"]) for r in recs if r["role"] == k})
                        for k in ("sender", "recipient")},
            "runs": sorted({r["run"] for r in recs}), "calls": len(usages), "answers_in_all_3_runs": len(full),
            "answers_that_changed": int(sum(x > 0 for x in dp)), "max_abs_change": float(max(dp)) if dp else None,
            "refused": int(sum(v is None for d in full.values() for v in d.values())),
            "share_p_in_0.25_0.75": round(float(((p_all > 0.25) & (p_all < 0.75)).mean()), 4),
            "usd": round(sum(RD.cost(u, RD.DECISION_MODEL) for u in usages), 6),
            "messages_from": "training conversations outside the 40 annotated ones (seeded sample)"}


def per_batch(opus: pd.DataFrame, dec: pd.DataFrame, run_dir: Path) -> dict:
    """The main Opus run's batches: yes rate, share of answers the same as the decision model, median kappa with it;
    the two Bash batches against the other 58."""
    key = json.loads((run_dir / "key.json").read_text())
    rows = []
    for bpath in sorted((run_dir / "batches").glob("batch_*.json")):
        pairs = pd.DataFrame([key[it["id"]] for it in json.loads(bpath.read_text())], columns=["conv_id", "idx"])
        ob = opus.merge(pairs, on=["conv_id", "idx"])
        m = ob.merge(dec, on=KEY, suffixes=("", "_d"))
        ks = [kappa((g.p > .5).astype(int).to_numpy(), (g.p_d > .5).astype(int).to_numpy()) for _, g in m.groupby("concept")]
        ks = [k for k in ks if k is not None]
        rows.append({"batch": bpath.stem, "yes_rate": round(float(ob.p.mean()), 4),
                     "same_as_decision": round(float(((m.p > .5) == (m.p_d > .5)).mean()), 4),
                     "median_kappa": round(float(np.median(ks)), 3)})
    t = pd.DataFrame(rows)
    others = t[~t.batch.isin(BASH_BATCHES)]
    return {"bash_batches": t[t.batch.isin(BASH_BATCHES)].to_dict(orient="records"),
            "others": {col: {"min": float(others[col].min()), "p05": round(float(others[col].quantile(.05)), 4),
                             "median": round(float(others[col].median()), 4),
                             "p95": round(float(others[col].quantile(.95)), 4), "max": float(others[col].max())}
                       for col in ("yes_rate", "same_as_decision", "median_kappa")},
            "rank_of_bash_batches_by_yes_rate": {b: int(t.yes_rate.rank()[t.batch == b].iloc[0]) for b in BASH_BATCHES},
            "rank_of_bash_batches_by_agreement": {b: int(t.same_as_decision.rank()[t.batch == b].iloc[0])
                                                  for b in BASH_BATCHES}}


def setup_tests(t: dict) -> dict:
    """{key path: value} for opus_setup.json: dev-20 at default and medium effort against the pilot, the medium
    rerun and the 200-message batch against each other, and the human check (concepts 1-5)."""
    pilot, human = t["opus_dev20"], t["human_dev20"]
    out = {}
    for run, name in (("opus_dev20_b100", "default_3x77"), ("opus_dev20_b100_medium", "medium_3x77")):
        lab = t[run]
        agree = R.agreement(lab, pilot)
        ks = [v["kappa"] for v in agree.values() if v["kappa"] is not None]
        both = lab.merge(pilot, on=KEY, suffixes=("", "_p"))
        out.update({
            (name, "labelled"): int(lab[["conv_id", "idx"]].drop_duplicates().shape[0]),
            (name, "yes_rate"): round(float(lab.p.mean()), 4),
            (name, "overall_agreement_with_pilot"): round(float(((both.p > 0.5) == (both.p_p > 0.5)).mean()), 4),
            (name, "answers_changed"): int(((both.p > 0.5) != (both.p_p > 0.5)).sum()),
            (name, "answers_compared"): len(both),
            (name, "kappa_vs_pilot"): {c: [v["yes"], v["yes_ref"], v["kappa"]] for c, v in agree.items()},
            (name, "kappa_vs_pilot_median"): round(float(np.median(ks)), 3),
            (name, "kappa_vs_human_1_5"): {c: v["kappa"] for c, v in R.agreement(lab, human).items()}})
    rerun, b200, med = t["opus_dev20_b100_medium_rerun"], t["opus_dev20_b200_medium"], t["opus_dev20_b100_medium"]
    for k, v in changed_vs(rerun, med).items():
        out[("medium_77_rerun_vs_medium_3x77", k)] = v
    out[("medium_77_rerun_vs_medium_3x77", "yes_rate")] = round(float(rerun.p.mean()), 4)
    out[("medium_200_batch", "messages")] = int(b200[["conv_id", "idx"]].drop_duplicates().shape[0])
    out[("medium_200_batch", "dev20_messages")] = int(b200.merge(med[["conv_id", "idx"]].drop_duplicates(),
                                                                 on=["conv_id", "idx"])[["conv_id", "idx"]]
                                                      .drop_duplicates().shape[0])
    out[("medium_200_batch", "vs_medium_3x77")] = changed_vs(b200, med)
    out[("medium_200_batch", "vs_medium_rerun")] = changed_vs(b200, rerun)
    out[("medium_200_batch", "yes_rate_all_200")] = round(float(b200.p.mean()), 4)
    kv = {name: out[(name, "kappa_vs_pilot")] for name in ("default_3x77", "medium_3x77")}
    out[("effort_sensitive",)] = {
        "c11_explains_why": {"yes_pilot": kv["medium_3x77"]["c11"][1], "yes_default_3x77": kv["default_3x77"]["c11"][0],
                             "yes_medium_3x77": kv["medium_3x77"]["c11"][0],
                             "kappa_medium_vs_pilot": kv["medium_3x77"]["c11"][2]},
        "c09_offers_benefit": {"yes_pilot": kv["medium_3x77"]["c09"][1], "yes_default_3x77": kv["default_3x77"]["c09"][0],
                               "yes_medium_3x77": kv["medium_3x77"]["c09"][0]}}
    out[("pilot_kappa_vs_human_1_5",)] = {c: v["kappa"] for c, v in R.agreement(pilot, human).items()}
    return out


def sections() -> dict:
    """{file name: {key path (tuple): value}} for every number this module owns."""
    t = {name: L.read(LABELS_DIR / f"{name}.parquet") for name in TABLES}
    opus, dec, qwen, kw, sol = t["opus"], t["decision"], t["qwen"], t["keywords"], t["gpt62_sample"]
    weights = pd.read_parquet(PIPE / "gpt62_sample.parquet")[["conv_id", "idx", "weight"]]

    # labelling.json: the decision model's dev-20 wording check (label_runs compare's code path), unchanged questions
    readers = {v: R.decision_reader(v, "decision_dev20.jsonl") for v in R.WORDINGS}
    labs = {v: r.labels("decision") for v, r in readers.items()}
    lab_sec = {("decision", "dev20_wording_check", v): {"version": readers[v].version,
                                                         "vs_opus": R.agreement(labs[v], t["opus_dev20"]),
                                                         "vs_human_1_5": R.agreement(labs[v], t["human_dev20"])}
               for v in R.WORDINGS}
    texts = {v: {c.key: RD.question_text(c) for c in R.wording(v)} for v in R.WORDINGS}
    first, *rest = R.WORDINGS
    unchanged = [k for k in texts[first] if all(texts[v][k] == texts[first][k] for v in rest)]
    m = labs[first][labs[first].concept.isin(unchanged)]
    for v in rest:
        m = m.merge(labs[v][KEY + ["p"]], on=KEY, suffixes=("", f"_{v}"))
    same = int(np.logical_and.reduce([m.p == m[f"p_{v}"] for v in rest]).sum())
    lab_sec[("decision", "unchanged_questions_identical_across_calls")] = f"{same} of {len(m)}"
    lab_sec[("decision", "repeat_test")] = repeat_test(PIPE / "api" / "decision.jsonl")
    human = t["human_check20"]
    for name, reader in (("decision", dec), ("qwen", qwen), ("keywords", kw), ("opus", opus)):
        res = compare(reader, human)
        lab_sec[("agreement", "check20_vs_human", name)] = {
            c: {"n": v["n"], "yes": v["yes"], "yes_ref": v["yes_ref"], "kappa": v["kappa"],
                "yes_where_human_no": v["yes_where_ref_no"]} for c, v in res.items()}
    pairs = {"sol_vs_opus": compare(sol, opus, weights),
             "decision_vs_sol": compare(dec, sol, weights), "decision_vs_opus": compare(dec, opus, weights),
             "qwen_vs_sol": compare(qwen, sol, weights), "qwen_vs_opus": compare(qwen, opus, weights),
             "keywords_vs_sol": compare(kw, sol, weights), "keywords_vs_opus": compare(kw, opus, weights)}
    for name in ("decision_vs_sol", "qwen_vs_sol"):
        lab_sec[("agreement", "sample", name)] = {
            "summary_weighted": summary(pairs[name], "kappa_weighted"),
            "per_concept": pick(pairs[name], "n", "yes", "yes_ref", "kappa", "kappa_weighted")}

    # opus_run.json: the final Opus labels against the decision model and on the sample; the per-batch check
    d_o, q_o, k_o = compare(dec, opus), compare(qwen, opus), compare(kw, opus)
    so = pairs["sol_vs_opus"]
    vs = vague_split(so)
    run_sec = {
        ("agreement", "opus_vs_decision_summary"): summary(d_o),
        ("agreement", "sample_weighted"): {n: summary(pairs[n], "kappa_weighted")
                                           for n in ("sol_vs_opus", "decision_vs_opus", "decision_vs_sol")},
        ("agreement", "concrete_kappa_sol_opus_ge_0.6"): sorted(c for c, v in so.items()
                                                                if side(v["kappa_weighted"]) == "concrete"),
        ("agreement", "vague_kappa_sol_opus_lt_0.6"): vs["vague_weighted"],
        ("agreement", "family_check"): {c: {"decision_vs_sol": pairs["decision_vs_sol"][c]["kappa_weighted"],
                                            "decision_vs_opus": pairs["decision_vs_opus"][c]["kappa_weighted"],
                                            "sol_vs_opus": so[c]["kappa_weighted"]} for c in so},
        ("opus_vs_decision_per_concept",): {c: {"n": v["n"], "rate_x": round(v["yes"] / v["n"], 3),
                                                "rate_y": round(v["yes_ref"] / v["n"], 3), "kappa": v["kappa"]}
                                            for c, v in d_o.items()},
        ("per_batch_check",): per_batch(opus, dec, PIPE / "opus" / "main")}

    # reader_agreement.json: Brier, Qwen and the keywords against Opus, the family check, the vague split
    fields = ("n", "yes", "yes_ref", "agree", "kappa", "brier")
    qc, kc = sorted(q_o), sorted(k_o)
    fam = family(pairs)
    ra = {"split": "training messages only; no test message is used",
          "cut": "kappa at p > 0.5; Brier of the reader's p against the reference's 0/1",
          "opus_reference": sorted(opus.version.unique()),
          "decision_vs_opus": {"per_concept": pick(d_o, *fields), "all_concepts": pooled(dec, opus, d_o)},
          "qwen_vs_opus": {"concepts": qc, "per_concept": pick(q_o, *fields), "all_its_concepts": pooled(qwen, opus, q_o)},
          "keywords_vs_opus": {"concepts": kc, "per_concept": pick(k_o, *fields), "all_its_concepts": pooled(kw, opus, k_o)},
          "same_concepts": {"qwen_21": {"decision": pooled(dec, opus, d_o, qc), "qwen": pooled(qwen, opus, q_o, qc)},
                            "keywords_14": {"decision": pooled(dec, opus, d_o, kc), "qwen": pooled(qwen, opus, q_o, kc),
                                            "keywords": pooled(kw, opus, k_o, kc)}},
          "sample": {"messages": int(sol[["conv_id", "idx"]].drop_duplicates().shape[0]),
                     "kappa": "weighted by stratum size / sampled (main); unweighted as a check",
                     "pairs": {n: pick(v, "n", "kappa_weighted", "kappa") for n, v in pairs.items()},
                     "family_check": fam,
                     "family_summary": family_summary(pairs, fam, {"all_23": sorted(fam), "qwen_21": qc,
                                                                   "keywords_14": kc})},
          "vague_split": vs}
    return {"labelling.json": lab_sec, "opus_setup.json": setup_tests(t), "opus_run.json": run_sec,
            "reader_agreement.json": {(k,): v for k, v in ra.items()}}


# ---------------------------------------------------------------- check and write

def plain(x):
    """JSON's view of a value (tuples become lists), so computed and stored values compare equal."""
    return json.loads(json.dumps(x))


def leaves(x, path=()):
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            out.update(leaves(v, path + (k,)))
        return out or {path: {}}
    if isinstance(x, list):
        out = {}
        for i, v in enumerate(x):
            out.update(leaves(v, path + (i,)))
        return out or {path: []}
    return {path: x}


def get(d, path):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            raise KeyError(path)
        d = d[k]
    return d


def diff(stored: dict, secs: dict) -> dict:
    """Leaf by leaf: how many stored values the computed ones match, and which differ, are new or are stale."""
    same, changed, added, removed = 0, [], [], []
    for path, value in secs.items():
        try:
            old = leaves(plain(get(stored, path)), path)
        except KeyError:
            added.append(".".join(map(str, path)))
            continue
        new = leaves(plain(value), path)
        for p in sorted(set(old) | set(new), key=str):
            name = ".".join(map(str, p))
            if p not in old:
                added.append(name)
            elif p not in new:
                removed.append(name)
            elif old[p] == new[p] and type(old[p]) is type(new[p]):
                same += 1
            else:
                changed.append(f"{name}: {old[p]!r} -> {new[p]!r}")
    return {"same": same, "changed": changed, "added": added, "removed": removed}


def check(results_dir: Path = RESULTS, secs: dict | None = None) -> dict:
    secs = sections() if secs is None else secs
    out = {}
    for fname, sec in secs.items():
        path = results_dir / fname
        stored = json.loads(path.read_text()) if path.exists() else {}
        res = diff(stored, sec)
        if fname in FULLY_OWNED:
            owned = {p[0] for p in sec}
            res["removed"] += [k for k in stored if k not in owned and k != "date"]
        out[fname] = res
    return out


def differs(report: dict) -> bool:
    return any(r["changed"] or r["added"] or r["removed"] for r in report.values())


def write(results_dir: Path = RESULTS, secs: dict | None = None) -> dict:
    """Set every owned key path, leave other keys as they are (a fully owned file keeps only its date), and rewrite
    each file the way the committed files are written (indent 1, a final newline)."""
    secs = sections() if secs is None else secs
    report = check(results_dir, secs)
    for fname, sec in secs.items():
        path = results_dir / fname
        stored = json.loads(path.read_text()) if path.exists() else {}
        if fname in FULLY_OWNED:
            stored = {"date": stored.get("date", date.today().isoformat())}
        for keys, value in sec.items():
            d = stored
            for k in keys[:-1]:
                d = d.setdefault(k, {})
            d[keys[-1]] = plain(value)
        path.write_text(json.dumps(stored, indent=1) + "\n")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description="Part 2's agreement numbers from the label tables on disk.")
    ap.add_argument("--write", action="store_true", help="write them into results/pipeline-labels/")
    a = ap.parse_args(argv)
    missing = [str(p) for p in INPUTS if not p.exists()]
    if missing:
        raise SystemExit(f"missing inputs (built by the label steps in results/pipeline-labels/README.md): {missing}")
    report = write() if a.write else check()
    print(json.dumps({f: {"same": r["same"], "changed": r["changed"], "added": len(r["added"]),
                          "removed": r["removed"]} for f, r in report.items()}, indent=1))
    if not a.write and differs(report):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
