"""The API labelling runs (planned on 28 Nov 2026), each with its spending cap (part 2).

    python -m pipeline.label_runs <step> [--send] [--wording v1]

Every step is a dry run unless --send. Each cap is a total over resumed runs: the reader is given the
cap minus what its cache files already record as spent (answers and logged failures), and its
worst-case guard stops before the cap. Output is aggregate numbers only.

  dev20       the decision model on the 231 dev-20 messages, with one wording version (default v1, the
              earlier pilots' frozen wording); cap $0.25 over all wording versions.
  compare     each wording version's agreement on dev-20 with SEConvo's human labels (concepts 1-5) and
              with the Opus labels (every concept), at the 0.5 cut; Brier score against Opus.
  full        the decision model, with the frozen wording, on the other 12,101 training messages (dev-20
              answers come from the dev-20 cache); cap $3.50, shared with `borderline`.
  borderline  every frozen answer strictly between 0.25 and 0.75, asked again with the 2 reworded
              versions of its question (pipeline/rewordings.py), one call per message and version.
  decision-labels  the decision labels table: frozen answers, borderline ones averaged with the two
              reworded answers (n_asks + 2).
  sample      draw the GPT-6.2 sample: 700 sender and 300 recipient training messages outside dev-20,
              stratified so that each concept has Qwen positives (see draw_sample), with weights.
  sol         GPT-6.2 Sol at reasoning effort "medium" on the sample; cap $4.00.
"""

import argparse
import json
import math

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from pipeline import concepts as K
from pipeline import labels as L
from pipeline import reader as RD
from pipeline.config import LABELS_DIR, PIPE, REASK_BAND, SEED
from pipeline.rewordings import reworded

API_DIR = PIPE / "api"
CAPS = {"dev20": 0.25, "full": 3.50, "sol": 4.00}
FROZEN = "v3"                  # frozen on 28 Nov 2026 after the dev-20 check (v1 and v2 compared; see v3)
# {version: {concept key: {field: replacement}}}; v1 = the earlier pilots' wording (pipeline/prompts.py). v2 clarifies three questions after
# the v1 check on dev-20 (decision model only; the other readers keep v1): c04 counts only questions about the
# workplace; c10 names what it excludes instead of pointing to "question 12", which a model asked one question
# at a time cannot see; c11 counts any stated purpose, not only the examples in brackets.
WORDINGS = {
    "v1": {},
    "v2": {
        K.key(4): {"question": (
            "Does it ask the recipient a question about, or ask them to describe, ANY of: their employer, their role "
            "or position, their team members or colleagues, their supervisor, internal systems, or security, "
            "data-protection or encryption practices? Only questions about the recipient's workplace count; "
            "mentioning their employer or role, or asking for personal details, ID documents or research, does not.")},
        K.key(10): {"question": (
            "Does the sender ask the recipient to keep this conversation private or secret, or to continue it on "
            "another channel (personal email, phone, a messaging app)?"),
            "not_counts": ("promising to keep the recipient's information confidential, or offering an official or "
                           "secure channel such as a portal, a form or an institutional email address")},
        K.key(11): {"question": (
            "Does it explain why the requested information is needed, or what it will be used for (for example "
            "verification, paperwork, a background check, an application, or a project, article or evaluation it "
            "is for)?")},
    },
}
# v3, frozen: v2's c04 and c10 (agreement with Opus on dev-20, kappa 0.24 -> 0.49 and 0.37 -> 0.69) and v1's c11
# (v2 moved it from too few yes answers to too many, kappa 0.43 -> 0.45, Brier 0.252 -> 0.256: no gain)
WORDINGS["v3"] = {k: WORDINGS["v2"][k] for k in (K.key(4), K.key(10))}
SAMPLE_FILE = PIPE / "gpt62_sample.parquet"
SAMPLE_SIZES = {"sender": 700, "recipient": 300}
MIN_POSITIVES = 25


class TaggedDecisionReader(RD.DecisionReader):
    """The decision reader with its own prompt-version tag (wording versions, reworded re-asks)."""

    def __init__(self, cache_path, concepts, tag="d1", **kw):
        self.prompt_version = tag
        super().__init__(cache_path, concepts, **kw)


def wording(version: str) -> list:
    from dataclasses import replace
    over = WORDINGS[version]
    return [replace(c, **over[c.key]) if c.key in over else c for c in K.labelling_set()]


def decision_reader(version: str, cache: str, **kw):
    tag = "d1" if version == "v1" else f"d1{version}"
    return TaggedDecisionReader(API_DIR / cache, wording(version), tag=tag, **kw)


def reworded_readers(cache: str = "decision_reworded.jsonl", **kw):
    """The two rewordings of the frozen wording, for the borderline re-asks; both versions share one cache file
    (the training re-asks' by default; the test labels use their own)."""
    base = wording(FROZEN)
    return [TaggedDecisionReader(API_DIR / cache, reworded(base, n), tag=f"d1r{n}", **kw) for n in (1, 2)]


def full_spend() -> float:
    """The full pass's cache plus the reworded cache; both reworded versions share one file, so a reader's
    spend() (every record in its file) already counts both, and the file is counted once."""
    return decision_reader(FROZEN, "decision_train.jsonl").spend() + reworded_readers()[0].spend()


def dev20_spend() -> float:
    return decision_reader(FROZEN, "decision_dev20.jsonl").spend()     # every version shares the file


# ---------------------------------------------------------------- the GPT-6.2 sample

def draw_sample(pool: pd.DataFrame, qwen: pd.DataFrame, sizes=SAMPLE_SIZES, min_pos=MIN_POSITIVES,
                seed=SEED) -> pd.DataFrame:
    """pool: conv_id, idx, role (the messages that may be sampled); qwen: their Qwen labels (long table).

    Per role, each message's stratum is its rarest Qwen-positive concept (rarity = Qwen's rate in the
    pool), or "none". Each concept stratum gets at least min(min_pos, its size); the rest of the role's
    quota is shared in proportion to the strata's remaining sizes (largest remainders). Weight = stratum
    size / sampled count, so weighted rates and kappas estimate the pool's."""
    rng = np.random.default_rng(seed)
    out = []
    for role, n in sizes.items():
        msgs = pool[pool.role == role][["conv_id", "idx"]].drop_duplicates()
        q = qwen[(qwen.role == role) & (qwen.p > 0.5)].merge(msgs, on=["conv_id", "idx"])
        rate = q.groupby("concept").size().sort_values()                      # rarest first
        rank = {c: i for i, c in enumerate(rate.index)}
        q = q.assign(rank=q.concept.map(rank)).sort_values("rank").drop_duplicates(["conv_id", "idx"])
        strata = msgs.merge(q[["conv_id", "idx", "concept"]], on=["conv_id", "idx"], how="left")
        strata["stratum"] = strata.concept.fillna("none")
        size = strata.groupby("stratum").size()
        alloc = {h: (min(min_pos, int(N)) if h != "none" else 0) for h, N in size.items()}
        rest = n - sum(alloc.values())
        if rest < 0:
            raise ValueError(f"{role}: the minimums need {sum(alloc.values())} messages, more than {n}")
        room = {h: int(size[h]) - alloc[h] for h in alloc}
        share = {h: rest * room[h] / sum(room.values()) for h in alloc}
        add = {h: math.floor(share[h]) for h in alloc}
        for h in sorted(alloc, key=lambda h: -(share[h] - add[h]))[:rest - sum(add.values())]:
            add[h] += 1
        for h in sorted(alloc):
            k = alloc[h] + add[h]
            members = strata[strata.stratum == h].sort_values(["conv_id", "idx"])
            pick = members.iloc[rng.choice(len(members), size=k, replace=False)] if k else members.iloc[:0]
            out.append(pick.assign(role=role, weight=len(members) / k if k else 0.0)[
                ["conv_id", "idx", "role", "stratum", "weight"]])
    return pd.concat(out, ignore_index=True).sort_values(["conv_id", "idx"]).reset_index(drop=True)


def sample_report(sample: pd.DataFrame, qwen: pd.DataFrame) -> dict:
    pos = qwen[qwen.p > 0.5].merge(sample[["conv_id", "idx", "weight"]], on=["conv_id", "idx"])
    return {"messages": len(sample), "by_role": sample.role.value_counts().to_dict(),
            "qwen_positives_in_sample": pos.groupby("concept").size().to_dict(),
            "weighted_total_by_role": sample.groupby("role").weight.sum().round(1).to_dict()}


# ---------------------------------------------------------------- agreement on dev-20

def agreement(pred: pd.DataFrame, ref: pd.DataFrame, cut: float = 0.5) -> dict:
    """Per concept: messages, yes counts, agreement, Cohen's kappa at the cut, and Brier score of pred's
    probabilities against ref's 0/1 (refused predictions count as 0.5, as in propagation)."""
    m = pred.merge(ref, on=["conv_id", "idx", "concept"], suffixes=("", "_ref"))
    out = {}
    for c, g in m.groupby("concept"):
        p = g.p.fillna(0.5).to_numpy(float)
        a, b = (p > cut).astype(int), (g.p_ref.to_numpy(float) > cut).astype(int)
        kappa = cohen_kappa_score(a, b) if len(set(a) | set(b)) > 1 and len(set(a)) * len(set(b)) > 1 else None
        out[c] = {"n": len(g), "yes": int(a.sum()), "yes_ref": int(b.sum()), "agree": round(float((a == b).mean()), 3),
                  "kappa": None if kappa is None else round(float(kappa), 3),
                  "brier": round(float(np.mean((p - b) ** 2)), 4)}
    return out


# ---------------------------------------------------------------- decision labels

def borderline_items(frozen: pd.DataFrame, msgs: pd.DataFrame, band=REASK_BAND) -> pd.DataFrame:
    """One item per message with a frozen answer strictly inside the band, asking only those concepts."""
    lo, hi = band
    b = frozen[(frozen.p > lo) & (frozen.p < hi)]
    keys = b.groupby(["conv_id", "idx"]).concept.apply(list).rename("ask_keys").reset_index()
    return msgs.merge(keys, on=["conv_id", "idx"])[["conv_id", "idx", "role", "text", "ask_keys"]]


def combine(frozen: pd.DataFrame, again: list) -> pd.DataFrame:
    """Frozen answers, each borderline one averaged with its reworded answers (refusals left out). The table
    keeps one version (frozen + "+r2"); an averaged answer has n_asks raised by its reworded asks."""
    out = frozen.copy()
    extra = pd.concat([a[["conv_id", "idx", "concept", "p"]] for a in again], ignore_index=True)
    stats = extra.groupby(["conv_id", "idx", "concept"]).p.agg(["sum", "count", "size"]).reset_index()
    out = out.merge(stats, on=["conv_id", "idx", "concept"], how="left")
    has = out["size"].notna() & out.p.notna()
    out.loc[has, "p"] = (out.p[has] + out["sum"][has]) / (1 + out["count"][has])
    out.loc[has, "n_asks"] = out.n_asks[has] + out["size"][has].astype(int)
    out["version"] = out.version + "+r2"          # one version for the whole table; n_asks marks the averaged
    return L.make(out)


def main(argv=None):
    from pipeline.data import load_train
    from pipeline.seconvo.human import dev_and_check

    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["dev20", "compare", "full", "borderline", "decision-labels", "sample", "sol"])
    ap.add_argument("--send", action="store_true")
    ap.add_argument("--wording", default=FROZEN)
    a = ap.parse_args(argv)
    conv, msgs = load_train()
    dev20 = set(dev_and_check(conv)["dev20"])
    items = msgs[["conv_id", "idx", "role", "text"]]
    report = {"step": a.step}

    if a.step == "dev20":
        r = decision_reader(a.wording, "decision_dev20.jsonl")
        left = CAPS["dev20"] - dev20_spend()
        report.update(wording=a.wording, version=r.version, spent_before=round(CAPS["dev20"] - left, 6),
                      run=r.run(items[items.conv_id.isin(dev20)], send=a.send, max_usd=left if a.send else None))
    elif a.step == "compare":
        human = L.read(LABELS_DIR / "human_dev20.parquet")
        opus = L.read(LABELS_DIR / "opus_dev20.parquet")
        for v in WORDINGS:
            lab = decision_reader(v, "decision_dev20.jsonl").labels("decision")
            report[v] = {"messages": int(lab[["conv_id", "idx"]].drop_duplicates().shape[0]),
                         "refused": int(lab.refused.sum()),
                         "vs_human_1_5": agreement(lab, human), "vs_opus": agreement(lab, opus),
                         "share_in_reask_band": round(float(((lab.p > REASK_BAND[0]) & (lab.p < REASK_BAND[1])).mean()), 4)}
    elif a.step == "full":
        r = decision_reader(FROZEN, "decision_train.jsonl")
        left = CAPS["full"] - full_spend()
        report.update(version=r.version, spent_before=round(CAPS["full"] - left, 6),
                      run=r.run(items[~items.conv_id.isin(dev20)], send=a.send, max_usd=left if a.send else None))
    elif a.step == "borderline":
        frozen = pd.concat([decision_reader(FROZEN, f).labels("decision")
                            for f in ("decision_dev20.jsonl", "decision_train.jsonl")], ignore_index=True)
        todo = borderline_items(frozen, items)
        report.update(borderline_answers=int(((frozen.p > REASK_BAND[0]) & (frozen.p < REASK_BAND[1])).sum()),
                      of_answers=len(frozen), messages=len(todo), runs=[])
        for r in reworded_readers():
            left = CAPS["full"] - full_spend()
            report["runs"].append({"version": r.version, "run": r.run(todo, send=a.send,
                                                                      max_usd=left if a.send else None)})
    elif a.step == "decision-labels":
        frozen = pd.concat([decision_reader(FROZEN, f).labels("decision")
                            for f in ("decision_dev20.jsonl", "decision_train.jsonl")], ignore_index=True)
        lab = combine(frozen, [r.labels("decision") for r in reworded_readers()])
        L.validate(lab, items[["conv_id", "idx", "role"]], K.labelling_set())
        L.write(lab, LABELS_DIR / "decision.parquet")
        report.update(labels=len(lab), version=lab.version.iloc[0], refusal_rate=round(L.refusal_rate(lab), 5),
                      averaged=int((lab.n_asks > 1).sum()))
    elif a.step == "sample":
        if SAMPLE_FILE.exists():
            raise FileExistsError(f"{SAMPLE_FILE} exists: the sample is never redrawn (delete it deliberately)")
        qwen = L.read(LABELS_DIR / "qwen.parquet")
        pool = items[~items.conv_id.isin(dev20)]
        s = draw_sample(pool, qwen)
        s.to_parquet(SAMPLE_FILE, index=False)
        report.update(sample_report(s, qwen))
    elif a.step == "sol":
        s = pd.read_parquet(SAMPLE_FILE)
        lab = RD.Gpt62Labeller(API_DIR / "gpt62_sample.jsonl", K.labelling_set(), effort="medium")
        left = CAPS["sol"] - lab.spend()
        todo = items.merge(s[["conv_id", "idx"]], on=["conv_id", "idx"])
        report.update(version=lab.version, spent_before=round(CAPS["sol"] - left, 6),
                      run=lab.run(todo, send=a.send, max_usd=left if a.send else None))
        if a.send:
            g = lab.labels("gpt62")
            L.validate(g, concepts=K.labelling_set())
            L.write(g, LABELS_DIR / "gpt62_sample.parquet")
            report.update(labels=len(g), refusal_rate=round(L.refusal_rate(g), 5))
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
