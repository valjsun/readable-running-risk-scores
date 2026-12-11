"""The stored-labels table, one format for every reader (part 2).

One row per (message, concept asked of that message's role, reader version). `p` is P(yes); readers that
answer yes/no store 0.0 or 1.0. A concept the reader still refused after one re-ask is kept with
refused = True and p missing; it enters propagation as REFUSED_P (0.5) and the refusal rate is reported.
Concept 13 is never stored: it is derived from stored flags (pipeline/memory.py).

The adapters below turn existing caches and flag tables into this format without any call.
"""

import json

import numpy as np
import pandas as pd

from pipeline import concepts as K
from pipeline.config import REFUSED_P

COLUMNS = ["conv_id", "idx", "role", "concept", "p", "refused", "source", "model", "version", "n_asks",
           "labelled_on"]
KEY = ["conv_id", "idx", "concept", "source", "version"]
SOURCES = ("decision", "qwen", "keywords", "opus", "gpt62", "human")
QWEN_MODEL, QWEN_REVISION = "qwen3-14b", "40c069824f4251a91eefaf281ebe4c544efd3e18"


def make(rows) -> pd.DataFrame:
    """A labels table with the standard columns and types, from a DataFrame or a list of dicts."""
    df = pd.DataFrame(rows, columns=COLUMNS) if not isinstance(rows, pd.DataFrame) else rows[COLUMNS].copy()
    df["conv_id"], df["idx"], df["n_asks"] = (df[c].astype("int64") for c in ("conv_id", "idx", "n_asks"))
    df["p"], df["refused"] = df["p"].astype("float64"), df["refused"].astype(bool)
    for c in ("role", "concept", "source", "model", "version", "labelled_on"):
        df[c] = df[c].astype(str)
    return df.reset_index(drop=True)


def validate(labels: pd.DataFrame, messages: pd.DataFrame | None = None, concepts=None) -> None:
    """Raise ValueError listing every problem; with messages and concepts, also check full coverage."""
    problems = []
    missing = [c for c in COLUMNS if c not in labels.columns]
    if missing:
        raise ValueError(f"missing columns {missing}")
    if labels.duplicated(KEY).any():
        problems.append(f"{int(labels.duplicated(KEY).sum())} duplicate keys")
    if (labels.concept == K.key(13)).any():
        problems.append("concept 13 is derived and must not be stored")
    if not labels.source.isin(SOURCES).all():
        problems.append(f"unknown sources {sorted(set(labels.source) - set(SOURCES))}")
    refused, p = labels.refused.astype(bool), labels.p
    if (refused & p.notna()).any():
        problems.append("refused rows must have p missing")
    if (~refused & ~p.between(0, 1)).any():
        problems.append("p outside [0, 1] or missing on a row that was not refused")
    if (labels.n_asks < 1).any():
        problems.append("n_asks < 1")
    known = {**K.REGISTRY, **{c.key: c for c in K.ROUND3}, **({c.key: c for c in concepts} if concepts else {})}
    unknown = sorted(set(labels.concept) - set(known))
    if unknown:
        problems.append(f"unknown concepts {unknown[:5]}")
    else:
        wrong_role = labels.role != labels.concept.map(lambda k: known[k].role)
        if wrong_role.any():
            problems.append(f"{int(wrong_role.sum())} rows label a concept on the other role's message")
    if messages is not None and concepts is not None and not problems:
        need = {(int(m.conv_id), int(m.idx), c.key) for m in messages.itertuples()
                for c in K.asked(concepts, m.role)}
        for (src, ver), g in labels.groupby(["source", "version"]):
            have, labelled = set(zip(g.conv_id, g.idx, g.concept)), set(g.concept)
            lacking = {x for x in need if x[2] in labelled} - have
            if lacking:
                problems.append(f"{src}/{ver}: {len(lacking)} message-concept pairs missing")
    if problems:
        raise ValueError("; ".join(problems))


def write(labels: pd.DataFrame, path) -> None:
    validate(labels)
    path.parent.mkdir(parents=True, exist_ok=True)
    make(labels).to_parquet(path, index=False)


def read(path) -> pd.DataFrame:
    return make(pd.read_parquet(path))


def wide(labels: pd.DataFrame, messages: pd.DataFrame, concepts, refused_p: float = REFUSED_P) -> pd.DataFrame:
    """One row per message (messages' order), one column per asked concept: P(yes) for propagation.

    Concepts not asked of a message's role are 0; a refused concept is refused_p. One source only."""
    if labels.source.nunique() > 1:
        raise ValueError("wide() takes the labels of one reader; filter by source first")
    cols = [c.key for c in K.asked(concepts)]
    lab = labels[labels.concept.isin(cols)]
    if lab.duplicated(["conv_id", "idx", "concept"]).any():
        raise ValueError("more than one label for a message-concept pair")
    p = np.where(lab.refused.to_numpy(bool), refused_p, lab.p.to_numpy(float))
    table = pd.Series(p, index=pd.MultiIndex.from_arrays([lab.conv_id, lab.idx, lab.concept])).unstack()
    table = table.reindex(columns=cols)
    out = table.reindex(pd.MultiIndex.from_arrays([messages.conv_id, messages.idx]))
    roles = messages.role.to_numpy()
    for c in K.asked(concepts):
        asked_here = roles == c.role
        if out.loc[asked_here, c.key].isna().any():
            raise ValueError(f"{int(out.loc[asked_here, c.key].isna().sum())} messages lack a label for {c.key}")
        out.loc[~asked_here, c.key] = 0.0
    return out.reset_index(drop=True)


def arrays(labels: pd.DataFrame, messages: pd.DataFrame, concepts, refused_p: float = REFUSED_P) -> dict:
    """{conv_id: (is_sender (n,), P (n, C))} in idx order, columns = asked concepts in set order."""
    msgs = messages.sort_values(["conv_id", "idx"]).reset_index(drop=True)
    w = wide(labels, msgs, concepts, refused_p).to_numpy(float)
    out = {}
    for cid, rows in msgs.groupby("conv_id", sort=True).indices.items():
        out[int(cid)] = ((msgs.role.to_numpy()[rows] == "sender"), w[rows])
    return out


def refusal_rate(labels: pd.DataFrame) -> float:
    return float(labels.refused.mean()) if len(labels) else 0.0


# ---------------------------------------------------------------- adapters (no calls)

def from_flags(flags: pd.DataFrame, nums, source: str, model: str, version, labelled_on="") -> pd.DataFrame:
    """A flags table (conv_id, idx, role, c<num> 0/1) -> labels for the concepts asked of each row's role.

    version: one string, or {num: version} when concepts come from different prompts."""
    parts = []
    for num in nums:
        c = K.REGISTRY[K.key(num)]
        rows = flags[flags.role == c.role]
        parts.append(pd.DataFrame({
            "conv_id": rows.conv_id.to_numpy(), "idx": rows.idx.to_numpy(), "role": c.role, "concept": c.key,
            "p": rows[f"c{num}"].to_numpy(float), "refused": False, "source": source, "model": model,
            "version": version[num] if isinstance(version, dict) else version, "n_asks": 1,
            "labelled_on": labelled_on}))
    return make(pd.concat(parts, ignore_index=True))


def qwen(flags_llm: pd.DataFrame, flags_addon: pd.DataFrame | None = None, dates=None) -> pd.DataFrame:
    """Qwen3-14B's per-message labels from the earlier pilots: 1-15 from prompt v4 (c13 dropped, it is derived) and
    16-22 from prompt a4 (training messages only). dates: {"v4": {(conv_id, idx): 'YYYY-MM-DD'}, "a4": {...}}."""
    parts = [("v4", from_flags(flags_llm, [n for n in range(1, 16) if n != 13], "qwen", QWEN_MODEL,
                               f"{QWEN_REVISION}/v4"))]
    if flags_addon is not None:
        parts.append(("a4", from_flags(flags_addon, range(16, 23), "qwen", QWEN_MODEL, f"{QWEN_REVISION}/a4")))
    for prompt, part in parts:
        if dates is not None and prompt in dates:
            part["labelled_on"] = [dates[prompt].get((c, i), "") for c, i in zip(part.conv_id, part.idx)]
    return make(pd.concat([p for _, p in parts], ignore_index=True))


def cache_dates(path, run=1) -> dict:
    """{(conv_id, idx): 'YYYY-MM-DD'} from an LLM cache's records of one run."""
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("run") == run:
                out[(int(r["conv_id"]), int(r["idx"]))] = str(r["ts"])[:10]
    return out


def keywords(flags: pd.DataFrame, labelled_on="") -> pd.DataFrame:
    """The keyword flags (pipeline/seconvo/flags.py) for 1-12, 14 and 15; their c13 is derived, so dropped."""
    return from_flags(flags, [n for n in range(1, 16) if n != 13], "keywords", "none", "phase-a", labelled_on)


def human(conv_ids, messages: pd.DataFrame) -> pd.DataFrame:
    """SEConvo's annotators, concepts 1-5 on sender messages (pipeline/seconvo/human.CONCEPT_CATEGORIES);
    personal facts and CV/education stay unmapped."""
    from pipeline.seconvo.human import human_flags
    flags = human_flags(list(conv_ids), messages).assign(role="sender")
    return from_flags(flags, range(1, 6), "human", "none", "seconvo-1.0.0-annotations")


def opus(opus_flags: pd.DataFrame, version: str, labelled_on="") -> pd.DataFrame:
    """Opus flag tables (conv_id, idx, role, c1-c15) from fresh-subagent batches; c13 is dropped."""
    nums = [n for n in range(1, 23) if n != 13 and f"c{n}" in opus_flags.columns]
    return from_flags(opus_flags, nums, "opus", "claude-opus", version, labelled_on)
