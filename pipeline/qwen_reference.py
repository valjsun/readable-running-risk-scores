"""Qwen3-14B reading whole transcripts with the SEConvo paper's Table 11 prompt (pipeline/prompts.py): the
open-model full-transcript references. Needs a GPU server: pipeline/qwen_pod.py starts one on RunPod.

Zero-shot ("ref0") and two-shot ("ref2"). The two examples, one malicious and one benign, are drawn with seed 0
from the 40 human-labelled training conversations of the downloaded data, by conversation id, and shown in a
seeded random order; no conversation text is stored in the code. (The draw gives training conversations 1024
and 1034.) The answer is constrained to one word (malicious / benign); P(malicious) comes from the first answer
token's raw top log-probabilities (prompts.p_malicious).

  test: every prefix k = 1..n of every conversation (the end and 5 messages are two of them)
  train: the end and the first 5 messages only, for a threshold tuned on training data (the two examples are
         left out of the two-shot training runs)

The endpoint is the pod recorded in data/runpod/ by pipeline/qwen_pod.py; QWEN_BASE_URL and QWEN_API_KEY point
it at another OpenAI-compatible server instead, which must serve the same model and revision.

Run:  python -m pipeline.qwen_reference plan                    (offline: call counts and the two examples' ids)
      python -m pipeline.qwen_reference run [--workers 48]
      python -m pipeline.qwen_reference table                   (offline: -> data/seconvo/reference_llm.parquet)
"""

import argparse
import os

import numpy as np
import pandas as pd

from pipeline import prompts as P
from pipeline import qwen_pod as R
from pipeline.llm_client import Endpoint, InvalidAnswer, JsonlCache, Job, run_jobs
from pipeline.seconvo import views as V
from pipeline.seconvo.paths import DATA, LLM_CACHE, PREFIX, SEED

PROMPT_VERSION = "paper-table11"
TASKS = {"ref0": 0, "ref2": 2}
REFERENCE = DATA / "reference_llm.parquet"


def endpoint() -> Endpoint:
    """The vLLM server: QWEN_BASE_URL / QWEN_API_KEY if set, else the pod recorded by pipeline/qwen_pod.py."""
    if os.environ.get("QWEN_BASE_URL"):
        return Endpoint(os.environ["QWEN_BASE_URL"], os.environ.get("QWEN_API_KEY", ""), R.SERVED_NAME, R.REVISION)
    st = R.load_state()
    return Endpoint(st["endpoint"], R.api_key(), R.SERVED_NAME, R.REVISION, activity_file=R.ACTIVITY)


def two_shot_examples(conv: pd.DataFrame, seed=SEED) -> list:
    """[(conv_id, label word)] for one malicious and one benign conversation from the human-labelled
    training conversations, in a seeded random order."""
    ann = conv[(conv.split == "train") & conv.human_labelled].sort_values("conv_id")
    rng = np.random.default_rng(seed)
    mal = int(rng.choice(ann.conv_id[ann.label == 1].to_numpy()))
    ben = int(rng.choice(ann.conv_id[ann.label == 0].to_numpy()))
    ex = [(mal, "malicious"), (ben, "benign")]
    return [ex[i] for i in rng.permutation(2)]


def conversation_text(msgs: pd.DataFrame, conv_id: int, k=None) -> str:
    m = msgs[msgs.conv_id == conv_id].sort_values("idx")
    if k is not None:
        m = m[m.idx < k]
    return P.format_conversation(zip(m.name, m.text))


def prefix_plan(conv: pd.DataFrame, exclude=()) -> list:
    """[(conv_id, k)]: every prefix of the test conversations; the end and PREFIX for train ones."""
    plan = []
    for r in conv.itertuples(index=False):
        if r.split == "test":
            plan += [(int(r.conv_id), k) for k in range(1, int(r.n_messages) + 1)]
        elif r.split == "train" and int(r.conv_id) not in exclude:
            plan += sorted({(int(r.conv_id), min(PREFIX, int(r.n_messages))), (int(r.conv_id), int(r.n_messages))})
    return plan


def parse_reference(resp: dict):
    c = resp["choices"][0]
    verdict = (c["message"]["content"] or "").strip().lower()
    if verdict not in P.CHOICES:
        raise InvalidAnswer(f"verdict {verdict[:20]!r}")
    lp = (c.get("logprobs") or {}).get("content") or []
    if not lp:
        raise InvalidAnswer("no logprobs")
    p = P.p_malicious(lp[0]["top_logprobs"])
    return {"verdict": verdict, "p_malicious": p, "first_token": lp[0]["token"]}, c["message"]["content"]


def reference_payload(conv_text: str, examples_text=()) -> dict:
    return {"messages": P.reference_messages(conv_text, examples_text), "temperature": 0, "seed": SEED,
            "max_tokens": 5, "structured_outputs": {"choice": P.CHOICES}, "logprobs": True, "top_logprobs": 20,
            "chat_template_kwargs": {"enable_thinking": False}}


def jobs_for(task, conv, msgs):
    examples = two_shot_examples(conv) if TASKS[task] == 2 else []
    ex_text = [(conversation_text(msgs, cid), lab) for cid, lab in examples]
    plan = prefix_plan(conv, exclude={cid for cid, _ in examples})
    return [Job(item_id={"conv_id": cid, "prefix": k, "run": 1},
                payload=reference_payload(conversation_text(msgs, cid, k), ex_text), parse=parse_reference)
            for cid, k in plan]


def cache_for(task) -> JsonlCache:
    return JsonlCache(LLM_CACHE / f"{task}.jsonl")


def table(conv) -> pd.DataFrame:
    rows = []
    n = conv.set_index("conv_id").n_messages
    for task in TASKS:
        for r in cache_for(task).records.values():
            rows.append({"task": task, "conv_id": r["conv_id"], "prefix": r["prefix"],
                         "is_end": r["prefix"] == int(n[r["conv_id"]]), "verdict": r["answer"]["verdict"],
                         "p_malicious": r["answer"]["p_malicious"], **{f"usage_{k}": v for k, v in r["usage"].items()}})
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["run", "table", "plan"])
    p.add_argument("--workers", type=int, default=48)
    a = p.parse_args(argv)
    conv, msgs = V.load()
    if a.cmd == "plan":
        for task in TASKS:
            print(task, len(jobs_for(task, conv, msgs)), "calls; examples:", two_shot_examples(conv) if TASKS[task] else "-")
    elif a.cmd == "run":
        ep = endpoint()
        for task in TASKS:
            stats = run_jobs(ep, cache_for(task), task, PROMPT_VERSION, jobs_for(task, conv, msgs), workers=a.workers)
            print(f"  {task}: {stats}", flush=True)
    else:
        t = table(conv)
        t.to_parquet(REFERENCE, index=False)
        print(f"  {len(t)} reference answers -> {REFERENCE.name}; missing P: {int(t.p_malicious.isna().sum())}")


if __name__ == "__main__":
    main()
