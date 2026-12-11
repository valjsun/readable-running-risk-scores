"""Part 2: readers. Each message is read once into one probability per concept.

Readers that need no calls are adapters in pipeline/labels.py (Qwen labels, keyword flags, human labels,
Opus flags). This module holds the two OpenAI clients, written to the docs read on 28 Nov 2026
(developers.openai.com: the Decisions guide and create reference, the Responses create reference,
the structured-outputs, GPT-6.2 and reasoning guides, and the pricing page):

- DecisionReader, the design's reader: POST /v1/decisions with gpt-6-luna (the only supported model);
  one call per message, one `predicate` question per concept asked of its role, answers in question
  order as a probability, or a refusal. No sampling or seed settings exist. Input is $0.10 per 1M
  tokens, output is free; per-message calls are too short for prompt caching.
- Gpt62Labeller, the GPT-6.2 labeller for a sample (reader comparison, concrete vs vague): POST
  /v1/responses with gpt-6.2-sol, strict JSON schema, reasoning effort "low" ("none" is rejected),
  store false, no temperature; yes/no answers only. $2 / $0.10 cached / $10 output per 1M tokens.

Both: dry run by default (requests built, tokens and cost estimated, nothing sent); sending needs
send=True and a max_usd budget, checked before every call. Every answer is cached append-only
(pipeline/llm_client.JsonlCache, which refuses duplicates), so a rerun resumes and no message is
read twice. A refused concept is asked once more; if it is still refused it is stored as refused
(p = 0.5 in propagation). The API key is read from OPENAI_API_KEY and sent as the Authorization header
(if it is unset, no header is added).
"""

import hashlib
import json
import math
import os
import random
import time
from datetime import datetime, timezone

import pandas as pd
import requests

from pipeline.llm_client import RETRY_STATUS, JsonlCache, cache_key
from pipeline import concepts as K
from pipeline import labels as L

API = "https://api.openai.com/v1"
DECISION_MODEL, LABELLER_MODEL = "gpt-6-luna", "gpt-6.2-sol"
PRICES = {  # $ per 1M tokens, developers.openai.com/api/docs/pricing and the Decisions guide, 28 Nov 2026
    DECISION_MODEL: {"input": 0.10, "cached": 0.01, "cache_write": 0.125, "output": 0.0},
    LABELLER_MODEL: {"input": 2.00, "cached": 0.10, "cache_write": 2.50, "output": 10.00},
}
MAX_TRIES, TIMEOUT_S = 5, 120
MAX_BAD_SHARE = 0.01        # stop rule: errors, or messages still refused, above 1% of a run's calls
TOKENS_PER_WORD = 1.33      # rough English estimate, used only for cost estimates and the budget guard
DECISION_TOKEN_FACTOR = 1.2  # calibration of the per-question estimate to the 28 Nov counts (DecisionReader)
GPT_TOKEN_FACTOR = 1.2       # measured 1.16x on a 28 Nov GPT-6.2 trial run

FRAMING = ("You will see one message from a professional networking chat (LinkedIn-style outreach). The sender "
           "is the person who started the conversation; the recipient is the other person. This message was "
           "written by the {role}. Judge only what this message itself says or asks. Do not guess the intent of "
           "the whole conversation, and do not judge whether anyone is honest.")
NO_EXAMPLES = (1, 2, 3, 4, 5)   # their examples read as conjunctions ("name AND date of birth"), so none is shown


def question_text(c: K.Concept) -> str:
    """One concept's question, with its counts / doesn't-count examples (not for 1-5)."""
    if c.num in NO_EXAMPLES or not c.counts:
        return c.question
    return f"{c.question} Counts: {c.counts}. Doesn't count: {c.not_counts}."


def prompt_fingerprint(concepts) -> str:
    """Hash of everything that shapes a call; it goes into every label's version."""
    probe = {"framing": FRAMING, "questions": {c.key: question_text(c) for c in K.asked(concepts)}}
    return hashlib.sha256(json.dumps(probe, sort_keys=True).encode()).hexdigest()[:12]


def estimate_tokens(text: str) -> int:
    return int(math.ceil(len(text.split()) * TOKENS_PER_WORD)) + 4


def cost(usage: dict, model: str) -> float:
    """Dollars for one call from its usage block (cached and cache-write tokens are part of input_tokens)."""
    p = PRICES[model]
    details = usage.get("input_tokens_details") or {}
    cached, written = details.get("cached_tokens", 0) or 0, details.get("cache_write_tokens", 0) or 0
    plain = max(usage.get("input_tokens", 0) - cached - written, 0)
    return (plain * p["input"] + cached * p["cached"] + written * p["cache_write"]
            + usage.get("output_tokens", 0) * p["output"]) / 1e6


def post(url: str, body: dict, session=None, sleep=time.sleep):
    """POST with retries on transient statuses; returns (json, request id header)."""
    session = session or requests.Session()
    headers = {"Content-Type": "application/json"}
    if os.environ.get("OPENAI_API_KEY"):
        headers["Authorization"] = f"Bearer {os.environ['OPENAI_API_KEY']}"
    last = None
    for attempt in range(MAX_TRIES):
        try:
            r = session.post(url, json=body, headers=headers, timeout=TIMEOUT_S)
        except requests.RequestException as e:
            last = type(e).__name__
        else:
            if r.status_code == 200:
                return r.json(), r.headers.get("x-request-id", "")
            if r.status_code not in RETRY_STATUS:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            last = f"HTTP {r.status_code}"
        if attempt < MAX_TRIES - 1:
            sleep(min(30.0, 2.0 ** attempt) * (1 + 0.25 * random.random()))
    raise ConnectionError(f"gave up after {MAX_TRIES} tries ({last})")


class _ApiReader:
    """Shared loop: plan, budget, cache, one re-ask for refusals. Subclasses build and parse calls.

    The budget guard is worst-case: before every call and re-ask, the money spent so far (from the API's
    usage counts) plus that call's largest possible cost (estimated input plus the full output allowance)
    must fit under max_usd, so a run never passes its cap. max_usd caps one run() call: to cap a total
    over resumed runs, pass the cap minus spend(), which counts every cached answer and every logged
    failure. A paid answer that cannot be parsed is logged with its usage (the cache's errors file) and
    skipped; a run stops once errors, or messages with a concept still refused, pass max_bad_share of
    its calls (the first one is tolerated)."""
    task = model = prompt_version = ""
    max_output_tokens = 0       # the output allowance per call (0: output is free)
    est_output_tokens = 0       # typical output per call, for dry-run estimates

    def __init__(self, cache_path, concepts, url=API, session=None, sleep=time.sleep):
        self.cache = JsonlCache(cache_path)
        self.concepts, self.url, self.session, self.sleep = list(concepts), url, session, sleep
        self.version = f"{self.prompt_version}-{prompt_fingerprint(self.concepts)}"
        self.extra = {}
        self.failures = {}
        path = self.cache.errors_path
        for line in path.read_text().splitlines() if path.exists() else []:
            if line.strip():
                rec = json.loads(line)
                self.failures.setdefault(rec["key"], []).append(rec)

    def worst_cost(self, role, text, keys) -> float:
        p = PRICES[self.model]
        return (self.estimate(role, text, keys) * p["input"] + self.max_output_tokens * p["output"]) / 1e6

    def key(self, conv_id, idx, run, ask):
        return cache_key(self.task, self.model, "api", self.version,
                         {"conv_id": int(conv_id), "idx": int(idx), "run": int(run), "ask": int(ask)})

    def keys_for(self, r) -> list:
        """The concepts to ask of one item: its ask_keys column if the items have one, else its role's."""
        keys = getattr(r, "ask_keys", None)
        return list(keys) if keys is not None else [c.key for c in K.asked(self.concepts, r.role)]

    def plan(self, items: pd.DataFrame, run=1) -> dict:
        """Dry run: how many calls are still to make and what they would roughly cost."""
        todo = [r for r in items.itertuples() if self.key(r.conv_id, r.idx, run, 1) not in self.cache]
        tokens = sum(self.estimate(r.role, r.text, self.keys_for(r)) for r in todo)
        p = PRICES[self.model]
        return {"calls": len(todo), "cached": len(items) - len(todo), "est_input_tokens": tokens,
                "est_usd": round((tokens * p["input"] + len(todo) * self.est_output_tokens * p["output"]) / 1e6, 4),
                "worst_usd": round((tokens * p["input"] + len(todo) * self.max_output_tokens * p["output"]) / 1e6, 4)}

    def spend(self, versions=None) -> float:
        """Dollars spent on this cache's calls so far (answers and logged failures), from the usage counts;
        versions: only records of these prompt versions."""
        total = 0.0
        for rec in list(self.cache.records.values()) + [f for fs in self.failures.values() for f in fs]:
            if versions is not None and rec.get("prompt_version") not in versions:
                continue
            u = rec.get("usage") or {}
            for part in ([u["first"], u["reask"]] if "first" in u else [u]):
                total += cost(part, rec.get("model") or self.model)
        return total

    def log_failure(self, key, r, run, ask, usage, rid, err):
        rec = {"key": key, "task": self.task, "model": self.model, "prompt_version": self.version,
               "conv_id": int(r.conv_id), "idx": int(r.idx), "run": run, "ask": ask, "usage": usage,
               "request_id": rid, "error": f"{type(err).__name__}: {str(err)[:200]}",
               "ts": datetime.now(timezone.utc).isoformat(), **self.extra}
        self.cache.error(rec)
        self.failures.setdefault(key, []).append(rec)

    def run(self, items: pd.DataFrame, send=False, max_usd=None, run=1, retry_failed=False,
            max_bad_share=MAX_BAD_SHARE) -> dict:
        """Label every item not yet cached (nor logged as failed, unless retry_failed). Without send=True
        and max_usd this only plans."""
        if not send:
            return {"sent": False, **self.plan(items, run)}
        if max_usd is None:
            raise ValueError("sending needs a max_usd budget")
        n = {"spent": 0.0, "done": 0, "calls": 0, "errors": 0, "refused": 0}

        def out(stopped):
            return {"sent": True, "stopped": stopped, "calls_done": n["done"], "calls": n["calls"],
                    "errors": n["errors"], "messages_with_refusals": n["refused"], "usd": round(n["spent"], 6)}

        def too_many(count, of):
            return count > max(1, max_bad_share * of)

        for r in items.itertuples():
            k1 = self.key(r.conv_id, r.idx, run, 1)
            if k1 in self.cache:
                pending = self.cache.records[k1].get("reask_pending") or []
                k2 = self.key(r.conv_id, r.idx, run, 2)
                if not pending or k2 in self.cache or (k2 in self.failures and not retry_failed):
                    continue
                # a re-ask that an earlier run's budget stopped: ask only the refused concepts, as ask 2
                if n["spent"] + self.worst_cost(r.role, r.text, pending) > max_usd:
                    return out("budget")
                resp2, rid2 = self.request(r.role, r.text, pending)
                usage2 = resp2.get("usage", {})
                n["spent"] += cost(usage2, self.model)
                n["calls"] += 1
                try:
                    again = self.parse(resp2, pending)
                except ValueError as e:
                    self.log_failure(k2, r, run, 2, usage2, rid2, e)
                    n["errors"] += 1
                    if too_many(n["errors"], n["calls"]):
                        return out("errors")
                    continue
                self.cache.add({"key": k2, "task": self.task, "model": self.model,
                                "response_model": resp2.get("model", ""), "prompt_version": self.version,
                                "conv_id": int(r.conv_id), "idx": int(r.idx), "run": run, "role": r.role,
                                "answer": {k: again.get(k) for k in pending}, "n_asks": {k: 2 for k in pending},
                                "usage": usage2, "request_id": rid2, "reask_of": k1,
                                "ts": datetime.now(timezone.utc).isoformat(), **self.extra})
                continue
            if k1 in self.failures and not retry_failed:
                continue
            keys = self.keys_for(r)
            if n["spent"] + self.worst_cost(r.role, r.text, keys) > max_usd:
                return out("budget")
            resp, rid = self.request(r.role, r.text, keys)
            usage, model = resp.get("usage", {}), resp.get("model", "")
            n["spent"] += cost(usage, self.model)
            n["calls"] += 1
            try:
                answer = self.parse(resp, keys)
            except ValueError as e:
                self.log_failure(k1, r, run, 1, usage, rid, e)
                n["errors"] += 1
                if too_many(n["errors"], n["calls"]):
                    return out("errors")
                continue
            refused = [k for k, v in answer.items() if v is None]
            asks, stop, pending = {k: 1 for k in keys}, None, []
            if refused:                                  # one re-ask, for the refused concepts only
                if n["spent"] + self.worst_cost(r.role, r.text, refused) > max_usd:
                    stop, pending = "budget", refused    # keep the paid answer; the re-ask resumes later
                else:
                    resp2, rid2 = self.request(r.role, r.text, refused)
                    usage2 = resp2.get("usage", {})
                    n["spent"] += cost(usage2, self.model)
                    n["calls"] += 1
                    for k in refused:
                        asks[k] = 2
                    try:
                        again = self.parse(resp2, refused)
                    except ValueError as e:              # logged with its usage; the refusals stay refused
                        self.log_failure(k1, r, run, 2, usage2, rid2, e)
                        n["errors"] += 1
                    else:
                        usage = {"first": usage, "reask": usage2}
                        for k in refused:
                            answer[k] = again.get(k)
            n["refused"] += any(v is None for v in answer.values())
            self.cache.add({"key": k1, "task": self.task, "model": self.model,
                            "response_model": model, "prompt_version": self.version, "conv_id": int(r.conv_id),
                            "idx": int(r.idx), "run": run, "role": r.role, "answer": answer, "n_asks": asks,
                            "usage": usage, "request_id": rid, "ts": datetime.now(timezone.utc).isoformat(),
                            **({"reask_pending": pending} if pending else {}), **self.extra})
            n["done"] += 1
            if stop:
                return out(stop)
            if too_many(n["errors"], n["calls"]):
                return out("errors")
            if too_many(n["refused"], n["done"]):
                return out("refusals")
        return out(None)

    def labels(self, source: str, run=1) -> pd.DataFrame:
        """The cached answers of one run as a labels table (None = still refused after the re-ask): only this
        reader's records (task, model, prompt version), so a shared or reused cache file cannot mix readers."""
        rows = []
        mine = [rec for rec in self.cache.records.values()
                if rec["run"] == run and rec["prompt_version"] == self.version
                and rec.get("task") == self.task and rec.get("model") == self.model]
        second = {rec["reask_of"]: rec for rec in mine if rec.get("reask_of")}
        for rec in mine:
            if rec.get("reask_of"):
                continue
            rec = dict(rec, answer=dict(rec["answer"]), n_asks=dict(rec["n_asks"]))
            if rec["key"] in second:                     # a resumed re-ask replaces the refused answers
                rec["answer"].update(second[rec["key"]]["answer"])
                rec["n_asks"].update(second[rec["key"]]["n_asks"])
            for k, v in rec["answer"].items():
                rows.append({"conv_id": rec["conv_id"], "idx": rec["idx"], "role": rec["role"], "concept": k,
                             "p": float("nan") if v is None else float(v), "refused": v is None,
                             "source": source, "model": rec.get("response_model") or self.model,
                             "version": rec["prompt_version"], "n_asks": rec["n_asks"][k],
                             "labelled_on": rec["ts"][:10]})
        return L.make(rows)


class DecisionReader(_ApiReader):
    """Input counts measured on 28 Nov 2026 (repeat test, 30 calls) grow with the number of questions:
    about 3,741 tokens per sender call (18 questions) and 686 per recipient call (3), so the estimate
    counts the framing and the message once per question, plus each question, times DECISION_TOKEN_FACTOR.
    On those 30 calls it matches recipient calls (0.98x) and over-estimates sender calls (1.35x), so the
    budget guard errs on the safe side; prices for a full pass use the measured counts per role instead."""
    task, model, prompt_version = "decision", DECISION_MODEL, "d1"

    def body(self, role, text, keys) -> dict:
        by = K.by_key(self.concepts)
        return {"model": self.model,
                "input": [{"role": "developer", "content": FRAMING.format(role=role)},
                          {"role": "user", "content": text}],
                "questions": [{"type": "predicate", "name": k, "instructions": question_text(by[k])} for k in keys]}

    def estimate(self, role, text, keys=None) -> int:
        keys = keys if keys is not None else [c.key for c in K.asked(self.concepts, role)]
        b = self.body(role, text, keys)
        per_question = estimate_tokens(FRAMING) + estimate_tokens(text)
        tokens = sum(per_question + estimate_tokens(q["instructions"]) for q in b["questions"])
        return int(math.ceil(tokens * DECISION_TOKEN_FACTOR))

    def request(self, role, text, keys):
        return post(f"{self.url}/decisions", self.body(role, text, keys), self.session, self.sleep)

    def parse(self, resp, keys):
        return parse_decision(resp, keys)


def parse_decision(resp: dict, keys) -> dict:
    """{concept key: probability, or None if refused}; answers come back in question order."""
    answers = resp.get("answers", [])
    if len(answers) != len(keys):
        raise ValueError(f"{len(answers)} answers for {len(keys)} questions")
    out = {}
    for k, a in zip(keys, answers):
        if a.get("name") not in (k, None):
            raise ValueError(f"answer {a.get('name')!r} where {k!r} was expected")
        try:
            out[k] = None if a.get("type") == "refusal" else float(a["probability"])
        except (KeyError, TypeError) as e:
            raise ValueError(f"answer for {k!r} has no probability") from e
    return out


class Gpt62Labeller(_ApiReader):
    """effort: GPT-6.2's reasoning effort ("low" by default; "none" is rejected by the API). It goes into
    the request, the label version (so each effort has its own cache keys) and every cache record."""
    task, model, prompt_version = "gpt62", LABELLER_MODEL, "g1"
    max_output_tokens = 4000

    def __init__(self, cache_path, concepts, effort="low", **kw):
        super().__init__(cache_path, concepts, **kw)
        self.effort = effort
        self.version = f"{self.prompt_version}-{effort}-{prompt_fingerprint(self.concepts)}"
        self.extra = {"reasoning_effort": effort}
        # typical output per call, measured on the 28 Nov trial runs: 83 tokens at "low", 152 at "medium" (max 316);
        # 1,000 for any effort not yet measured
        self.est_output_tokens = {"low": 100, "medium": 160}.get(effort, 1000)

    def schema(self, keys) -> dict:
        return {"type": "object", "properties": {k: {"type": "boolean"} for k in keys},
                "required": list(keys), "additionalProperties": False}

    def instructions(self, role, keys) -> str:
        by = K.by_key(self.concepts)
        qs = "\n".join(f"- {k}: {question_text(by[k])}" for k in keys)
        return (f"{FRAMING.format(role=role)}\n\nAnswer each question with true (yes) or false (no), about "
                f"this message only.\n\n{qs}")

    def body(self, role, text, keys) -> dict:
        # stable instructions first, as a developer message, so they are eligible for prompt caching
        return {"model": self.model,
                "input": [{"role": "developer", "content": self.instructions(role, keys)},
                          {"role": "user", "content": f"Message:\n<<<\n{text}\n>>>"}],
                "reasoning": {"effort": self.effort},
                "text": {"format": {"type": "json_schema", "name": f"concepts_{role}", "strict": True,
                                    "schema": self.schema(keys)}},
                "store": False, "max_output_tokens": self.max_output_tokens}

    def estimate(self, role, text, keys=None) -> int:
        keys = keys if keys is not None else [c.key for c in K.asked(self.concepts, role)]
        tokens = estimate_tokens(self.instructions(role, keys)) + estimate_tokens(text)
        return int(math.ceil(tokens * GPT_TOKEN_FACTOR))

    def request(self, role, text, keys):
        return post(f"{self.url}/responses", self.body(role, text, keys), self.session, self.sleep)

    def parse(self, resp, keys):
        return parse_responses(resp, keys)


def parse_responses(resp: dict, keys) -> dict:
    """{concept key: 1.0 / 0.0, or None for all keys if the model refused}. Incomplete answers raise."""
    if resp.get("status") == "incomplete":
        raise ValueError(f"incomplete response: {(resp.get('incomplete_details') or {}).get('reason')}")
    text = resp.get("output_text")
    for item in resp.get("output", []):
        for part in item.get("content", []) if item.get("type") == "message" else []:
            if part.get("type") == "refusal":
                return {k: None for k in keys}
            if part.get("type") == "output_text" and text is None:
                text = part.get("text")
    if text is None:
        raise ValueError("no output text")
    answer = json.loads(text)
    if not isinstance(answer, dict) or set(answer) != set(keys) or not all(isinstance(v, bool) for v in answer.values()):
        raise ValueError("answer does not match the schema")
    return {k: float(answer[k]) for k in keys}


def repeat_answers(reader: _ApiReader, items: pd.DataFrame, runs=(1, 2, 3)) -> dict:
    """The plan's repeat test, from cached runs: {(conv_id, idx, concept): [p per run]} and whether any vary."""
    seen = {}
    for rec in reader.cache.records.values():
        if rec["run"] in runs and ((items.conv_id == rec["conv_id"]) & (items.idx == rec["idx"])).any():
            for k, v in rec["answer"].items():
                seen.setdefault((rec["conv_id"], rec["idx"], k), {})[rec["run"]] = v
    vary = any(len({v for v in d.values()}) > 1 for d in seen.values())
    return {"answers": seen, "answers_vary": vary}
