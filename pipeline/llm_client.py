"""A small client for an OpenAI-compatible chat endpoint (vLLM), with retries, answer checks and an append-only
on-disk cache, so every run is resumable and no call is made twice.

- Cache: one JSONL file per task under data/seconvo/llm_cache/. A record is written only for a call that
  returned a valid answer; its key is a hash of (task, model, revision, prompt version and the item's id). On
  start the cache is read and every key already there is skipped. Failed calls go to <task>.errors.jsonl and
  are retried on the next run. pipeline/reader.py uses the same cache class and key for its OpenAI calls.
- Retries: network errors and HTTP 408/409/425/429/5xx/52x back off exponentially (up to MAX_TRIES tries).
  Other 4xx responses are not retried (a malformed request won't fix itself). An answer its parser rejects is
  retried once (INVALID_TRIES), then logged as a failure. Nothing is filled in.
- Activity marker: every successful call touches data/runpod/last_activity, which the pod watchdog
  (pipeline/qwen_pod.py) reads to decide whether the pod is idle.
"""

import hashlib
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import requests

RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524}
MAX_TRIES = 5
INVALID_TRIES = 2
TIMEOUT_S = 95  # under Cloudflare's 100 s limit on the RunPod proxy


class FatalRequest(Exception):
    """A request the server rejected for a reason a retry won't fix."""


class InvalidAnswer(Exception):
    """The answer could not be read (wrong format or missing log-probabilities)."""


@dataclass
class Endpoint:
    base_url: str          # e.g. https://<pod>-8000.proxy.runpod.net
    api_key: str
    model: str             # served model name
    revision: str          # weights revision, part of every cache key
    activity_file: Path | None = None
    session: requests.Session = field(default_factory=requests.Session, repr=False)

    def chat(self, payload: dict, sleep=None) -> dict:
        """POST /v1/chat/completions with retries; returns the parsed JSON response."""
        sleep = sleep or time.sleep  # looked up at call time, so tests can patch it
        url = self.base_url.rstrip("/") + "/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        body = {"model": self.model, **payload}
        last = None
        for attempt in range(MAX_TRIES):
            try:
                r = self.session.post(url, json=body, headers=headers, timeout=TIMEOUT_S)
            except requests.RequestException as e:
                last = f"{type(e).__name__}"
            else:
                if r.status_code == 200:
                    return r.json()
                if r.status_code not in RETRY_STATUS:
                    raise FatalRequest(f"HTTP {r.status_code}: {r.text[:300]}")
                last = f"HTTP {r.status_code}"
            if attempt < MAX_TRIES - 1:
                sleep(min(30.0, 2.0 ** attempt) * (1 + 0.25 * random.random()))
        raise ConnectionError(f"gave up after {MAX_TRIES} tries ({last})")

    def touch(self):
        if self.activity_file is not None:
            self.activity_file.parent.mkdir(parents=True, exist_ok=True)
            self.activity_file.touch()


def cache_key(task: str, model: str, revision: str, prompt_version: str, item_id: dict) -> str:
    blob = json.dumps({"task": task, "model": model, "revision": revision, "prompt_version": prompt_version,
                       **item_id}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


class JsonlCache:
    """Append-only JSONL store of successful calls, keyed by `key`. Thread-safe appends."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.errors_path = self.path.with_suffix(".errors.jsonl")
        self.records = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.records[rec["key"]] = rec
        self._lock = threading.Lock()

    def __contains__(self, key):
        return key in self.records

    def add(self, rec: dict):
        with self._lock:
            if rec["key"] in self.records:
                raise KeyError(f"duplicate cache key {rec['key'][:12]}")
            with self.path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
                f.flush()
            self.records[rec["key"]] = rec

    def error(self, rec: dict):
        with self._lock:
            with self.errors_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")


def usage_of(response: dict) -> dict:
    u = response.get("usage") or {}
    details = u.get("prompt_tokens_details") or {}
    return {"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
            "cached_tokens": details.get("cached_tokens")}


@dataclass
class Job:
    """One call: an id (conv_id, idx, prefix, run, ...), its payload, and how to read the answer."""
    item_id: dict
    payload: dict
    parse: object          # callable(response) -> (answer, raw_text); raises InvalidAnswer


def run_jobs(endpoint: Endpoint, cache: JsonlCache, task: str, prompt_version: str, jobs, workers=32,
             progress_every=500, log=print) -> dict:
    """Run the jobs not already cached, in parallel. Returns counts. Records hold the answer, raw text,
    token usage, latency, finish reason and attempt count."""
    todo = []
    for j in jobs:
        k = cache_key(task, endpoint.model, endpoint.revision, prompt_version, j.item_id)
        if k not in cache:
            todo.append((k, j))
    if len({k for k, _ in todo}) != len(todo):
        raise ValueError("two jobs share a cache key")
    stats = {"cached": len(jobs) - len(todo) if hasattr(jobs, "__len__") else None, "done": 0, "failed": 0}

    def one(k, j):
        t0 = time.time()
        for attempt in range(INVALID_TRIES):
            resp = endpoint.chat(j.payload)
            try:
                ans, raw = j.parse(resp)
            except InvalidAnswer as e:
                err = str(e)
                continue
            endpoint.touch()
            return {"key": k, "task": task, "prompt_version": prompt_version, "model": endpoint.model,
                    "revision": endpoint.revision, **j.item_id, "answer": ans, "raw": raw,
                    "finish_reason": resp["choices"][0].get("finish_reason"), "usage": usage_of(resp),
                    "latency_s": round(time.time() - t0, 3), "invalid_retries": attempt, "ts": time.time()}
        raise InvalidAnswer(err)

    t_start = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(one, k, j): (k, j) for k, j in todo}
        for n, f in enumerate(as_completed(futs), 1):
            k, j = futs[f]
            try:
                cache.add(f.result())
                stats["done"] += 1
            except (InvalidAnswer, FatalRequest, ConnectionError) as e:
                stats["failed"] += 1
                cache.error({"key": k, "task": task, **j.item_id, "error": f"{type(e).__name__}: {e}"[:500],
                             "ts": time.time()})
            if progress_every and n % progress_every == 0:
                rate = n / max(time.time() - t_start, 1e-9)
                log(f"  {task}: {n}/{len(todo)} calls ({rate:.1f}/s), failed {stats['failed']}", flush=True)
    stats["wall_s"] = round(time.time() - t_start, 1)
    return stats
