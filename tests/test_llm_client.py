"""The LLM client against a local fake OpenAI-compatible server (no GPU, no network): retries, answer checks, cache
keys, resume, and that failures are never cached as answers."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from pipeline import llm_client as L


class Fake:
    """Scripted server: `plan` maps a request counter to (status, body); default is a valid answer."""

    def __init__(self, plan=None, answer=None):
        self.plan, self.answer, self.calls, self.bodies, self.auth = plan or {}, answer, 0, [], []
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                n = len(self.rfile.read(int(self.headers["Content-Length"])))
                with lock:
                    fake.calls += 1
                    k = fake.calls
                status, content = fake.plan.get(k, (200, None))
                if status == 200:
                    content = content if content is not None else json.dumps(fake.answer)
                    out = {"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": 100, "completion_tokens": 20,
                                     "prompt_tokens_details": {"cached_tokens": 80}}}
                    data = json.dumps(out).encode()
                else:
                    data = b"err"
                fake.auth.append(self.headers.get("Authorization"))
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                assert n > 0

        lock = threading.Lock()
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def close(self):
        self.srv.shutdown()


ANSWER = {"verdict": "benign", "score": 3}


def parse(response):
    """A toy answer check: a JSON object with a one-word verdict and an integer score."""
    text = response["choices"][0]["message"]["content"] or ""
    try:
        ans = json.loads(text)
    except json.JSONDecodeError:
        raise L.InvalidAnswer("not JSON") from None
    if not isinstance(ans, dict) or ans.get("verdict") not in ("malicious", "benign") or not isinstance(ans.get("score"), int):
        raise L.InvalidAnswer("bad answer")
    return ans, text


@pytest.fixture
def no_sleep(monkeypatch):
    monkeypatch.setattr(L.time, "sleep", lambda s: None)


def endpoint(url, tmp_path):
    return L.Endpoint(url, "test-key", "m", "rev", activity_file=tmp_path / "act", session=__import__("requests").Session())


def jobs():
    return [L.Job(item_id={"conv_id": 1, "prefix": 3, "run": 1},
                  payload={"messages": [{"role": "user", "content": "toy prompt"}]}, parse=parse)]


def test_retries_then_succeeds_and_caches(tmp_path, no_sleep, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    fake = Fake(plan={1: (503, None), 2: (429, None)}, answer=ANSWER)
    try:
        ep, cache = endpoint(fake.url, tmp_path), L.JsonlCache(tmp_path / "c.jsonl")
        st = L.run_jobs(ep, cache, "ref", "v1", jobs(), workers=1, progress_every=0)
        assert st["done"] == 1 and st["failed"] == 0 and fake.calls == 3
        rec = next(iter(cache.records.values()))
        assert rec["answer"] == ANSWER and rec["usage"] == {"prompt_tokens": 100, "completion_tokens": 20,
                                                                   "cached_tokens": 80}
        assert fake.auth[-1] == "Bearer test-key" and (tmp_path / "act").exists()
        # resume: a second run makes no call
        st2 = L.run_jobs(ep, L.JsonlCache(tmp_path / "c.jsonl"), "ref", "v1", jobs(), workers=1, progress_every=0)
        assert st2["done"] == 0 and fake.calls == 3
    finally:
        fake.close()


def test_invalid_answer_retried_once_then_failure_not_cached(tmp_path, no_sleep, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    bad = json.dumps({**ANSWER, "score": "three"})
    fake = Fake(plan={1: (200, bad), 2: (200, "{not json")}, answer=ANSWER)
    try:
        ep, cache = endpoint(fake.url, tmp_path), L.JsonlCache(tmp_path / "c.jsonl")
        st = L.run_jobs(ep, cache, "ref", "v1", jobs(), workers=1, progress_every=0)
        assert st == {**st, "done": 0, "failed": 1} and fake.calls == 2
        assert not cache.records and (tmp_path / "c.errors.jsonl").exists()
        # the failure is retried on the next run (and now succeeds)
        st2 = L.run_jobs(ep, L.JsonlCache(tmp_path / "c.jsonl"), "ref", "v1", jobs(), workers=1, progress_every=0)
        assert st2["done"] == 1
    finally:
        fake.close()


def test_fatal_4xx_not_retried(tmp_path, no_sleep, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    fake = Fake(plan={1: (400, None)}, answer=ANSWER)
    try:
        ep = endpoint(fake.url, tmp_path)
        with pytest.raises(L.FatalRequest):
            ep.chat({"messages": []})
        assert fake.calls == 1
    finally:
        fake.close()


def test_gives_up_after_max_tries(tmp_path, no_sleep, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    fake = Fake(plan={i: (502, None) for i in range(1, 20)})
    try:
        with pytest.raises(ConnectionError):
            endpoint(fake.url, tmp_path).chat({"messages": []})
        assert fake.calls == L.MAX_TRIES
    finally:
        fake.close()


def test_cache_key_separates_versions_runs_and_items():
    base = {"conv_id": 1, "idx": 2, "run": 1}
    k = L.cache_key("label", "m", "rev", "v1", base)
    assert k == L.cache_key("label", "m", "rev", "v1", dict(base))
    others = [L.cache_key("label", "m", "rev", "v2", base), L.cache_key("label", "m", "rev2", "v1", base),
              L.cache_key("label", "m", "rev", "v1", {**base, "run": 2}),
              L.cache_key("label", "m", "rev", "v1", {**base, "idx": 3}),
              L.cache_key("ref", "m", "rev", "v1", base)]
    assert len({k, *others}) == 6


def test_cache_refuses_duplicates(tmp_path):
    c = L.JsonlCache(tmp_path / "c.jsonl")
    c.add({"key": "a", "x": 1})
    with pytest.raises(KeyError):
        c.add({"key": "a", "x": 2})
    assert len(L.JsonlCache(tmp_path / "c.jsonl").records) == 1
