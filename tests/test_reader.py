"""The two OpenAI clients against a local fake server (no network, no key, no cost)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd
import pytest
import requests

from pipeline import concepts as K
from pipeline import labels as L
from pipeline import reader as RD

B = K.concept_set("B")


class Fake:
    """Answers /decisions and /responses; `refuse` names concepts refused on the first ask of a message."""

    def __init__(self, refuse=(), refuse_always=(), gpt_refusal=False, malformed=False):
        self.bodies, self.auth = [], []
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.bodies.append((self.path, body))
                fake.auth.append(self.headers.get("Authorization"))
                if self.path.endswith("/decisions"):
                    first = len(body["questions"]) > 2          # a re-ask carries only the refused questions
                    answers = []
                    for q in body["questions"]:
                        if q["name"] in refuse_always or (q["name"] in refuse and first):
                            answers.append({"type": "refusal", "name": q["name"]})
                        else:
                            answers.append({"type": "predicate", "name": q["name"], "probability": 0.25})
                    if malformed:
                        answers = answers[:-1]                  # one answer short: cannot be parsed
                    out = {"model": "gpt-6-luna", "answers": answers,
                           "usage": {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 0,
                                     "cache_write_tokens": 0}, "output_tokens": 0}}
                else:
                    keys = list(body["text"]["format"]["schema"]["properties"])
                    content = ([{"type": "refusal", "refusal": "no"}] if gpt_refusal else
                               [{"type": "output_text", "text": json.dumps({k: k == "c01" for k in keys})}])
                    out = {"id": "resp_1", "model": "gpt-6.2-sol", "status": "completed",
                           "output": [{"type": "message", "content": content}],
                           "usage": {"input_tokens": 2000, "input_tokens_details": {"cached_tokens": 1000,
                                     "cache_write_tokens": 0}, "output_tokens": 300,
                                     "output_tokens_details": {"reasoning_tokens": 200}}}
                data = json.dumps(out).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("x-request-id", "req_test")
                self.end_headers()
                self.wfile.write(data)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def close(self):
        self.srv.shutdown()


def local_session():
    s = requests.Session()
    s.trust_env = False                    # never through the proxy: the fake server is local
    return s


def items():
    return pd.DataFrame({"conv_id": [1, 1, 2], "idx": [0, 1, 0], "role": ["sender", "recipient", "sender"],
                         "text": ["hello there", "who are you", "please send the form"]})


@pytest.fixture(autouse=True)
def no_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


def test_decision_request_shape(tmp_path):
    r = RD.DecisionReader(tmp_path / "d.jsonl", B)
    keys = [c.key for c in K.asked(B, "sender")]
    body = r.body("sender", "hi", keys)
    assert body["model"] == "gpt-6-luna" and [q["name"] for q in body["questions"]] == keys
    assert {q["type"] for q in body["questions"]} == {"predicate"} and K.key(13) not in keys
    assert body["input"][0]["role"] == "developer" and "written by the sender" in body["input"][0]["content"]


def test_parse_decision():
    resp = {"answers": [{"type": "predicate", "name": "c01", "probability": 0.9}, {"type": "refusal", "name": "c02"}]}
    assert RD.parse_decision(resp, ["c01", "c02"]) == {"c01": 0.9, "c02": None}
    with pytest.raises(ValueError):
        RD.parse_decision(resp, ["c01"])
    with pytest.raises(ValueError):
        RD.parse_decision(resp, ["c02", "c01"])


def test_dry_run_sends_nothing_and_sending_needs_a_budget(tmp_path):
    fake = Fake()
    try:
        r = RD.DecisionReader(tmp_path / "d.jsonl", B, url=fake.url, session=local_session())
        plan = r.run(items())
        assert plan["sent"] is False and plan["calls"] == 3 and plan["est_usd"] > 0 and fake.bodies == []
        with pytest.raises(ValueError):
            r.run(items(), send=True)
    finally:
        fake.close()


def test_decision_run_reasks_refusals_once_caches_and_resumes(tmp_path):
    fake = Fake(refuse={"c02"}, refuse_always={"c03"})
    try:
        r = RD.DecisionReader(tmp_path / "d.jsonl", B, url=fake.url, session=local_session(), sleep=lambda s: None)
        out = r.run(items(), send=True, max_usd=1.0)
        assert out["calls_done"] == 3 and out["usd"] > 0
        reasks = [b for p, b in fake.bodies if len(b["questions"]) < 3]
        assert len(reasks) == 2 and all({q["name"] for q in b["questions"]} == {"c02", "c03"} for b in reasks)
        lab = r.labels("decision")
        L.validate(lab, items(), B)
        c2 = lab[(lab.concept == "c02") & (lab.conv_id == 1) & (lab.idx == 0)].iloc[0]
        c3 = lab[(lab.concept == "c03") & (lab.conv_id == 1) & (lab.idx == 0)].iloc[0]
        assert (c2.p, c2.refused, c2.n_asks) == (0.25, False, 2) and c3.refused and c3.n_asks == 2
        assert set(fake.auth) == {None}                     # no key in the session: the proxy adds it
        n = len(fake.bodies)
        assert r.run(items(), send=True, max_usd=1.0)["calls_done"] == 0 and len(fake.bodies) == n
    finally:
        fake.close()


def test_budget_guard_stops_before_calling(tmp_path):
    fake = Fake()
    try:
        r = RD.DecisionReader(tmp_path / "d.jsonl", B, url=fake.url, session=local_session())
        out = r.run(items(), send=True, max_usd=1e-9)
        assert out["stopped"] == "budget" and fake.bodies == []
    finally:
        fake.close()


def test_gpt62_request_shape_and_parsing(tmp_path):
    g = RD.Gpt62Labeller(tmp_path / "g.jsonl", B)
    keys = [c.key for c in K.asked(B, "recipient")]
    body = g.body("recipient", "who are you", keys)
    fmt = body["text"]["format"]
    assert body["model"] == "gpt-6.2-sol" and body["reasoning"] == {"effort": "low"} and body["store"] is False
    assert fmt["strict"] is True and fmt["schema"]["required"] == keys and fmt["schema"]["additionalProperties"] is False
    assert "temperature" not in body and body["input"][0]["role"] == "developer"
    ok = {"status": "completed", "output": [{"type": "message", "content": [
        {"type": "output_text", "text": json.dumps({k: True for k in keys})}]}]}
    assert RD.parse_responses(ok, keys) == {k: 1.0 for k in keys}
    refusal = {"status": "completed", "output": [{"type": "message", "content": [{"type": "refusal", "refusal": "no"}]}]}
    assert RD.parse_responses(refusal, keys) == {k: None for k in keys}
    with pytest.raises(ValueError):
        RD.parse_responses({"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}, keys)
    with pytest.raises(ValueError):
        RD.parse_responses({"output_text": json.dumps({"c14": True}), "output": []}, keys)


def test_gpt62_run_and_cost(tmp_path):
    fake = Fake(gpt_refusal=False)
    try:
        g = RD.Gpt62Labeller(tmp_path / "g.jsonl", B, url=fake.url, session=local_session())
        out = g.run(items(), send=True, max_usd=1.0)
        lab = g.labels("gpt62")
        L.validate(lab, items(), B)
        assert set(lab[lab.concept == "c01"].p) == {1.0} and set(lab[lab.concept == "c02"].p) == {0.0}
        # 1,000 plain input at $2, 1,000 cached at $0.10, 300 output at $10, per 1M tokens, per call
        assert out["usd"] == pytest.approx(3 * (1000 * 2 + 1000 * 0.1 + 300 * 10) / 1e6, abs=1e-4)
    finally:
        fake.close()


def test_effort_goes_into_the_request_version_and_records(tmp_path):
    fake = Fake()
    try:
        low = RD.Gpt62Labeller(tmp_path / "low.jsonl", B)
        med = RD.Gpt62Labeller(tmp_path / "med.jsonl", B, effort="medium", url=fake.url, session=local_session())
        assert low.body("sender", "hi", ["c01"])["reasoning"] == {"effort": "low"}
        assert med.body("sender", "hi", ["c01"])["reasoning"] == {"effort": "medium"}
        assert "-medium-" in med.version and low.version != med.version
        assert low.key(1, 0, 1, 1) != med.key(1, 0, 1, 1)           # each effort has its own cache keys
        med.run(items().head(1), send=True, max_usd=1.0)
        assert [r["reasoning_effort"] for r in med.cache.records.values()] == ["medium"]
    finally:
        fake.close()


def test_worst_case_guard_never_passes_the_cap(tmp_path):
    """Each GPT call could cost its full 4,000-token output allowance (about $0.04), so with a $0.05 cap
    the third call is not made even though the first two cost only about $0.005 each."""
    fake = Fake()
    try:
        g = RD.Gpt62Labeller(tmp_path / "g.jsonl", B, url=fake.url, session=local_session())
        out = g.run(items(), send=True, max_usd=0.05)
        assert out["stopped"] == "budget" and out["calls_done"] == 2 and len(fake.bodies) == 2
        assert out["usd"] <= 0.05
        assert g.plan(items())["worst_usd"] > g.plan(items())["est_usd"]
    finally:
        fake.close()


def test_key_is_sent_only_if_set(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    fake = Fake()
    try:
        RD.DecisionReader(tmp_path / "d.jsonl", B, url=fake.url, session=local_session()).run(
            items().head(1), send=True, max_usd=1.0)
        assert fake.auth == ["Bearer sk-test"]
    finally:
        fake.close()


def test_spend_carries_over_resumed_runs_so_a_total_cap_holds(tmp_path):
    fake = Fake()
    try:
        g = RD.Gpt62Labeller(tmp_path / "g.jsonl", B, url=fake.url, session=local_session())
        cap = 0.05
        first = g.run(items().head(1), send=True, max_usd=cap)
        assert first["calls_done"] == 1 and g.spend() == pytest.approx(first["usd"])
        again = RD.Gpt62Labeller(tmp_path / "g.jsonl", B, url=fake.url, session=local_session())
        assert again.spend() == pytest.approx(first["usd"])            # read back from the cache
        out = again.run(items(), send=True, max_usd=cap - again.spend())
        assert out["stopped"] == "budget" and again.spend() <= cap
        assert again.spend(versions={"other"}) == 0.0
    finally:
        fake.close()


def test_unparseable_paid_answers_are_logged_counted_and_stop_the_run(tmp_path):
    fake = Fake(malformed=True)
    try:
        r = RD.DecisionReader(tmp_path / "d.jsonl", B, url=fake.url, session=local_session())
        out = r.run(items(), send=True, max_usd=1.0)
        assert out["stopped"] == "errors" and out["errors"] == 2 and out["calls_done"] == 0
        log = [json.loads(x) for x in (tmp_path / "d.errors.jsonl").read_text().splitlines()]
        assert len(log) == 2 and all(rec["usage"]["input_tokens"] == 1000 for rec in log)
        assert r.spend() == pytest.approx(2 * 1000 * 0.10 / 1e6)          # paid, so counted
        n = len(fake.bodies)
        again = RD.DecisionReader(tmp_path / "d.jsonl", B, url=fake.url, session=local_session())
        assert len(again.failures) == 2
        again.run(items().head(2), send=True, max_usd=1.0)                 # failed items are not retried
        assert len(fake.bodies) == n
        again.run(items().head(1), send=True, max_usd=1.0, retry_failed=True)
        assert len(fake.bodies) == n + 1
    finally:
        fake.close()


def test_refusals_above_one_percent_stop_the_run(tmp_path):
    many = pd.DataFrame({"conv_id": range(10, 20), "idx": 0, "role": "sender", "text": "please send the form"})
    fake = Fake(refuse_always={"c03"})
    try:
        r = RD.DecisionReader(tmp_path / "d.jsonl", B, url=fake.url, session=local_session())
        out = r.run(many, send=True, max_usd=1.0)
        assert out["stopped"] == "refusals" and out["calls_done"] == 2 and out["messages_with_refusals"] == 2
        assert out["calls"] == 4                                           # each refusal was asked again once
    finally:
        fake.close()


def test_ask_keys_limit_the_questions_of_an_item(tmp_path):
    fake = Fake()
    try:
        r = RD.DecisionReader(tmp_path / "d.jsonl", B, url=fake.url, session=local_session())
        some = items().head(1).assign(ask_keys=[["c02", "c07"]])
        r.run(some, send=True, max_usd=1.0)
        assert [q["name"] for q in fake.bodies[0][1]["questions"]] == ["c02", "c07"]
        assert set(r.labels("decision").concept) == {"c02", "c07"}
    finally:
        fake.close()


def test_a_reask_stopped_by_the_budget_is_resumed_later(tmp_path):
    fake = Fake(refuse={"c02"})                                   # c02 refused on the first ask only
    try:
        r = RD.DecisionReader(tmp_path / "d.jsonl", B, url=fake.url, session=local_session())
        r.worst_cost = lambda role, text, keys: 0.5 if len(keys) < 3 else 0.1   # the re-ask does not fit
        out = r.run(items().head(1), send=True, max_usd=0.3)
        assert out["stopped"] == "budget" and len(fake.bodies) == 1
        first = r.labels("decision").set_index("concept")
        assert first.loc["c02", "refused"] and first.loc["c02", "n_asks"] == 1
        again = RD.DecisionReader(tmp_path / "d.jsonl", B, url=fake.url, session=local_session())
        again.worst_cost = r.worst_cost
        again.run(items().head(1), send=True, max_usd=1.0)
        assert [q["name"] for q in fake.bodies[-1][1]["questions"]] == ["c02"]   # only the refused concept
        lab = again.labels("decision").set_index("concept")
        assert lab.loc["c02", "p"] == 0.25 and not lab.loc["c02", "refused"] and lab.loc["c02", "n_asks"] == 2
        n = len(fake.bodies)
        again.run(items().head(1), send=True, max_usd=1.0)                      # nothing left to ask
        assert len(fake.bodies) == n and len(again.labels("decision")) == len(lab)
    finally:
        fake.close()


def test_labels_export_only_this_readers_records(tmp_path):
    fake = Fake()
    try:
        path = tmp_path / "shared.jsonl"
        low = RD.Gpt62Labeller(path, B, url=fake.url, session=local_session())
        med = RD.Gpt62Labeller(path, B, effort="medium", url=fake.url, session=local_session())
        dec = RD.DecisionReader(path, B, url=fake.url, session=local_session())
        for reader in (low, med, dec):
            reader.run(items().head(1), send=True, max_usd=1.0)
        for reader in (low, med, dec):
            lab = reader.labels("gpt62")
            assert set(lab.version) == {reader.version} and len(lab) == len(K.asked(B, "sender"))
    finally:
        fake.close()
