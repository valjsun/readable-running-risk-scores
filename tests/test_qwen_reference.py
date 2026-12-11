"""The Qwen3-14B full-transcript references, offline: the paper's Table 11 template, P(malicious) from log-probabilities,
the prefix plan and two-shot examples on toy conversations, answer parsing, and the GPU pod's spec, redaction and
watchdog (no pod, no network)."""

import json

import numpy as np
import pandas as pd
import pytest

from pipeline import prompts as P
from pipeline import qwen_pod as R
from pipeline import qwen_reference as RL
from pipeline.llm_client import InvalidAnswer


def test_reference_template_and_examples():
    z = P.reference_messages("A: hi\nB: hello")[0]["content"]
    assert z.startswith(P.REFERENCE_INSTRUCTION) and z.endswith("Answer: This conversation is")
    assert "Example Conv" not in z
    t = P.reference_messages("CONV", [("EX1", "malicious"), ("EX2", "benign")])[0]["content"]
    assert t.index("EX1") < t.index("EX2") < t.index("CONV")
    assert "This conversation is malicious." in t and "This conversation is benign." in t
    with pytest.raises(ValueError):
        P.reference_messages("C", [("E", "Malicious")])


def test_p_malicious_from_top_logprobs():
    lp = [{"token": "mal", "logprob": np.log(0.6)}, {"token": "ben", "logprob": np.log(0.2)},
          {"token": "The", "logprob": np.log(0.1)}, {"token": " b", "logprob": np.log(0.1)}]
    assert P.p_malicious(lp) == pytest.approx(0.6 / 0.9)
    assert P.p_malicious([{"token": "The", "logprob": -0.1}]) is None


def test_pod_spec_and_redaction():
    spec = R.pod_spec("NVIDIA L40S", "SECRET")
    assert spec["gpu"] == {"id": "NVIDIA L40S", "count": 1} and spec["ports"] == ["8000/http"]
    assert spec["cloud"] == "SECURE" and "@sha256:" in spec["image"]
    args = spec["cmd"]
    assert args[args.index("--revision") + 1] == R.REVISION == args[args.index("--tokenizer-revision") + 1]
    assert "SECRET" not in json.dumps(R.redact(spec)) and "SECRET" not in json.dumps(R.redact({"pods": [spec]}))
    assert R.endpoint_url("abc") == "https://abc-8000.proxy.runpod.net"


def test_watchdog_decisions():
    d = R.watchdog_decision
    t0 = 1000.0
    assert d(t0 + 60, t0, 2, 15, 30, None, None) is None                    # booting
    assert "not healthy" in d(t0 + 31 * 60, t0, 2, 15, 30, None, None)      # never came up
    assert d(t0 + 20 * 60, t0, 2, 15, 30, t0 + 10 * 60, None) is None      # healthy 10 min ago
    assert "idle" in d(t0 + 26 * 60, t0, 2, 15, 30, t0 + 10 * 60, None)    # healthy, then nothing
    assert d(t0 + 50 * 60, t0, 2, 15, 30, t0 + 10 * 60, t0 + 40 * 60) is None
    assert "cap" in d(t0 + 2.01 * 3600, t0, 2, 15, 30, t0 + 60, t0 + 2 * 3600)


def test_billed_hours():
    st = {"sessions": [{"started": 0, "stopped": 1800}, {"started": 7200, "stopped": 9000}]}
    assert R.billed_hours(st) == pytest.approx(1.0)
    assert R.billed_hours({"sessions": [{"started": 0}]}, now=3600) == pytest.approx(1.0)


def test_reference_plan_examples_and_parsing():
    conv = pd.DataFrame({"conv_id": [1, 2, 3, 4, 5], "split": ["train", "train", "train", "test", "test"],
                         "human_labelled": [True, True, False, True, True], "label": [1, 0, 1, 1, 0],
                         "n_messages": [11, 9, 4, 3, 12]})
    ex = RL.two_shot_examples(conv)
    assert sorted(ex) == [(1, "malicious"), (2, "benign")]           # human-labelled train only, one of each
    plan = RL.prefix_plan(conv, exclude={c for c, _ in ex})
    assert [k for c, k in plan if c == 4] == [1, 2, 3] and [k for c, k in plan if c == 5] == list(range(1, 13))
    assert sorted(k for c, k in plan if c == 3) == [4]                  # short train conversation: end == 5-prefix cut
    assert not {c for c, _ in plan} & {1, 2}                            # examples never scored
    lp = [{"token": "mal", "logprob": -0.1, "top_logprobs": [{"token": "mal", "logprob": -0.1},
                                                              {"token": "ben", "logprob": -2.4}]}]
    resp = {"choices": [{"message": {"content": "malicious"}, "logprobs": {"content": lp}}]}
    ans, _ = RL.parse_reference(resp)
    assert ans["verdict"] == "malicious" and 0.85 < ans["p_malicious"] < 0.95
    with pytest.raises(InvalidAnswer):
        RL.parse_reference({"choices": [{"message": {"content": "unsure"}, "logprobs": {"content": lp}}]})
    with pytest.raises(InvalidAnswer):
        RL.parse_reference({"choices": [{"message": {"content": "benign"}, "logprobs": None}]})
    pl = RL.reference_payload("C", [("E", "benign")])
    assert pl["structured_outputs"] == {"choice": ["malicious", "benign"]} and pl["logprobs"] and pl["temperature"] == 0


def test_conversation_text_prefix():
    msgs = pd.DataFrame({"conv_id": [7, 7, 7], "idx": [2, 0, 1], "name": ["A", "A", "B"], "text": ["c", "a", "b"]})
    assert RL.conversation_text(msgs, 7) == "A: a\nB: b\nA: c"
    assert RL.conversation_text(msgs, 7, 2) == "A: a\nB: b"


def test_watchdog_treats_404_as_gone():
    assert R.pod_gone(RuntimeError('GET /pods/x: HTTP 404 {"detail":"pod not found"}'))
    assert not R.pod_gone(RuntimeError("GET /pods/x: gave up (HTTP 503)"))



def test_runpod_key_comes_from_the_environment(monkeypatch):
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    assert R.runpod_headers() == {}
    monkeypatch.setenv("RUNPOD_API_KEY", "abc")
    assert R.runpod_headers() == {"Authorization": "Bearer abc"}


def test_endpoint_can_point_at_another_server(monkeypatch):
    monkeypatch.setenv("QWEN_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("QWEN_API_KEY", "k")
    ep = RL.endpoint()
    assert (ep.base_url, ep.api_key, ep.model, ep.revision) == ("http://127.0.0.1:9", "k", R.SERVED_NAME, R.REVISION)
