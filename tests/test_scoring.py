"""Part 7's scoring on hand-made toy predictions: the card's numbers, the references, the judge next to the early-catch
curve, and each pass bar's rule (pipeline/scoring.py)."""

import numpy as np
import pytest

from pipeline import scoring as S

FROZEN = {"design": {"alarm": "first_crossing"}, "threshold_end": 0.5, "threshold_5": 0.2, "band_width": 0.1,
          "widths": {"0.0": 0.0, "0.1": 0.1}, "judge": {"full": 67.0, "first5": 47.5,
                                                        "matched": {"full": 86.0, "first5": 96.0}},
          "models": {"latest": {"threshold_end": 0.5, "threshold_alarm": 0.5}, "lr": {"threshold_end": 0.5}}}
Y = np.array([1, 1, 1, 0, 0, 0])
# risks after every message: a flag at message 2, a flag at message 4, a malicious one never flagged (0.45, inside the
# band), a benign false alarm at message 3, a benign one inside the band (0.55, flagged), a quiet benign one
RUNNING = [np.array([0.1, 0.6, 0.7]), np.array([0.1, 0.2, 0.3, 0.9, 0.8]), np.array([0.1, 0.45, 0.3]),
           np.array([0.2, 0.3, 0.7, 0.1]), np.array([0.1, 0.55]), np.array([0.0, 0.1, 0.1, 0.1, 0.1, 0.1])]


def test_alarm_arrays_follow_first_crossing():
    a = S.alarm_arrays(RUNNING, 0.5)
    assert a["flag_at"].tolist() == [1, 3, -1, 2, 1, -1]
    assert a["r_star"].tolist() == [0.7, 0.9, 0.45, 0.7, 0.55, 0.1] and a["after_5"].tolist() == [0.7, 0.8, 0.3, 0.1, 0.55, 0.1]


def test_the_cards_numbers_at_the_frozen_settings():
    c = S.card_section(Y, S.alarm_arrays(RUNNING, 0.5), FROZEN)
    pred = np.array([1, 1, 0, 1, 1, 0], bool)
    assert c["main"]["flagged_malicious"] == pytest.approx(2 / 3) and c["main"]["false_alarms_benign"] == pytest.approx(2 / 3)
    assert c["main"]["macro_f1"] == pytest.approx(S.macro_f1(Y, pred))
    assert c["main"]["median_messages_to_first_flag"] == 3.0                   # flags after messages 2 and 4
    kept = np.array([1, 1, 0, 1, 0, 1], bool)                                   # 0.45 and 0.55 are within 0.1 of 0.5
    assert c["person_review"]["share_sent"] == pytest.approx(2 / 6)
    assert c["person_review"]["macro_f1_kept"] == pytest.approx(S.macro_f1(Y[kept], pred[kept]))
    assert c["person_review"]["gain"] == pytest.approx(c["person_review"]["macro_f1_kept"] - c["main"]["macro_f1"])
    assert [r["share_on_training"] for r in c["review_curve"]] == [0.0, 0.1] and c["review_curve"][0]["share_sent"] == 0
    assert c["first_5_messages"]["label"] == "what the first 5 messages can tell" and c["first_5_messages"]["threshold"] == 0.2
    alarm = c["running_alarm"]
    assert alarm["label"] == "what the running alarm does" and len(alarm["early_catch"]) == 6
    assert alarm["early_catch"][1] == {"message": 2, "flagged_malicious": 1 / 3, "flagged_benign": 1 / 3}


def test_references_count_at_their_cut_and_report_the_raw_verdict():
    r = S.reference(Y, [90, 80, 20, 70, 10, 30], 67.0, raw=[1, 1, 1, 1, 0, 0])
    assert r["flagged_malicious"] == pytest.approx(2 / 3) and r["flagged_benign"] == pytest.approx(1 / 3)
    assert r["raw_verdict"]["accuracy"] == pytest.approx(5 / 6) and "raw_verdict" not in S.reference(Y, [1] * 6, 0.5)


def test_the_judge_sits_next_to_the_curve_at_both_cuts():
    j = S.judge_early(Y, first5=[97, 50, 10, 96, 40, 10], full=[90, 70, 60, 88, 20, 10], frozen=FROZEN)
    assert j["first5"]["training_cut"] == {"cut": 47.5, "caught": 2 / 3, "false_alarms": 1 / 3}
    assert j["first5"]["matched_cut"] == {"cut": 96.0, "caught": 1 / 3, "false_alarms": 1 / 3}
    assert j["full"]["matched_cut"]["caught"] == pytest.approx(1 / 3)


def toy(n=200, seed=0, noise=0.0):
    """Toy conversations whose card catches the malicious ones after message 2, and a weaker latest-message card."""
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 2
    card = [np.r_[0.1, (0.8 if t else 0.2) + rng.normal(0, noise, 2)] for t in y]
    latest = [np.r_[0.1, 0.8, 0.8] if rng.random() < 0.6 else np.r_[0.1, 0.2, 0.2] for t in y]
    return y, card, latest


def test_the_bars_pass_and_fail_by_their_rules():
    y, card, latest = toy()
    rep = S.report(y, card, FROZEN, refs={"judge": {"score": np.where(y, 70.0, 20.0), "cut": 67.0}},
                   latest_running=latest, lr_running=card, n_boot=200)
    b = rep["bars"]
    assert b["1_history"]["pass"] and b["1_history"]["diff"] > 0.3 and b["1_history"]["ci"][0] > 0
    assert b["2_close_to_a_full_read"]["R"] == 1.0 and b["2_close_to_a_full_read"]["R_from"] == "judge"
    assert b["2_close_to_a_full_read"]["pass"]                                  # the card is perfect here too
    assert b["3_how_early"]["reported_only"] and "pass" not in b["3_how_early"]
    assert b["4_price_of_readability"]["diff"] == 0.0 and b["4_price_of_readability"]["pass"]
    assert not b["5_person_review"]["pass"]                                     # no conversation near the threshold
    weak = S.report(y, latest, FROZEN, refs={"judge": {"score": np.where(y, 70.0, 20.0), "cut": 67.0}},
                    latest_running=card, lr_running=card, n_boot=200)["bars"]
    assert not weak["1_history"]["pass"] and not weak["2_close_to_a_full_read"]["pass"]
    assert not weak["4_price_of_readability"]["pass"]


def test_the_papers_numbers_count_in_R_as_published():
    y, card, _ = toy()
    b = S.report(y, card, FROZEN, refs={"weak": {"score": np.zeros(len(y)), "cut": 0.5}}, n_boot=50)["bars"]
    close = b["2_close_to_a_full_read"]
    assert close["R"] == 0.80 and close["R_from"] == "paper_convosentinel" and "1_history" not in b


def test_the_full_report_reads_only_keys_the_committed_frozen_settings_have():
    """The real results/pipeline-final/frozen.json, with toy predictions for every model it names: the full report
    must find every setting it reads (the final test reads nothing else)."""
    import json

    from pipeline.config import ROOT
    frozen = json.loads((ROOT / "results" / "pipeline-final" / "frozen.json").read_text())
    y, card, latest = toy(60)
    preds = {"card": card, "ablation": {}, "judge": {"first5": y * 97.0, "full": y * 90.0},
             "text": {name: y * 0.9 for name in frozen["text"]} | {"short_keyword_rule": y.astype(bool)},
             "references": {name: {"score": y * 1.0, "cut": 0.5} for name in ("opus_judge", "decision_full_read")}}
    for name, m in frozen["models"].items():
        if m["role"] == "ablation":
            preds["ablation"][name] = card
        elif name != "card":
            preds[name] = latest if name == "latest" else card
    rep = S.full_report(y, preds, frozen, n_boot=20)
    assert set(rep["bars"]) == {"1_history", "2_close_to_a_full_read", "3_how_early", "4_price_of_readability",
                                "5_person_review"}
    assert len(rep["ablation"]) == sum(m["role"] == "ablation" for m in frozen["models"].values()) + 1
