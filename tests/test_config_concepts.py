"""Run settings (one change per run) and the concept registry (names, roles and signs)."""

import pytest

from pipeline import concepts as K
from pipeline import prompts as P
from pipeline.config import NOT_WIRED, REFERENCES, RUNS, RunConfig, changes, check_wired, get_run
from pipeline.seconvo import keywords as KW

# the signs fixed before any fitting: + for 1-10, 13, 15 and 19-21; - for 11, 12, 16, 17 and 22; 14 and 18 free
SIGNS = {**{n: 1 for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 15, 19, 20, 21)},
         **{n: -1 for n in (11, 12, 16, 17, 22)}, 14: 0, 18: 0}


def test_every_run_is_its_base_plus_one_change():
    assert get_run("design") == RunConfig()
    for name, (base, change) in RUNS.items():
        if base is None:
            continue
        diff = changes(get_run(base), get_run(name))
        if name in REFERENCES:
            assert len(diff) == 2, name
        else:
            assert len(diff) == 1 and set(diff) == set(change), (name, diff)


def test_run_values_are_checked():
    with pytest.raises(ValueError):
        RunConfig(solver="gurobi")
    with pytest.raises(ValueError):
        RunConfig(memory="everything")


def test_part1_judges_concept_sets_on_opus_labels():
    assert changes(get_run("design"), get_run("p1_opus")) == {"reader": ("decision", "opus"),
                                                             "predict": ("propagate", "hard")}
    assert "p1_opus" in REFERENCES and RunConfig(reader="opus").reader == "opus"
    assert K.C_ADMITTED == () and [c.key for c in K.concept_set("C")] == [c.key for c in K.concept_set("B")]
    x = K.ROUND3[0]
    assert K.concept_set("C", admitted=(x,)) == K.concept_set("B") + [x]
    with pytest.raises(ValueError):
        K.concept_set("B", admitted=(x,))


def test_part5_run3_compares_with_run1():
    assert changes(get_run("p5_run1"), get_run("p5_run3")) == {"solver": ("riskslim", "fasterrisk")}


def test_registry_matches_the_prompts_and_the_signs():
    assert list(K.REGISTRY) == [K.key(n) for n in range(1, 23)]
    for n in range(1, 16):
        c = K.REGISTRY[K.key(n)]
        assert (c.name, c.role) == (KW.NAMES[n], KW.ROLE[n])  # the keyword reader's names and roles
        assert (c.name, c.role, c.question) == P.CONCEPTS[n][:3]
    for n in range(16, 23):
        c = K.REGISTRY[K.key(n)]
        name, _tag, role, question = P.ADDON[n][:4]
        assert (c.name, c.role, c.question) == (name, role, question)
    assert {c.num: c.sign for c in K.REGISTRY.values()} == SIGNS
    assert [c.num for c in K.REGISTRY.values() if c.sign == 0] == [14, 18]


def test_concept_sets_and_what_is_asked():
    a, b = K.concept_set("A"), K.concept_set("B")
    assert [c.num for c in a] == list(range(1, 16)) and [c.num for c in b] == list(range(1, 23))
    assert K.key(13) not in [c.key for c in K.asked(b)]
    assert [c.num for c in K.asked(b, "recipient")] == [14, 15, 22]
    d = K.discovered("promises_proof_later", "sender", 1, "Does it promise proof later?")
    assert K.concept_set("C", (d,))[-1].key == "d_promises_proof_later"
    assert K.concept_set("C") == b                               # C equals B if nothing is admitted
    with pytest.raises(ValueError):
        K.concept_set("B", (d,))
    with pytest.raises(ValueError):
        K.discovered("x", "bystander", 1, "q")


def test_runs_whose_setting_is_not_wired_are_refused(monkeypatch):
    from pipeline import config as C
    check_wired(get_run("design"))
    check_wired(get_run("p3_run3"))                          # graded levels are wired (Dec 1)
    monkeypatch.setattr(C, "NOT_WIRED", {"graded_vague": "a setting declared but not built"})
    with pytest.raises(NotImplementedError):
        C.check_wired(get_run("p3_run3"))
    assert set(NOT_WIRED) <= set(RunConfig.__dataclass_fields__)
