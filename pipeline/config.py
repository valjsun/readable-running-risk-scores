"""Constants, paths and run settings for the pipeline.

Every number here is fixed before any result, so changing one is a decision, not a tuning step.
A run is a base run plus exactly one change (`RUNS`), so each comparison answers one question.
"""

from dataclasses import dataclass, fields, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SECONVO = DATA / "seconvo"                # the SEConvo downloads and caches (pipeline/seconvo/paths.py)
PIPE = DATA / "pipeline"                  # git-ignored: folds, labels tables, API caches
LABELS_DIR = PIPE / "labels"
FOLDS_FILE = PIPE / "folds.json"
RESULTS = ROOT / "results" / "pipeline"

SEED = 0
N_FOLDS = 5
PREFIX = 5                                # "after 5 messages": the first 5 messages, both speakers
N_DRAWS = 1000                            # part 3: propagation draws, fixed seed
HARD_CUT = 0.5                            # yes/no runs: yes iff p > 0.5, so a refusal (p = 0.5) counts as no
REFUSED_P = 0.5                           # part 3: a concept still refused after one re-ask
REASK_BAND = (0.25, 0.75)                 # part 3: probabilities strictly inside are asked again
GRADED_LEVELS = (0.3, 0.7)                # part 3 run 3: "maybe" p > 0.3, "clearly" p > 0.7
KAPPA_CONCRETE = 0.6                      # part 3 run 3: GPT-6.2 vs Opus kappa >= 0.6 means concrete
WINDOWS = (2, 3, 5)                       # part 4: in the last 2 / 3 / 5 messages, both speakers counted
PATTERN_GAP = 2                           # part 4 run 4: the second event within 2 messages of the first
RARE_BENIGN_RATE = 0.10                   # part 4 run 3: rare if in <= 10% of benign training conversations
MIN_RATE = 0.01                           # drop features on in < 1% or > 99% of conversations
KS = (3, 5, 7)                            # part 5: card sizes
BOUND = 5                                 # part 5: points in [-5, 5]
INTERCEPT_RANGE = (-50, 50)               # part 5: RiskSLIM intercept in points (earlier pilot cards: -1 to -16)
RISKSLIM_TIME_LIMIT_S = 300               # part 5: per solve; an unfinished solve reports its gap
DEFER_SHARE = 0.10                        # part 6: the headline band sends 10% of conversations on
N_BOOT = 1000                             # part 7: paired bootstrap resamples
PART1_MARGIN = 0.01                       # part 1: admission gain, and the margin a larger concept set must win by
RUN_MARGIN = 0.01                         # parts 3-4: a run replaces the design only if it beats it by this much

CHOICES = {
    "concept_set": ("A", "B", "C"),
    # "opus" (part 1 only): the true labels as the reader, so concept sets are judged without a reader's errors;
    # Opus labels exist for training messages only
    "reader": ("decision", "qwen", "keywords", "opus"),
    "train_labels": ("opus", "reader_hard"),
    "predict": ("propagate", "hard"),
    "memory": ("design", "sofar_ladder", "design+position", "two_lane", "design+patterns", "latest"),
    "solver": ("riskslim", "fasterrisk", "lr", "rounded_lr"),
    "alarm": ("first_crossing", "two_in_a_row"),
}


@dataclass(frozen=True)
class RunConfig:
    """One run of the pipeline. The defaults are the design; parts 1 and 2 settle concept_set and reader."""
    concept_set: str = "B"            # part 1 chose B (results/pipeline-concepts/)
    reader: str = "decision"          # part 2 chooses the reader
    train_labels: str = "opus"        # part 3: the card learns from true (Opus) labels
    predict: str = "propagate"        # part 3: the reader's probabilities, propagated
    graded_vague: bool = False        # part 3 run 3
    memory: str = "design"            # part 4
    solver: str = "riskslim"          # part 5
    one_per_concept: bool = True      # part 5
    signs: bool = True                # part 5
    alarm: str = "first_crossing"     # part 6
    abstain: bool = True              # part 6
    n_draws: int = N_DRAWS
    seed: int = SEED

    def __post_init__(self):
        for name, allowed in CHOICES.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name}={getattr(self, name)!r}; allowed: {allowed}")


def changes(a: RunConfig, b: RunConfig) -> dict:
    """{field: (value in a, value in b)} for the fields where the two runs differ."""
    return {f.name: (getattr(a, f.name), getattr(b, f.name)) for f in fields(a)
            if getattr(a, f.name) != getattr(b, f.name)}


# name: (base run, the one change from it). Each comparison in the plan is a run against its base.
RUNS = {
    "design": (None, {}),
    "p1_opus": ("design", {"reader": "opus", "predict": "hard"}),  # part 1: concept sets on true labels (0/1
                                                                   # labels propagate to themselves)
    "p3_run1": ("design", {"predict": "hard"}),                  # what propagation adds
    "p3_run2": ("design", {"train_labels": "reader_hard"}),      # what true labels add
    "p3_run3": ("design", {"graded_vague": True}),               # what graded levels add
    "p3_pilot_ref": ("design", {"train_labels": "reader_hard", "predict": "hard"}),  # the earlier pilots' setup
    "p4_run1": ("design", {"memory": "sofar_ladder"}),           # what recent windows add
    "p4_run2": ("design", {"memory": "design+position"}),        # what position features add
    "p4_run3": ("design", {"memory": "two_lane"}),               # memory type by rarity
    "p4_run4": ("design", {"memory": "design+patterns"}),        # cross-message patterns
    "p5_run1": ("design", {"one_per_concept": False}),           # the price of one version per concept
    "p5_run2": ("design", {"signs": False}),                     # the price of the signs
    "p5_run3": ("p5_run1", {"solver": "fasterrisk"}),            # what the exact solver adds
    "p5_ref_lr": ("design", {"solver": "lr"}),                   # the price of readability
    "p5_ref_rounded_lr": ("design", {"solver": "rounded_lr"}),   # optimizing points vs rounding
    "p6_run1": ("design", {"abstain": False}),                   # what abstaining buys
    "p6_run2": ("design", {"alarm": "two_in_a_row"}),            # fewer false alarms vs later flags
    "p7_latest": ("design", {"memory": "latest"}),               # part 7: card on the latest message only
}
REFERENCES = {"p3_pilot_ref", "p1_opus"}   # runs that change two things by design (the earlier pilots' setup; part 1's
                                           # true labels at prediction, which makes the yes/no path exact)


# Settings declared in RunConfig but not yet built into features, fitting or prediction. A run that turns
# one on is refused (check_wired) instead of silently running the design experiment under its name.
NOT_WIRED: dict = {}   # part 3 run 3's graded levels were wired on Dec 1 (run_cv.bundle_for, uncertainty.graded_bundle)


def check_wired(cfg: RunConfig) -> None:
    for field, why in NOT_WIRED.items():
        if getattr(cfg, field) != getattr(RunConfig(), field):
            raise NotImplementedError(f"{field}: {why}")


def get_run(name: str, design: RunConfig | None = None) -> RunConfig:
    """The RunConfig of a named run; `design` replaces the default design (once parts 1-2 are decided)."""
    base, change = RUNS[name]
    cfg = (design or RunConfig()) if base is None else get_run(base, design)
    return replace(cfg, **change)
