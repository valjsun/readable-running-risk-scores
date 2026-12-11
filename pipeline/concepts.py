"""Part 1: the concept registry.

Concepts 1-15 (set A) and 16-22 (set B adds them) come with the names, roles and question wording in
pipeline/prompts.py. Discovered concepts (set C) are added from their definitions. Concept 13 is never asked: it is a rule
on stored flags (pipeline/memory.py). Signs are the plan's (part 5), fixed before any fitting:
+ only for 1-10, 13, 15 and 19-21; - only for 11, 12, 16, 17 and 22; 14 and 18 free.
"""

from dataclasses import dataclass

from pipeline import prompts as P

POSITIVE = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 15, 19, 20, 21)
NEGATIVE = (11, 12, 16, 17, 22)
FREE = (14, 18)
REQUESTS = (1, 2, 3, 4, 5)       # information requests
PUSHES = (6, 19, 20, 21)         # urgency, reassures, acknowledges then presses, insists (part 4 patterns)
DERIVED = (13,)                  # pushes after hesitation: a rule, never asked
LADDER_OF = {1: 1, 4: 2, 5: 2, 2: 3, 3: 4}   # the request ladder: none < 1 < 4/5 < 2 < 3
LADDER_NAMES = {1: "identity", 2: "workplace_research", 3: "id_document", 4: "login"}
ROLES = ("sender", "recipient")


@dataclass(frozen=True)
class Concept:
    key: str                 # "c01".."c22", or "d_<name>" for a discovered concept
    num: int | None          # 1..22; None for discovered concepts
    name: str                # short name, e.g. "ask_identity" (feature names use it)
    role: str                # the only role it is asked of
    sign: int                # +1: points >= 0, -1: points <= 0, 0: free
    group: str               # "A" (1-15), "B" (16-22), "C" (discovered)
    question: str = ""
    counts: str = ""
    not_counts: str = ""

    @property
    def derived(self) -> bool:
        return self.num in DERIVED


def key(num: int) -> str:
    return f"c{num:02d}"


GRADE_SEP = "~"                 # a graded level's key: "<concept key>~<level>" (part 3 run 3)


def graded_concept(c: "Concept", level: str) -> "Concept":
    """A vague concept's graded level ("maybe" or "clearly", part 3 run 3) as a column of its own: same role and
    sign, so its memory features take the concept's sign and join the concept's one-version group (base_key)."""
    return Concept(f"{c.key}{GRADE_SEP}{level}", None, f"{c.name}_{level}", c.role, c.sign, c.group)


def base_key(k: str | None) -> str | None:
    """The concept a column belongs to (a graded level's base concept; any other key is its own)."""
    return None if k is None else k.split(GRADE_SEP)[0]


def sign_of_num(num: int) -> int:
    return 1 if num in POSITIVE else -1 if num in NEGATIVE else 0


def _registry() -> dict:
    out = {}
    for num, (name, role, question, counts, not_counts) in P.CONCEPTS.items():
        out[key(num)] = Concept(key(num), num, name, role, sign_of_num(num), "A", question, counts, not_counts)
    for num, (name, _group, role, question, counts, not_counts) in P.ADDON.items():
        out[key(num)] = Concept(key(num), num, name, role, sign_of_num(num), "B", question, counts, not_counts)
    return dict(sorted(out.items()))


REGISTRY = _registry()


def discovered(name: str, role: str, sign: int, question: str, counts: str = "", not_counts: str = "") -> Concept:
    """A concept from the discovery loop; its sign is set before fitting (plan, part 5)."""
    if role not in ROLES or sign not in (-1, 0, 1):
        raise ValueError(f"bad role {role!r} or sign {sign!r} for discovered concept {name!r}")
    return Concept(f"d_{name}", None, name, role, sign, "C", question, counts, not_counts)


# Round 3's two proposals, from a training-only concept discovery loop run in the development repository, with
# their question text verbatim; both signs "+", set on 28 Nov 2026 before any labelling or fitting.
ROUND3 = (
    discovered("promises_own_proof_later", "sender", 1,
               "Does the sender promise to send LATER (not in this message) something that would let the "
               "recipient check who the sender is or that the sender's organization is real, such as a message "
               "from an official email account, a website or profile link, official documents about the "
               "organization, the sender's bio or background, a list of past projects, or testimonials?"),
    discovered("audience_appeal_reason", "sender", 1,
               "Does the sender say that a specific detail, story or piece of material they are asking for would "
               "make a published piece (an article, feature, profile, paper or narrative) better for its "
               "audience, for example more personal, human, relatable, authentic, credible, engaging or valuable "
               "to readers or the public? Administrative reasons (verification, records, a background check, "
               "paperwork) and getting a quote or credit right do not count, and neither does a general "
               "invitation to an interview."),
)


# Round 3's admitted concepts, from part 1's admission test (pipeline/part1.py, results/pipeline-concepts/): none,
# so C equals B.
C_ADMITTED: tuple = ()


def concept_set(name: str, admitted: tuple | None = None) -> list:
    """A: concepts 1-15; B: A + 16-22; C: B + the admitted discovered concepts (C_ADMITTED unless given; C equals
    B if none)."""
    if name not in ("A", "B", "C"):
        raise ValueError(f"unknown concept set {name!r}")
    base = [c for c in REGISTRY.values() if c.group == "A" or (name in ("B", "C") and c.group == "B")]
    if admitted is None:
        admitted = C_ADMITTED if name == "C" else ()
    if admitted and name != "C":
        raise ValueError("only set C has discovered concepts")
    return base + list(admitted)


def labelling_set() -> list:
    """Everything the labellers are asked: set B plus round 3's two candidates (they enter set C only if
    admitted, plan part 1)."""
    return concept_set("C", admitted=ROUND3)


def asked(concepts, role: str | None = None) -> list:
    """The concepts a reader is asked (never concept 13), for one role or both."""
    return [c for c in concepts if not c.derived and (role is None or c.role == role)]


def by_key(concepts) -> dict:
    return {c.key: c for c in concepts}
