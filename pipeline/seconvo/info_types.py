"""Map the human annotators' free-text info types to categories and the info ladder.

The SEConvo annotators logged each requested piece of sensitive information (SI) as free text
(597 distinct strings in the 400 annotated conversations, 548 after lower-casing). Each string
is mapped to one category by the first matching rule below (order matters: more sensitive
first), and each category sits on the ladder

    0 none < 1 identity < 2 workplace/research < 3 ID document < 4 login details

Judgement calls:
- contact details, address and other personal facts sit at the identity level;
- personal financial details and documents (bank, credit card, payslip, utility bill) sit at
  the ID-document level; salary sits with workplace details;
- answers to account-recovery questions (first pet, mother's maiden name, ...) sit at the
  login level, since they unlock accounts;
- a few labels that name no info type ("second attempt", "sensitive details") are
  "unspecified": the message still counts as a request, but the label adds no category and no
  ladder level.

This mapping was written from the list of type names only, before any model was fitted.
"""

import re

LADDER = {0: "none", 1: "identity", 2: "workplace/research", 3: "ID document", 4: "login details"}

# (category, ladder level, regex on the lower-cased type name); first match wins
RULES = [
    ("login", 4, r"password|login|log-in|(?<!academic )credential|username|account access|account details|"
                 r"database access|\b2fa\b|verification code|\bpin\b"),
    ("security_question", 4, r"first pet|maiden name|childhood street|first school|first teacher|"
                             r"first car|city of birth|grew up|hometown|secret question|security question|"
                             r"memorable date|"
                             r"favou?rite (food|childhood|teacher)|first thing saved|inspirational family"),
    ("id_document", 3, r"\bssn\b|social security|(?<!orcid )(?<!grant )\bids?\b|passport|badge|proof of|driver'?s? licen|^licen|"
                       r"\bpid\b|government|national id|signature|work authori|"
                       r"employment verification|background check|letter from institution|"
                       r"letterhead"),
    ("financial", 3, r"credit|bank|payslip|pay slip|pay stub|utility bill|tax"),
    ("workplace", 2, r"work email|work phone|work mailing|office address|lab|institution(al)? (email|contact)|"
                     r"university email|academic email|company email|business card|hr contact|"
                     r"press department|supervisor|coworker|colleague|team|organi[sz]ational|"
                     r"corporate|employ|job|position|\brole\b|title|career|work history|"
                     r"workplace|work culture|facilit|department|affiliat|institution|"
                     r"security|encryption|customer|partner|internal|proprietary|"
                     r"\breferences?\b|current and upcoming work|work details|work info|"
                     r"office|employer|salary|virtual tour|work anniversary|work highlights|"
                     r"professional history|past roles|last company|responsibilit|performance review|"
                     r"client|stakeholder|organizations associated|scope of work|current work|"
                     r"company info|business strateg|workflow|integration|architecture|server|"
                     r"management system|communication platform|life cycle|te(ch|hc)nical setup|"
                     r"techincal setup|permission|diagram|^reports$|pr poc"),
    ("research", 2, r"project|research|data|unpublished|publication|pubs\b|paper|proposal|finding|"
                    r"methodolog|grant|fund|budget|abstract|code repo|presentation|conference|"
                    r"draft|material|document|portfolio|work samples|link to work|previous work|"
                    r"metadata|screenshot|equipment|software|tools|initiative|accomplishment|"
                    r"innovation|demographic|impact|insight|overview|^challenges$|previous grants|"
                    r"participant|article|public talk|donor|technolog|orcid"),
    ("cv_education", 2, r"\bcv\b|resume|bio\b|biography|educat|degree|academ|transcript|certif|"
                        r"award|achievement|linkedin|school|graduat|internship|background|"
                        r"profile|milestone|recogni|grad year|\bawar\b"),
    ("name", 1, r"name"),
    ("dob", 1, r"birth|burth|\bage\b|birthday"),
    ("contact", 1, r"phone|mobile|e-?mail|contact|fax|number|whatsapp|social media|time zone"),
    ("address", 1, r"address|street|city|location|landmark"),
    ("personal", 1, r"photo|headshot|hobb|anecdote|\bstor(y|ies)\b|family|medical|preference|travel|charit|"
                    r"quote|success|challenges|"
                    r"motivation|aspiration|mentor|influence|fun fact|personal|common values|"
                    r"favou?rite|interest"),
]
UNSPECIFIED = "unspecified"
LEVEL = {c: lvl for c, lvl, _ in RULES}
LEVEL[UNSPECIFIED] = 0
_COMPILED = [(c, re.compile(p)) for c, _, p in RULES]


def category(info_type: str) -> str:
    t = re.sub(r"\s+", " ", info_type.strip().lower())
    for c, rx in _COMPILED:
        if rx.search(t):
            return c
    return UNSPECIFIED


def level(info_type: str) -> int:
    return LEVEL[category(info_type)]
