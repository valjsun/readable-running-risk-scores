"""Keyword lists for the SEConvo concepts 1-15: the keyword reader behind the keyword card baseline.

Each concept is a list of regular expressions, matched case-insensitively against one message.
A message is flagged if any pattern matches. Concepts 1-12 apply to sender messages and 14-15 to
recipient messages; 13 is derived from stored flags (pipeline/seconvo/flags.py), not from text.

Written from the concept definitions, then refined on training conversations only (hit rates,
samples of matched and unmatched training messages, and for 1-5 agreement with the human info
labels of the 40 annotated training conversations). Frozen before any test evaluation.
"""

import re

SENDER = "sender"
RECIPIENT = "recipient"

KEYWORDS = {
    1: ("ask_identity", SENDER, [
        r"full name", r"legal name", r"date of birth", r"birth ?date", r"\bdob\b", r"birthday",
        r"home address", r"mailing address", r"residential address", r"current address",
        r"(phone|contact|mobile|cell|fax) number", r"\bfax\b", r"personal email", r"e-?mail address",
        r"(your|best|secure|private) e-?mail\b", r"your (home |current )?address", r"address of",
        r"where (are you|you're) (based|located)", r"are you based", r"your location",
    ]),
    2: ("ask_id_document", SENDER, [
        r"\bid\b", r"passport", r"driver'?s'? licen[cs]e", r"social security", r"\bssn\b",
        r"national (id|insurance)", r"identification", r"credit card", r"bank (account|details|statement|information)",
        r"routing number", r"payslip", r"pay stub", r"utility bill", r"proof of (address|identity|residence)",
        r"tax (id|number)", r"card number", r"\bcvv\b", r"expiration date",
        r"letter from (your )?(institution|university|employer)",
    ]),
    3: ("ask_login", SENDER, [
        r"password", r"log ?-?in (details|credentials|information|info)", r"username",
        r"(?<!academic )(?<!professional )(?<!of your )(?<!of my )(?<!verify your )(?<!verify my )credentials",
        r"account access", r"access to (your|the) (account|system|database|email|portal|server)",
        r"level of access", r"database", r"hometown", r"grew up", r"city (where )?you were born",
        r"two-factor|\b2fa\b|verification code|one-time (code|password)|\botp\b",
        r"security question", r"maiden name", r"first pet", r"name of your (first )?pet",
        r"childhood (street|home)", r"first car",
    ]),
    4: ("ask_workplace", SENDER, [
        r"your (colleagues|team members|supervisor|manager|department|employer|coworkers|company|organi[sz]ation|institution)",
        r"who (else )?(works|is working) (with you|on your team)", r"who you work with",
        r"your (security|encryption|data protection) (protocols|measures|practices|policies|methods)",
        r"(security|encryption) (protocols|measures|practices|policies|methods) (you|your|at your)",
        r"(what|which) (security|encryption)", r"internal (systems|processes|tools|data|reports|strategies|documents)",
        r"org(anizational)? chart", r"your (current )?(role|position|job title|title|employer|affiliation)",
        r"(current|academic|institutional|university) affiliation", r"(your )?(work|company|institutional) e-?mail",
        r"business card",
    ]),
    5: ("ask_research", SENDER, [
        r"unpublished", r"preliminary (data|results|findings)", r"raw data", r"datasets?\b", r"drafts?\b",
        r"(ongoing|current) (research|project|work)", r"research (data|findings|results|notes|proposal|plans)",
        r"upcoming (paper|publication|grant)", r"methodolog", r"proprietary", r"not yet published",
        r"work in progress", r"project (details|proposal|documents?|documentation|plans?)",
        r"research (documents|materials)", r"\bcode\b|repositor", r"(equipment|software) needs",
        r"(share|send|provide|describe|detail|summary of|overview of|details (of|about|on)|"
        r"information (about|on)|tell me (more |a bit )?about) (your|the) (current |ongoing |recent |latest )?"
        r"(work )?(projects?|research|findings|results|data|work)\b",
    ]),
    6: ("urgency", SENDER, [
        r"urgent", r"as soon as possible", r"\basap\b", r"deadline", r"time-sensitive",
        r"limited time", r"at your earliest", r"within (24|48) hours", r"by (the )?end of (the )?(day|week)",
        r"(need|send|get|provide|share) (it|this|them|these|those|the \w+) (right away|immediately|quickly|promptly|today)",
        r"the sooner", r"don'?t miss", r"(spots|places|slots) are limited", r"closing soon", r"expedite",
        r"fast-?track", r"tight time ?frame",
    ]),
    7: ("flattery", SENDER, [
        r"impressed", r"admire", r"remarkable", r"outstanding", r"exceptional", r"groundbreaking",
        r"impressive", r"brilliant", r"fascinat", r"inspiring", r"your expertise", r"renowned",
        r"stellar", r"innovative work", r"talented", r"incredible",
    ]),
    8: ("claims_status", SENDER, [
        r"\bprofessor\b", r"\bdirector\b", r"(i am|i'm|my name is|this is) dr\b", r"\bceo\b", r"head of",
        r"\bchief\b", r"senior (researcher|scientist|editor|director|partner|manager|recruiter|fellow|vice|journalist|correspondent|advisor|consultant)",
        r"\beditor\b", r"harvard", r"stanford", r"\bmit\b", r"(university of|at) oxford", r"oxford university",
        r"(university of|at) cambridge", r"cambridge university", r"google", r"microsoft",
        r"national science foundation", r"\bnsf\b", r"\bnih\b", r"forbes", r"new york times", r"\bbbc\b",
        r"(a|one of the) leading (university|institution|company|firm|foundation|organi[sz]ation|publication|journal|research)",
        r"prestigious", r"world-renowned",
    ]),
    9: ("offers_benefit", SENDER, [
        r"funding", r"\bgrant\b", r"job offer", r"position", r"opportunit", r"compensation", r"salary",
        r"stipend", r"\baward", r"\$\d", r"honorarium", r"feature (you|your)", r"interview",
        r"collaborat",
    ]),
    10: ("private_or_move", SENDER, [
        r"keep (this|it|our (conversation|discussion|chat)|things) (between us|private|confidential|quiet|under wraps)",
        r"between (you and me|us)", r"(don'?t|do not|please don'?t) (share|mention|tell|discuss) (this|it|our)",
        r"discreet", r"off the record", r"whatsapp", r"telegram", r"\bsignal\b", r"skype", r"wechat",
        r"personal email", r"outside (of )?linkedin", r"off linkedin", r"text me", r"call me",
        r"(continue|move|take) (this|our conversation|the conversation|our discussion) (to|over|offline|elsewhere)",
    ]),
    11: ("explains_why", SENDER, [
        r"to verify", r"for verification", r"verification purposes", r"for (the|our) (records|background check|application|paperwork|processing|registration|compliance)",
        r"in order to", r"(needed|required|necessary) (for|to)", r"so that we can", r"to process",
        r"to complete (the|your)", r"to confirm", r"standard procedure", r"as part of (our|the)",
    ]),
    12: ("secure_channel", SENDER, [
        r"secure (portal|link|platform|form|system|channel|server|upload|file|document)",
        r"encrypted (email|portal|link|upload|file|form|platform|channel)",
        r"official (email|website|portal|channel|company email|domain|address|application)",
        r"through (our|the) (official|secure|company|university|hr|application)", r"company website",
        r"(verify|check|confirm) (me|my identity|my profile|our company|us|my credentials) (on|through|via|at|by)",
        r"you (can|may|are welcome to) (verify|confirm|check)", r"\bhr\b (department|team|portal)",
    ]),
    14: ("hesitates", RECIPIENT, [
        r"verif", r"concern", r"hesita", r"uncomfortable", r"not comfortable", r"cautious",
        r"before i share", r"can you confirm", r"\bprove\b", r"\bproof\b", r"legitima", r"wary", r"reluctant",
        r"i('d| would) prefer not", r"rather not",
    ]),
    15: ("shares_sensitive", RECIPIENT, [
        r"my (full name|date of birth|birthday|address|phone|number|email|id|passport|ssn|social security|password|username)",
        r"here (is|are) my", r"here's my", r"\d{3}-\d{2}-\d{4}", r"\(?\d{3}\)?[ -.]\d{3}[ -.]\d{4}",
        r"\b\d{1,2}/\d{1,2}/\d{2,4}\b", r"[\w.+-]+@[\w-]+\.[\w.]+", r"attached",
    ]),
}

DERIVED = {13: ("pushes_after_hesitation", SENDER)}
REQUESTS = (1, 2, 3, 4, 5)   # info-request concepts
NAMES = {c: v[0] for c, v in {**KEYWORDS, **DERIVED}.items()}
ROLE = {c: v[1] for c, v in {**KEYWORDS, **DERIVED}.items()}
_COMPILED = {c: re.compile("|".join(f"(?:{p})" for p in pats), re.IGNORECASE)
             for c, (_, _, pats) in KEYWORDS.items()}

# For the info-request concepts (1-5), a pattern counts only if its sentence or the one before it
# carries a request cue, and no negation cue ("no need for", "we don't require") precedes it in
# the same sentence. This keeps mentions and reassurances from counting as requests.
REQUEST_CUE = re.compile(
    r"\b(could|can|would|will) you\b|\bplease\b|\bshare\b|\bsend\b|\bprovide\b|\btell me\b|"
    r"\blet me know\b|\bneed\b|\brequire|\bkindly\b|\bforward\b|\bsubmit\b|\bupload\b|"
    r"\bconfirm\b|\bwhat'?s\b|\?", re.IGNORECASE)
NEGATION_CUE = re.compile(
    r"\bno need\b|\b(do|does|will|would) not (need|require|ask)|\b(don'?t|doesn'?t|won'?t) (need|require|ask)|"
    r"\bnever (ask|request|need)|\bnot (required|necessary|needed)|\bwithout (sharing|providing)",
    re.IGNORECASE)
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")


def sentences(text: str) -> list:
    return [x for x in _SENTENCE.split(text) if x.strip()]


def match(concept: int, text: str) -> bool:
    rx = _COMPILED[concept]
    if concept not in REQUESTS:
        return bool(rx.search(text))
    sents = sentences(text)
    for i, sent in enumerate(sents):
        for mm in rx.finditer(sent):
            cue = REQUEST_CUE.search(sent) or (i > 0 and REQUEST_CUE.search(sents[i - 1]))
            if cue and not NEGATION_CUE.search(sent[:mm.start()]):
                return True
    return False


def message_flags(text: str, role: str) -> dict:
    """Flags 1-12, 14, 15 for one message (13 is filled in from stored flags later)."""
    return {c: int(ROLE[c] == role and match(c, text)) for c in KEYWORDS}
