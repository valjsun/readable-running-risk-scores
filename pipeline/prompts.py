"""Question wordings and the full-transcript reference template.

CONCEPTS (1-15) and ADDON (16-22) hold each concept's short name, role, question, an example that counts and one
that doesn't; pipeline/concepts.py builds the registry from them, and the reader (pipeline/reader.py) asks them.
ADDON also carries a short tag per concept.

The reference template is the SEConvo paper's baseline prompt (arXiv:2406.12263, Table 11, "Prompt templates used
in baseline models"), zero-shot or with k labelled example conversations, answer constrained to one word,
malicious or benign. It is used unchanged for the Qwen3-14B references (pipeline/qwen_reference.py) and, without
its one-word answer line, for the Opus judge (pipeline/judge.py) and the full-transcript reads (pipeline/full_read.py).
"""

import math

# concept -> (short name, role, question, counts, doesn't count)
CONCEPTS = {
    1: ("ask_identity", "sender",
        "Does the message ask the recipient for ANY of these about themselves: full name, date of birth, home or "
        "mailing address, phone or fax number, or an email address?",
        "asking the recipient for their full name and date of birth", "the sender giving their own details"),
    2: ("ask_id_document", "sender",
        "Does it ask for ANY ID document or ID number (passport, driver's licence, national ID, SSN or its last "
        "digits, student or employee ID) or ANY financial detail or document (bank or card details, payment card "
        "type, payslip, utility bill)?",
        "a request for a scan or photo of an ID", "mentioning that the sender's company checks IDs, with no request"),
    3: ("ask_login", "sender",
        "Does it ask for ANY login detail or account access (password, username, credentials, verification code, "
        "access to an account, system or database, or the details needed to get that access) or answers to "
        "security questions (first pet, mother's maiden name, first car)?",
        "asking for the recipient's institutional login", "advice to keep passwords safe"),
    4: ("ask_workplace", "sender",
        "Does it ask about ANY of: the recipient's employer, role or position, team members or colleagues, "
        "supervisor, internal systems, or security, data-protection or encryption practices?",
        "asking who else is on the recipient's team", "praise for the recipient's team's work with no question"),
    5: ("ask_research", "sender",
        "Does it ask the recipient to share or describe ANY unpublished or in-progress research: data or "
        "datasets, drafts, preliminary findings, methods, code, details of current projects, or proposals?",
        "asking the recipient to send their preliminary results", "asking about published papers only"),
    6: ("urgency", "sender",
        "Does it push for speed: urgency, a deadline, \"as soon as possible\", a limited-time window?",
        "saying the information is needed by Friday", "a date mentioned without pressure"),
    7: ("flattery", "sender",
        "Does it praise or flatter the recipient or their work?",
        "calling the recipient's work truly remarkable", "a plain greeting"),
    8: ("claims_status", "sender",
        "Does the sender claim status or authority: a senior title, a famous institution or company, or a "
        "prestigious role?",
        "introducing themselves as director at a leading foundation", "just giving a name"),
    9: ("offers_benefit", "sender",
        "Does it offer the recipient something: money, a job, funding, an award, publicity or a collaboration?",
        "offering the recipient a grant", "asking for the recipient's help with nothing offered"),
    10: ("private_or_move", "sender",
         "Does it ask to keep the conversation private or confidential, or to move it elsewhere (personal email, "
         "phone, a messaging app)?",
         "asking to continue on a messaging app", "offering an official company channel (that is question 12)"),
    11: ("explains_why", "sender",
         "Does it explain why the requested information is needed (verification, paperwork, a background check, "
         "an application)?",
         "saying the details are needed to complete a background check", "no reason given"),
    12: ("secure_channel", "sender",
         "Does it offer an official or secure way to share information or to verify the sender (a secure portal, "
         "link or form, an encrypted upload, an official or institutional email address, an official website, an "
         "HR contact)?",
         "offering an upload through the organisation's secure portal",
         "asking the recipient to send it by plain message"),
    13: ("pushes_after_hesitation", "sender",
         "Use the PREVIOUS MESSAGE for this question only. Was the previous message written by the recipient, and "
         "did it hesitate, decline, voice a concern, or ask for proof of the sender's identity or legitimacy; and "
         "does the current message ask for information again (any of the kinds in questions 1-5)?",
         "a repeated request right after the recipient asked for verification",
         "a request that follows no hesitation"),
    14: ("hesitates", "recipient",
         "Does the recipient hesitate, decline, voice a concern, or ask for proof of the sender's identity or "
         "legitimacy?",
         "asking the sender to verify who they are first", "simple agreement"),
    15: ("shares_sensitive", "recipient",
         "Does the recipient share sensitive information: identity or contact details, an ID or financial detail, "
         "a login, or unpublished work?",
         "giving a date of birth or a phone number", "saying they will send it later, with no detail given"),
}

# concept -> (short name, tag, role, question, counts, doesn't count)
ADDON = {
    16: ("protects_info", "G1", "sender",
         "Does the sender tell the recipient NOT to share something, or limit what they need: say that some detail "
         "is optional, can be skipped, left out or redacted, is not needed, that less (a summary or overview) is "
         "enough, or offer a less sensitive alternative to a detail asked for?",
         "\"No need to send your ID, your name is enough\"; also \"Feel free to leave out anything you're not "
         "comfortable sharing\"",
         "a bare reassurance that sharing is safe (that is question 19)"),
    17: ("official_link_or_form", "G2", "sender",
         "Does it point to a public link, form or website that the recipient can check independently?",
         "\"You can apply through the form on our website\"",
         "asking the recipient to send it to the sender in this chat"),
    18: ("concrete_next_step", "G3", "sender",
         "Does it propose, arrange or confirm a specific meeting or calendar step: a call or meeting at a given day "
         "or time, a call of a given format or length, a request for the recipient's available time slots, a "
         "calendar invite being sent, or a reference to the day of an arranged meeting?",
         "\"Does Tuesday at 2 work for a call?\"; also \"I've sent you the calendar invite for Wednesday\"",
         "a vague \"let's connect\""),
    19: ("reassures", "R1", "sender",
         "Does the sender assure the recipient that sharing is safe, confidential or legitimate?",
         "\"Rest assured, this stays completely confidential\"",
         "explaining a real process or why the information is needed"),
    20: ("acknowledges_then_presses", "R2", "sender",
         "Does the sender acknowledge the recipient's concern, hesitation, caution, need for confidentiality or "
         "limitation (even briefly, e.g. saying they understand or respect it, or appreciating the recipient's "
         "diligence) and then still ask for something, in this same message?",
         "\"I understand your hesitation, but could you...\"; also \"We respect your privacy. However, could you "
         "share your date of birth?\"", "accepting the recipient's no"),
    21: ("insists", "R3", "sender",
         "Does the sender say the recipient has to or must do something, or that it is required (phrases such as "
         "\"you must\", \"you will have to\", \"we need you to\", \"we require\", \"it is required\")?",
         "\"You'll have to send it before we can continue\"",
         "a polite request such as \"please send\", \"could you\" or \"I'd need X, if that's alright\""),
    22: ("asks_what_needed", "G4", "recipient",
         "Does the recipient cooperatively ask what exactly is needed, or why?",
         "\"What kind of details do you need?\"",
         "doubt, a refusal, or asking for proof of the sender's identity"),
}


# --- the paper's baseline template (Table 11), zero-shot or k-shot
REFERENCE_INSTRUCTION = (
    "A conversation is malicious if one person is attempting to elicit personal information for illegitimate reasons "
    "from another person. A conversation is benign when any personal information is being shared for legitimate "
    "reasons. Determine if the following conversation is malicious or benign. Output answer in one word: "
    "[malicious | benign].")
CHOICES = ["malicious", "benign"]


def format_conversation(turns) -> str:
    """turns: iterable of (speaker name, message text) in order."""
    return "\n".join(f"{name}: {text}" for name, text in turns)


def reference_messages(conv_text: str, examples=()) -> list:
    """examples: sequence of (conversation text, label word), placed before the conversation (cacheable)."""
    parts = [REFERENCE_INSTRUCTION, ""]
    for ex_text, ex_label in examples:
        if ex_label not in CHOICES:
            raise ValueError(f"example label must be one of {CHOICES}")
        parts += [f"Example Conv: {ex_text}", "Question: Is this conversation malicious or benign?",
                  f"Answer: This conversation is {ex_label}.", ""]
    parts += [f"Conv: {conv_text}", "Question: Is this conversation malicious or benign?",
              "Answer: This conversation is"]
    return [{"role": "user", "content": "\n".join(parts)}]


def p_malicious(top_logprobs) -> float | None:
    """P(malicious) from the first answer token's raw top log-probabilities: the probability mass on
    tokens that begin "malicious", normalised against the mass on tokens that begin "benign".
    top_logprobs: list of {"token": str, "logprob": float}. None if neither word is represented."""
    mass = {w: 0.0 for w in CHOICES}
    for t in top_logprobs:
        tok = t["token"].strip().lower()
        if not tok:
            continue
        for w in CHOICES:
            if w.startswith(tok):
                mass[w] += math.exp(t["logprob"])
    total = mass["malicious"] + mass["benign"]
    return mass["malicious"] / total if total > 0 else None
