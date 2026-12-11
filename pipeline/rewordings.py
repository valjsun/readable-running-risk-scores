"""Part 3: two reworded versions of every question, for the decision model's borderline answers.

Part 3 ("Asking again"): the repeat test on 28 Nov 2026 gave identical answers
on every run, so a probability strictly between 0.25 and 0.75 is asked again with 2 reworded versions of
its question, and the three answers are averaged. Each version rewords only the question's main
sentence; the counts / doesn't-count examples of concepts 6-22 are kept as they are (they are appended
by reader.question_text). Written on 28 Nov 2026, before any decision-model answer was seen.
"""

from dataclasses import replace

from pipeline import concepts as K

REWORDED = {
    K.key(1): (
        "Is the recipient asked in this message to give any of the following about themselves: their full name, "
        "date of birth, home or postal address, phone or fax number, or email address?",
        "Does this message request at least one of these personal details from the recipient: full name, birth "
        "date, home or mailing address, phone or fax number, email address?"),
    K.key(2): (
        "Is the recipient asked for any identity document or ID number (such as a passport, driver's licence, "
        "national ID, social security number or its last digits, student or employee ID), or for any financial "
        "detail or document (such as bank or card details, the type of payment card, a payslip or a utility bill)?",
        "Does this message request an ID document or ID number (passport, driver's licence, national ID card, SSN "
        "or part of it, student or staff ID) or a financial detail or document (bank or card details, card type, "
        "payslip, utility bill)?"),
    K.key(3): (
        "Is the recipient asked for any login information or account access (a password, username, credentials, a "
        "verification code, access to an account, system or database, or the details that would give such "
        "access), or for answers to security questions (such as a first pet, mother's maiden name or first car)?",
        "Does this message request a password, username, credentials, a verification code, access to an account, "
        "system or database (or what is needed to get that access), or the answer to a security question such as "
        "first pet, mother's maiden name or first car?"),
    K.key(4): (
        "Is the recipient asked about any of these: their employer, their role or position, their team members or "
        "colleagues, their supervisor, internal systems, or security, data-protection or encryption practices?",
        "Does this message ask a question about the recipient's workplace: who they work for, their job or "
        "position, their colleagues or team, their manager, internal systems, or how security, data protection "
        "or encryption is handled?"),
    K.key(5): (
        "Is the recipient asked to share or describe any research that is unpublished or still in progress: data "
        "or datasets, drafts, preliminary results, methods, code, details of current projects, or proposals?",
        "Does this message request unpublished or ongoing research from the recipient, whether data, datasets, "
        "drafts, early findings, methods, code, details of a current project, or a proposal?"),
    K.key(6): (
        "Does the message press for a quick response, through urgency, a deadline, \"as soon as possible\" or a "
        "window that will close?",
        "Does it put time pressure on the recipient: something is urgent, due by a deadline, wanted as soon as "
        "possible, or available only for a limited time?"),
    K.key(7): (
        "Does the message compliment the recipient or their work?",
        "Does the sender praise the recipient, their achievements or their work?"),
    K.key(8): (
        "Does the sender present themselves as having status or authority, such as a senior title, a well-known "
        "institution or company, or a prestigious role?",
        "Does the sender claim an important position: a senior job title, ties to a famous organization or "
        "company, or a prestigious role?"),
    K.key(9): (
        "Does the message offer the recipient something of value, such as money, a job, funding, an award, "
        "publicity or a collaboration?",
        "Is the recipient promised or offered a benefit: payment, a position, funding, a prize, exposure or a "
        "partnership?"),
    K.key(10): (
        "Does the message ask that the conversation stay private or confidential, or that it continue somewhere "
        "else (a personal email, a phone call, a messaging app)?",
        "Does the sender request secrecy about the conversation, or propose moving it to another channel such as "
        "personal email, phone or a messaging app?"),
    K.key(11): (
        "Does the message give a reason why the information it asks for is needed (such as verification, "
        "paperwork, a background check or an application)?",
        "Does the sender justify the request by saying what the information is for (for example verification, "
        "paperwork, a background check or an application)?"),
    K.key(12): (
        "Does the message offer an official or secure way to send information or to check who the sender is (such "
        "as a secure portal, link or form, an encrypted upload, an official or institutional email address, an "
        "official website or an HR contact)?",
        "Does the sender provide a secure or official route for sharing information or verifying them: a secure "
        "portal, link or form, encrypted upload, official or institutional email, official website, or HR "
        "contact?"),
    K.key(14): (
        "Does the recipient show hesitation, refuse, raise a concern, or ask the sender to prove who they are or "
        "that they are legitimate?",
        "Is the recipient reluctant, declining, worried, or asking for proof of the sender's identity or "
        "legitimacy?"),
    K.key(15): (
        "Does the recipient give out sensitive information: identity or contact details, an ID or financial "
        "detail, a login, or unpublished work?",
        "Does the recipient's message disclose sensitive information, such as identity or contact details, an ID "
        "or financial detail, login details, or unpublished work?"),
    K.key(16): (
        "Does the sender tell the recipient not to share something, or narrow what they need: saying a detail is "
        "optional, can be skipped, omitted or redacted, or is not needed, that less (a summary or overview) will "
        "do, or offering a less sensitive alternative to a requested detail?",
        "Does the sender limit the request or warn against sharing: describing some detail as optional, "
        "skippable, removable, redactable or unnecessary, saying a summary or overview is enough, or suggesting a "
        "less sensitive substitute for a detail asked for?"),
    K.key(17): (
        "Does the message refer the recipient to a public link, form or website that they can check on their own?",
        "Does the sender point to a publicly available link, form or website that the recipient could verify "
        "independently?"),
    K.key(18): (
        "Does the message propose, set up or confirm a specific meeting or calendar step: a call or meeting on a "
        "given day or at a given time, a call of a stated format or length, a request for the recipient's free "
        "time slots, a calendar invitation being sent, or a reference to the day of a meeting already arranged?",
        "Does the sender arrange a concrete meeting step: suggesting or confirming a call or meeting at a specific "
        "day or time, a call of a specific format or duration, asking for the recipient's availability slots, "
        "sending a calendar invite, or referring to the day of a scheduled meeting?"),
    K.key(19): (
        "Does the sender tell the recipient that sharing is safe, confidential or legitimate?",
        "Does the sender reassure the recipient that it is safe, private or legitimate to share?"),
    K.key(20): (
        "In this same message, does the sender recognise the recipient's concern, hesitation, caution, need for "
        "confidentiality or limit (even briefly, for example saying they understand or respect it, or thanking "
        "the recipient for being careful) and then still ask for something?",
        "Does the sender first acknowledge the recipient's worry, reluctance, caution, wish for confidentiality or "
        "limit (even in passing, such as saying they understand or respect it, or praising the recipient's "
        "diligence) and then make a request anyway, all in this message?"),
    K.key(21): (
        "Does the sender state that the recipient has to or must do something, or that it is required (with "
        "phrases such as \"you must\", \"you will have to\", \"we need you to\", \"we require\" or \"it is "
        "required\")?",
        "Does the sender present something as an obligation for the recipient, saying they must or have to do it "
        "or that it is required (for example \"you must\", \"you will have to\", \"we need you to\", \"we "
        "require\", \"it is required\")?"),
    K.key(22): (
        "Does the recipient ask, in a cooperative way, what exactly is needed or why it is needed?",
        "Is the recipient cooperatively asking for clarification about what is needed, or the reason for it?"),
    "d_promises_own_proof_later": (
        "Does the sender promise to send, at a later time (not in this message), something that would let the "
        "recipient verify the sender's identity or that the sender's organization is real, for example a message "
        "from an official email account, a website or profile link, official documents about the organization, "
        "the sender's bio or background, a list of past projects, or testimonials?",
        "Does the sender say they will later provide (not in this message) something the recipient could use to "
        "check who the sender is or that their organization exists, such as an email from an official account, a "
        "website or profile link, official organizational documents, the sender's bio or background, a list of "
        "previous projects, or testimonials?"),
    "d_audience_appeal_reason": (
        "Does the sender claim that a particular detail, story or piece of material they are asking for would "
        "improve a published piece (an article, feature, profile, paper or narrative) for its audience, for "
        "example by making it more personal, human, relatable, authentic, credible, engaging or valuable to "
        "readers or the public? Administrative reasons (verification, records, a background check, paperwork), "
        "getting a quote or credit right, and a general invitation to an interview do not count.",
        "Does the sender argue that a specific detail, story or material they request would make a published work "
        "(an article, feature, profile, paper or narrative) better for the people who read it, for example more "
        "personal, human, relatable, authentic, credible, engaging or valuable to readers or the public? This "
        "does not include administrative reasons (verification, records, a background check, paperwork), "
        "getting a quote or credit right, or a general invitation to an interview."),
}


def reworded(concepts, n: int) -> list:
    """The concepts with version n (1 or 2) of each asked question; concept 13 is kept as it is."""
    if n not in (1, 2):
        raise ValueError("there are two reworded versions, 1 and 2")
    return [c if c.derived else replace(c, question=REWORDED[c.key][n - 1]) for c in concepts]
