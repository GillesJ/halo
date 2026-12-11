"""Identify explicit requests for the assigned writing genre before full-scale collection."""

import re

QUESTION = re.compile(
    r"^(?:why (?:does|do|is|are)|how (?:does|do)|what causes|what is the difference between)\b", re.I
)
POLITE = re.compile(r"^(?:please\s+|kindly\s+|(?:can|could|will|would) you (?:please )?)*", re.I)
REQUEST = re.compile(r"^(?:write|draft|compose|craft|tell|create|generate|produce|give|prepare)\s+(.+)", re.I)
QUALIFIER = re.compile(r"[.!?;:\n]|\b(?:about|for|that|which|where|using|on|to|of|in)\b", re.I)
ADVICE = re.compile(
    r"\b(?:plan|strategy|ideas?|outlines?|topics?|tips|advice|template|example prompts?|program|code)\b", re.I
)
FORMS = {
    "creative": re.compile(
        r"\b(?:stor(?:y|ies)|fiction|scene|poem|poetry|dialogue|fairy tale|screenplay|monologue|fable|limerick|sonnet|narrative)\b",
        re.I,
    ),
    "article": re.compile(
        r"\b(?:article|blog(?: post)?|editorial|essay|opinion piece|column|review|travel guide|magazine feature|biography)\b",
        re.I,
    ),
    "copy": re.compile(
        r"\b(?:copy|advertisement|ad copy|pitch|product description|press release|newsletter|email|letter|speech|slogan)\b",
        re.I,
    ),
    "explanatory": re.compile(r"\b(?:explanation|explainer|tutorial|guide|overview)\b", re.I),
}


def direct_request(row):
    prompt = POLITE.sub("", row["prompt"].strip(), count=1)
    if row["genre"] == "explanatory" and (
        QUESTION.match(prompt) or re.match(r"(?:explain\b|describe (?:how|why)\b)", prompt, re.I)
    ):
        return True
    request = REQUEST.match(prompt)
    if not request:
        return False
    # Inspect the requested object before its topic. "A program that counts each letter" requests code.
    head = QUALIFIER.split(request[1][:120], maxsplit=1)[0]
    return bool(FORMS[row["genre"]].search(head) and not ADVICE.search(head))
