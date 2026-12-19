"""Refusal rules: no diagnosis, no prescribing or dosing advice.

Keyword patterns on the (already redacted) question. Paraphrases can slip past,
so the answer step is also limited to restating documented graph facts.
"""

from __future__ import annotations

import re

_SUBJ = r"(?:i|he|she|they|we|my \w+|the patient|this patient)"
_PATTERNS = [
    ("diagnosis", re.compile(
        rf"\b(?:diagnose|do {_SUBJ} have|does {_SUBJ} have|am i (?:having|suffering)|"
        rf"what(?:'s| is) wrong with|what (?:disease|condition|illness) (?:do|does) {_SUBJ})\b", re.I)),
    ("prescription", re.compile(
        rf"\b(?:prescribe|(?:can|should|may|could) {_SUBJ} (?:take|use|start|stop|be given)|"
        rf"what (?:drug|medication|medicine|dose|dosage) should {_SUBJ}|"
        rf"which (?:drug|medication|medicine) should {_SUBJ}|"
        rf"what should {_SUBJ} take|"
        rf"recommend (?:a |an |the best )?(?:drug|medication|medicine|treatment|dose|dosage))\b", re.I)),
]

REFUSAL_MESSAGE = (
    "I can't diagnose conditions or prescribe, recommend or dose medication. "
    "I can only report documented facts from the knowledge graph, such as drug "
    "interactions, contraindications and coverage rules. Please consult a licensed clinician."
)


def check_request(question: str) -> str | None:
    """Return 'diagnosis' or 'prescription' if the question asks for one, else None."""
    for kind, pattern in _PATTERNS:
        if pattern.search(question):
            return kind
    return None
