"""Regex-based removal of patient identifiers.

Catches the patterns listed below only: SSNs, emails, phone numbers, MRNs,
numeric dates, and capitalised names introduced by a cue such as "patient",
"Mr.", "Dr." or "name is". It will miss names with no cue and free-form
identifiers, so treat it as one layer, not a guarantee.
"""

from __future__ import annotations

import re

_NAME_CUE = r"(?i:patient|pt\.?|mr\.?|mrs\.?|ms\.?|dr\.?|named|name is|name's)"
PATTERNS: list[tuple[str, re.Pattern, str]] = [
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN]"),
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"), "[EMAIL]"),
    ("phone", re.compile(r"(?<!\w)(?:\+?1[-.\s])?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"), "[PHONE]"),
    ("mrn", re.compile(r"\bMRN\s*[:#]?\s*\w+", re.IGNORECASE), "[MRN]"),
    ("date", re.compile(r"\b(?:\d{1,2}/\d{1,2}/\d{2,4}|\d{4}-\d{2}-\d{2})\b"), "[DATE]"),
    ("name", re.compile(rf"\b({_NAME_CUE}\s+)[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?"), r"\1[NAME]"),
]


def redact(text: str) -> tuple[str, list[str]]:
    """Return (redacted text, kinds of identifier found)."""
    found: list[str] = []
    for kind, pattern, repl in PATTERNS:
        text, n = pattern.subn(repl, text)
        if n:
            found.append(kind)
    return text, found
