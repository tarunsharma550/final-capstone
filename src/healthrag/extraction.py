"""Rule-based fact extraction: (head, relation, tail) triples plus name resolution.

Extraction is pattern based (no LLM), so it only understands the sentence
shapes listed below. Names are resolved to canonical ids: brand names map to
the generic drug name, conditions map to their ICD-10 code.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .chunking import Chunk

_ENT = r"[A-Z][\w\-]*(?: [A-Z0-9][\w\-]*)*"

RELATION_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("INTERACTS_WITH", re.compile(rf"^({_ENT}) interacts with ({_ENT})$")),
    ("CONTRAINDICATED_IN", re.compile(rf"^({_ENT}) is contraindicated in ({_ENT})$")),
    ("INHIBITS", re.compile(rf"^({_ENT}) inhibits ({_ENT})$")),
    ("REQUIRES_POLICY", re.compile(rf"^({_ENT}) requires ({_ENT})$")),
    ("COVERED_BY", re.compile(rf"^({_ENT}) is covered under ({_ENT})$")),
]
BRAND_PATTERN = re.compile(rf"^({_ENT}) is the brand name of ([a-z][\w\-]*)$")
ICD_PATTERN = re.compile(rf"^({_ENT}) is coded as ICD-10 ([A-Z]\d{{2}}(?:\.\d+)?)$")


@dataclass(frozen=True)
class Triple:
    head: str  # canonical id
    relation: str
    tail: str  # canonical id
    provenance: str  # chunk_id the fact came from


@dataclass
class Extraction:
    triples: list[Triple] = field(default_factory=list)
    lexicon: dict[str, str] = field(default_factory=dict)  # lowercase surface form -> canonical id
    labels: dict[str, str] = field(default_factory=dict)  # canonical id -> display label


def sentences(text: str) -> list[str]:
    flat = " ".join(text.split())
    return [s.rstrip(".!? ") for s in re.split(r"(?<=[.!?])\s+", flat) if s.strip()]


def extract(chunks: list[Chunk]) -> Extraction:
    out = Extraction()

    # Pass 1: aliases, so relation sentences can be resolved regardless of order.
    for chunk in chunks:
        for s in sentences(chunk.text):
            if m := BRAND_PATTERN.match(s):
                brand, generic = m.group(1), m.group(2)
                out.lexicon[brand.lower()] = generic
                out.lexicon[generic] = generic
                out.labels[generic] = f"{brand} ({generic})"
            elif m := ICD_PATTERN.match(s):
                name, code = m.group(1), m.group(2).lower()
                cid = f"icd10:{code}"
                out.lexicon[name.lower()] = cid
                out.lexicon[code] = cid
                out.labels[cid] = f"{name} (ICD-10 {code.upper()})"

    def resolve(name: str) -> str:
        cid = out.lexicon.get(name.lower())
        if cid is None:
            cid = name.lower()
            out.lexicon[cid] = cid
            out.labels[cid] = name
        return cid

    # Pass 2: relations.
    for chunk in chunks:
        for s in sentences(chunk.text):
            for relation, pattern in RELATION_PATTERNS:
                if m := pattern.match(s):
                    head, tail = resolve(m.group(1)), resolve(m.group(2))
                    out.triples.append(Triple(head, relation, tail, chunk.chunk_id))
                    break
    return out
