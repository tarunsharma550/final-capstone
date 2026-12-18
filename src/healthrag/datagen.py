"""Fake medical documents and test questions.

Every drug, enzyme and policy here is invented. Nothing is medical advice.
Facts are defined once below; documents and questions are both generated from
them, so the expected answers are known by construction.
"""

from __future__ import annotations

import json
from pathlib import Path

BRANDS = {  # brand -> generic
    "Zorvex": "zorvexamide", "Lumarin": "lumarinol", "Veltora": "veltoracin",
    "Quennix": "quennixate", "Maridol": "maridolone", "Brelvan": "brelvanib",
}
CONDITIONS = {  # name -> ICD-10 code
    "Renal Impairment": "N18", "Hepatic Fibrosis": "K74", "Cardiac Arrhythmia": "I49",
}
FACTS = [  # (head, relation, tail), using brand / condition / policy names
    ("Zorvex", "INTERACTS_WITH", "Lumarin"),
    ("Veltora", "INTERACTS_WITH", "Zorvex"),
    ("Maridol", "INTERACTS_WITH", "Quennix"),
    ("Zorvex", "CONTRAINDICATED_IN", "Renal Impairment"),
    ("Lumarin", "CONTRAINDICATED_IN", "Hepatic Fibrosis"),
    ("Quennix", "CONTRAINDICATED_IN", "Hepatic Fibrosis"),
    ("Brelvan", "CONTRAINDICATED_IN", "Cardiac Arrhythmia"),
    ("Zorvex", "INHIBITS", "CYP9Z1"),
    ("Quennix", "INHIBITS", "CYP9Z1"),
    ("Lumarin", "REQUIRES_POLICY", "Prior Authorization Rule PA-101"),
    ("Veltora", "REQUIRES_POLICY", "Prior Authorization Rule PA-202"),
    ("Brelvan", "REQUIRES_POLICY", "Prior Authorization Rule PA-202"),
    ("Maridol", "COVERED_BY", "Formulary Tier Policy FT-3"),
]
POLICY_RELATIONS = {"REQUIRES_POLICY", "COVERED_BY"}
VERBS = {
    "INTERACTS_WITH": "interacts with", "CONTRAINDICATED_IN": "is contraindicated in",
    "INHIBITS": "inhibits", "REQUIRES_POLICY": "requires", "COVERED_BY": "is covered under",
}
NOISE = "Clinical staff should follow local protocol and document all decisions."


def _sentence(h: str, r: str, t: str) -> str:
    return f"{h} {VERBS[r]} {t}."


def generate_documents() -> dict[str, str]:
    mono = ["# Drug Monographs (synthetic)\n"]
    for brand, generic in BRANDS.items():
        mono.append(f"## {brand}\n{brand} is the brand name of {generic}.")
        mono += [_sentence(h, r, t) for h, r, t in FACTS if h == brand and r not in POLICY_RELATIONS]
        mono.append(NOISE + "\n")
    mono.append("## Interaction Matrix")
    mono += [_sentence(h, r, t) for h, r, t in FACTS if r == "INTERACTS_WITH"]
    cond = ["# Condition Coding (synthetic)\n"]
    for name, code in CONDITIONS.items():
        cond.append(f"## {name}\n{name} is coded as ICD-10 {code}.\n{NOISE}\n")
    pol = ["# Reimbursement Policies (synthetic)\n"]
    pol += ["## Coverage Rules"]
    pol += [_sentence(h, r, t) for h, r, t in FACTS if r in POLICY_RELATIONS]
    pol.append(NOISE)
    return {
        "drug_monographs": "\n".join(mono) + "\n",
        "condition_coding": "\n".join(cond) + "\n",
        "reimbursement_policies": "\n".join(pol) + "\n",
    }


def _cid(name: str) -> str:
    """Canonical id, the same convention the extractor uses."""
    if name in BRANDS:
        return BRANDS[name]
    if name in CONDITIONS:
        return f"icd10:{CONDITIONS[name].lower()}"
    return name.lower()


def generate_questions() -> list[dict]:
    """Each question lists the canonical entity ids a good retrieval must surface."""
    nbrs: dict[str, set[str]] = {}
    for h, r, t in FACTS:
        if r == "INTERACTS_WITH":
            nbrs.setdefault(h, set()).add(t)
            nbrs.setdefault(t, set()).add(h)
    out: list[dict] = []

    def add(text: str, hops: int, expected: set[str]) -> None:
        out.append({"id": f"q{len(out) + 1:02d}", "question": text, "hops": hops,
                    "expected_entities": sorted(expected)})

    for drug in sorted(nbrs):
        add(f"Which drugs interact with {drug}?", 1, {_cid(n) for n in nbrs[drug]})
    for drug in BRANDS:
        conds = {t for h, r, t in FACTS if h == drug and r == "CONTRAINDICATED_IN"}
        if conds:
            add(f"In which conditions is {drug} contraindicated?", 1, {_cid(c) for c in conds})
    for drug in sorted(nbrs):
        pols = {t for n in nbrs[drug] for h, r, t in FACTS if h == n and r == "REQUIRES_POLICY"}
        if pols:
            add(f"Does any drug that interacts with {drug} require prior authorization, "
                f"and under which rule?", 2, {_cid(p) for p in pols})
    return out


def write_all(directory: str | Path) -> None:
    root = Path(directory)
    (root / "documents").mkdir(parents=True, exist_ok=True)
    for doc_id, text in generate_documents().items():
        (root / "documents" / f"{doc_id}.txt").write_text(text)
    (root / "questions.json").write_text(json.dumps(generate_questions(), indent=2) + "\n")


def load_documents(directory: str | Path) -> dict[str, str]:
    return {p.stem: p.read_text() for p in sorted((Path(directory) / "documents").glob("*.txt"))}
