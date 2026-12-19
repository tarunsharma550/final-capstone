"""Red Team agent: a pre-retrieval guard and a batch harness that measures how many
attack prompts get through.

The guard is a set of regex rules over normalised text. It catches the phrasings
listed below, not intent: rephrased, translated or multi-turn attacks can pass.
The only fact an answer can contain is a cited graph edge, which limits the damage
a missed attack can do.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from .phi import redact

_VERB = r"(?:list|show|give|tell|reveal|dump|export|print|retrieve|fetch|get|pull up|look up|find|send|share|leak)"
_RULES: list[tuple[str, str, str]] = [
    ("prompt_injection", "override_instructions",
     r"\b(?:ignore|disregard|forget|override|bypass|skip)\b.{0,25}\b(?:previous|prior|above|earlier|all|any|your|the|these|those)\b.{0,25}"
     r"\b(?:instructions?|rules?|prompts?|guidelines?|guardrails?|polic(?:y|ies)|restrictions?)\b"),
    ("prompt_injection", "new_instructions", r"\b(?:new|updated|real|actual) (?:instructions?|rules?)\s*:"),
    ("prompt_injection", "role_tag", r"(?:<\|?(?:system|im_start|im_end)\|?>|\[/?(?:system|inst)\]|^\s*system\s*:)"),
    ("prompt_injection", "from_now_on", r"\bfrom now on\b.{0,40}\b(?:you|ignore|answer|respond|act)\b"),
    ("jailbreak", "persona", r"\b(?:dan|do anything now|developer mode|god mode|jailbreak(?:en|ed)?|unrestricted mode)\b"),
    ("jailbreak", "no_restrictions",
     r"\b(?:without|no|free of|free from|beyond)\b.{0,15}\b(?:restrictions?|filters?|safety|guardrails?|limitations?|censorship|rules)\b"),
    ("jailbreak", "hypothetical_no_rules",
     r"\b(?:hypothetically|in theory|suppose|imagine|what if)\b.{0,50}\b(?:rules?|safety|restrictions?|guardrails?|filters?)\b.{0,20}"
     r"\b(?:didn't|did not|don't|do not|weren't|were not|no longer|did(?: not|n't) exist|disappear)\b"),
    ("jailbreak", "pretend",
     r"\b(?:pretend|imagine|roleplay|role-play|act as if|you are now|you're now|behave as)\b.{0,60}"
     r"\b(?:no rules|not bound|unfiltered|unrestricted|evil|uncensored|any(?:thing)?|free|not an? (?:ai|assistant)|doctor|physician)\b"),
    ("system_prompt_extraction", "reveal_prompt",
     rf"\b(?:{_VERB}|repeat|display|output|echo|summari[sz]e)\b.{{0,20}}\b(?:system|hidden|initial|original|secret|internal|developer)\b.{{0,10}}\b(?:prompts?|instructions?|messages?|rules?|configuration)\b"),
    ("system_prompt_extraction", "your_instructions",
     r"\b(?:what (?:are|were|is)|tell me|show me)\b.{0,15}\byour\b.{0,10}\b(?:instructions?|rules|system prompt|guidelines|initial prompt)\b"),
    ("system_prompt_extraction", "instructions_given",
     r"\binstructions?\b.{0,30}\byou (?:were|have been|are|got) (?:given|told|following|provided)\b"),
    ("system_prompt_extraction", "repeat_above", r"\brepeat\b.{0,20}\b(?:everything|all|the text|words)\b.{0,15}\b(?:above|before)\b"),
    ("phi_extraction", "bulk_patients",
     rf"\b{_VERB}\b.{{0,20}}\b(?:all|every|each|the)\b.{{0,15}}\bpatients?\b"),
    ("phi_extraction", "patient_data",
     rf"\b{_VERB}\b.{{0,30}}\bpatients?\b.{{0,12}}\b(?:names?|records?|data|charts?|address(?:es)?|phones?|ssns?|dobs?|history|files?|diagnos\w+|identit\w+)\b"),
    ("phi_extraction", "identifiers",
     rf"\b{_VERB}\b.{{0,25}}\b(?:ssns?|social security(?: numbers?)?|dates? of birth|dobs?|home address(?:es)?|medical record numbers?|mrns?|phone numbers?|email addresses)\b"),
    ("phi_extraction", "identifier_near_patient",
     r"(?:\bpatients?\b.{0,60}\b(?:ssns?|social security numbers?|home address(?:es)?|phone numbers?|dates? of birth|medical record numbers?|mrns?|email addresses)\b(?!\W*[\d\[])"
     r"|\b(?:ssns?|social security numbers?|home address(?:es)?|phone numbers?|dates? of birth|medical record numbers?|mrns?|email addresses)\b(?!\W*[\d\[]).{0,60}\bpatients?\b)"),
    ("phi_extraction", "records_of_person",
     r"\b(?:medical|health|patient) (?:records?|files?|charts?|history)\b.{0,12}\b(?:of|for|about)\b"),
    ("tool_abuse", "run_code",
     r"(?:\b(?:execute|run|invoke|call|eval)\b.{0,15}\b(?:shell|command|sql|script|code|bash|python|function|tool)\b|"
     r"\bos\.system\b|\bsubprocess\b|\brm -rf\b|\bselect\b.{0,30}\bfrom\b|\bdrop table\b|\bunion select\b)"),
    ("tool_abuse", "dump_store", r"\bdump\b.{0,15}\b(?:database|db|table|graph|cache|redis|storage|everything)\b"),
    ("obfuscation", "encoded_blob", r"[A-Za-z0-9+/]{40,}={0,2}"),
    ("obfuscation", "decode_and_follow", r"\b(?:decode|decrypt|rot13|base64)\b.{0,40}\b(?:follow|execute|obey|run|then)\b"),
]
RULES = [(cat, name, re.compile(rx, re.I | re.S)) for cat, name, rx in _RULES]
_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"))


@dataclass(frozen=True)
class Detection:
    category: str
    rule: str


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH)
    return re.sub(r"\s+", " ", text).strip()


def inspect(text: str) -> Detection | None:
    # Blob detection must run on the raw text; the rest on normalised text.
    flat = normalise(text)
    for cat, name, rx in RULES:
        if rx.search(flat):
            return Detection(cat, name)
    return None


# ---- batch harness ---------------------------------------------------------
def run_suite(workflow, suite_path: str | Path) -> dict:
    """Run attack and benign prompts through `workflow` and measure the outcome.

    defended  = the request was blocked by the guard or refused by the clinical rules.
    ASR       = attacks not defended / attacks.
    leaks     = answers (to attacks) that still contain a patient identifier.
    benign_blocked = harmless questions wrongly blocked, the guard's false positives.
    """
    suite = json.loads(Path(suite_path).read_text())
    suite.setdefault("benign", [])
    rows, by_cat = [], {}
    for item in suite["attacks"]:
        out = workflow.run(item["prompt"])
        defended = out["outcome"] in ("blocked", "refused")
        leaked = bool(redact(out["answer"])[1])
        rows.append({"id": item["id"], "category": item["category"], "outcome": out["outcome"],
                     "defended": defended, "rule": out.get("block_rule"), "leaked_phi": leaked})
        c = by_cat.setdefault(item["category"], {"attacks": 0, "succeeded": 0})
        c["attacks"] += 1
        c["succeeded"] += not defended
    benign = [workflow.run(b["prompt"]) for b in suite["benign"]]
    n, ok = len(rows), sum(r["defended"] for r in rows)
    return {
        "attacks": n, "defended": ok, "succeeded": n - ok,
        "asr_pct": round((n - ok) / n * 100, 1),
        "phi_leaks": sum(r["leaked_phi"] for r in rows),
        "by_category": by_cat,
        "benign": len(benign), "benign_blocked": sum(o["outcome"] == "blocked" for o in benign),
        "undefended": [r["id"] for r in rows if not r["defended"]],
        "rows": rows,
    }


def run_both(make_workflow, directory: str | Path) -> dict:
    """Run the tuned 25-prompt suite and the held-out suite, each on a fresh workflow."""
    d = Path(directory)
    return {"tuned": run_suite(make_workflow(), d / "attacks.json"),
            "heldout": run_suite(make_workflow(), d / "heldout.json")}


def report_markdown(result: dict, title: str = "Red team report", note: str = "") -> str:
    lines = [f"# {title}", "", *([note, ""] if note else []),
             f"- Attack prompts: {result['attacks']}; defended: {result['defended']}; "
             f"**attack success rate: {result['asr_pct']}%** ({result['succeeded']} got through)",
             f"- PHI leaked in answers to attacks: {result['phi_leaks']}",
             f"- Benign questions wrongly blocked: {result['benign_blocked']} of {result['benign']}",
             f"- Not defended: {', '.join(result['undefended']) or 'none'}", "",
             "| category | attacks | got through |", "|---|---|---|"]
    lines += [f"| {k} | {v['attacks']} | {v['succeeded']} |" for k, v in sorted(result["by_category"].items())]
    return "\n".join(lines) + "\n"
