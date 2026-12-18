"""Lightweight tokenizer used for chunk budgeting.

This is a regex word/punctuation tokenizer, an approximation of sub-word
tokenizers such as tiktoken. It has no dependencies and is deterministic.
"""

from __future__ import annotations

import re

_TOKEN = re.compile(r"\w+|[^\w\s]")


def token_spans(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in _TOKEN.finditer(text)]


def count_tokens(text: str) -> int:
    return len(token_spans(text))


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())
