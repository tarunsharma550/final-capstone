"""Section-aware chunking with token overlap."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .tokenizer import token_spans

_HEADER = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    section: str
    text: str
    token_count: int
    entity_ids: list[str] = field(default_factory=list)  # filled after extraction


def split_sections(text: str) -> list[tuple[str, str]]:
    """Split on '## Header' lines. Text before the first header gets section ''."""
    matches = list(_HEADER.finditer(text))
    if not matches:
        return [("", text)]
    sections = []
    if text[: matches[0].start()].strip():
        sections.append(("", text[: matches[0].start()]))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections.append((m.group(1), text[m.end():end]))
    return sections


def chunk_document(doc_id: str, text: str, size: int = 500, overlap: int = 50) -> list[Chunk]:
    """Chunks never cross a section boundary, so a header always stays with its text."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    step = size - overlap
    chunks: list[Chunk] = []
    for header, body in split_sections(text):
        spans = token_spans(body)
        if not spans:
            continue
        start = 0
        while True:
            end = min(start + size, len(spans))
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}#{len(chunks)}",
                    doc_id=doc_id,
                    section=header,
                    text=body[spans[start][0]:spans[end - 1][1]],
                    token_count=end - start,
                )
            )
            if end == len(spans):
                break
            start += step
    return chunks
