"""Semantic cache: reuse a result when a new query is nearly identical to a past one."""

from __future__ import annotations

from typing import Any

from .index import cosine, embed


class SemanticCache:
    def __init__(self, threshold: float = 0.94) -> None:
        self.threshold = threshold
        self._entries: list[tuple[list[float], Any]] = []
        self.hits = 0
        self.misses = 0

    def get(self, query: str) -> Any | None:
        q = embed(query)
        best, best_score = None, -1.0
        for vec, value in self._entries:
            score = cosine(q, vec)
            if score > best_score:
                best, best_score = value, score
        if best is not None and best_score >= self.threshold:
            self.hits += 1
            return best
        self.misses += 1
        return None

    def put(self, query: str, value: Any) -> None:
        self._entries.append((embed(query), value))
