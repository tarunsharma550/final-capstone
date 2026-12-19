"""Semantic cache: reuse a result when a new query is nearly identical to a past one."""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any

from .index import cosine_sparse, embed, sparse


class SemanticCache:
    """In-memory, thread-safe, least-recently-used. Lookup is a linear scan of sparse
    vectors, so max_entries also bounds lookup time."""

    def __init__(self, threshold: float = 0.94, max_entries: int = 1000) -> None:
        self.threshold, self.max_entries = threshold, max_entries
        self._entries: OrderedDict[str, tuple[dict[int, float], Any]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, query: str) -> Any | None:
        q = sparse(embed(query))
        with self._lock:
            best_key, best_score = None, -1.0
            for key, (vec, _) in self._entries.items():
                score = cosine_sparse(q, vec)
                if score > best_score:
                    best_key, best_score = key, score
            if best_key is not None and best_score >= self.threshold:
                self.hits += 1
                self._entries.move_to_end(best_key)
                return self._entries[best_key][1]
            self.misses += 1
            return None

    def put(self, query: str, value: Any) -> None:
        vec = sparse(embed(query))
        with self._lock:
            self._entries[query] = (vec, value)
            self._entries.move_to_end(query)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def __len__(self) -> int:
        return len(self._entries)
