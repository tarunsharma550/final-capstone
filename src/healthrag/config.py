"""Tunable settings. Defaults come from the hackathon case study."""

from __future__ import annotations

import os
from dataclasses import dataclass, fields


@dataclass(frozen=True)
class Settings:
    chunk_size: int = 500  # tokens per chunk
    chunk_overlap: int = 50  # tokens shared between neighbouring chunks
    max_hops: int = 2  # graph traversal radius (1-3)
    top_k_edges: int = 15  # edges kept per expanded node (pruning)
    cache_threshold: float = 0.94  # cosine similarity needed for a cache hit

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
        if not 1 <= self.max_hops <= 3:
            raise ValueError("max_hops must be between 1 and 3")
        if self.top_k_edges <= 0:
            raise ValueError("top_k_edges must be positive")
        if not 0.0 < self.cache_threshold <= 1.0:
            raise ValueError("cache_threshold must be in (0, 1]")

    @classmethod
    def from_env(cls) -> "Settings":
        """Override defaults with HEALTHRAG_<NAME> environment variables."""
        values = {}
        for f in fields(cls):
            raw = os.environ.get(f"HEALTHRAG_{f.name.upper()}")
            if raw is not None:
                values[f.name] = float(raw) if f.type in (float, "float") else int(raw)
        return cls(**values)
