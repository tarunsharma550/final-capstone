"""Hashing text embeddings and a brute-force cosine vector index.

The embedding is a signed feature-hashing vector over unigrams and bigrams.
It is deterministic and dependency-free, but it is lexical, not semantic: it
stands in for a real model (e.g. BAAI/bge-base-en-v1.5). The index is an exact
linear scan, fine for thousands of vectors; swap in HNSW for larger corpora.
"""

from __future__ import annotations

import hashlib
import math

from .tokenizer import words

DIM = 256


def embed(text: str, dim: int = DIM) -> list[float]:
    toks = words(text)
    feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
    vec = [0.0] * dim
    for f in feats:
        h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "big")
        vec[h % dim] += 1.0 if (h >> 63) & 1 else -1.0
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm else vec


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))  # vectors are L2-normalised


def sparse(vec: list[float]) -> dict[int, float]:
    """Hashed vectors have few non-zero entries; comparing only those is much faster."""
    return {i: v for i, v in enumerate(vec) if v}


def cosine_sparse(a: dict[int, float], b: dict[int, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(i, 0.0) for i, v in a.items())


class VectorIndex:
    def __init__(self) -> None:
        self._ids: list[str] = []
        self._vecs: list[list[float]] = []

    def add(self, item_id: str, text: str) -> None:
        self._ids.append(item_id)
        self._vecs.append(embed(text))

    def search(self, query: str, k: int = 3) -> list[tuple[str, float]]:
        q = embed(query)
        scored = [(i, cosine(q, v)) for i, v in zip(self._ids, self._vecs)]
        scored.sort(key=lambda p: (-p[1], p[0]))
        return scored[:k]

    def __len__(self) -> int:
        return len(self._ids)
