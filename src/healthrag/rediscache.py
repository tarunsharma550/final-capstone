"""Semantic cache backed by Redis, with an in-memory fallback.

Each entry is a Redis string holding JSON {embedding, value}. Lookup scans the
cache keys and compares cosine similarity in Python: simple and fine for
hundreds of entries, but not a Redis vector index (RediSearch) for large caches.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import Any

from .cache import SemanticCache
from .config import Settings
from .index import cosine_sparse, embed, sparse

log = logging.getLogger(__name__)


class RedisSemanticCache:
    def __init__(self, client, threshold: float = 0.94, ttl_seconds: int = 3600,
                 prefix: str = "healthrag:cache:") -> None:
        self.client, self.threshold, self.ttl, self.prefix = client, threshold, ttl_seconds, prefix
        self.hits = 0
        self.misses = 0

    def get(self, query: str) -> Any | None:
        q = sparse(embed(query))
        best, best_score = None, -1.0
        for key in self.client.scan_iter(match=f"{self.prefix}*"):
            raw = self.client.get(key)
            if raw is None:  # expired between scan and get
                continue
            entry = json.loads(raw)
            score = cosine_sparse(q, {int(i): v for i, v in entry["embedding"]})
            if score > best_score:
                best, best_score = entry["value"], score
        if best is not None and best_score >= self.threshold:
            self.hits += 1
            return best
        self.misses += 1
        return None

    def put(self, query: str, value: Any) -> None:
        key = self.prefix + hashlib.sha256(query.encode()).hexdigest()[:24]
        self.client.set(key, json.dumps({"embedding": sorted(sparse(embed(query)).items()), "value": value}), ex=self.ttl)


def get_cache(settings: Settings | None = None):
    """Redis if REDIS_URL is set and reachable, otherwise an in-memory cache."""
    settings = settings or Settings()
    url = os.environ.get("REDIS_URL")
    if url:
        try:
            import redis

            client = redis.Redis.from_url(url)
            client.ping()
            return RedisSemanticCache(client, settings.cache_threshold)
        except Exception as exc:  # unreachable server, bad URL, missing package
            log.warning("Redis unavailable (%s); using in-memory cache", exc)
    return SemanticCache(settings.cache_threshold)
