"""Per-query telemetry records, optionally appended to a JSONL file."""

from __future__ import annotations

import json
import time
from pathlib import Path


class TelemetryStore:
    def __init__(self, path: str | Path | None = None, max_events: int = 10_000) -> None:
        """Keeps the newest max_events in memory (the JSONL file, if any, keeps everything)."""
        self.path = Path(path) if path else None
        self.max_events = max_events
        self.events: list[dict] = []
        if self.path and self.path.exists():
            self.events = [json.loads(l) for l in self.path.read_text().splitlines() if l]

    def record(self, event: dict) -> dict:
        event = {"ts": time.time(), **event}
        self.events.append(event)
        if len(self.events) > self.max_events:
            del self.events[: len(self.events) - self.max_events]
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(json.dumps(event) + "\n")
        return event

    def query(self, limit: int = 20, cache_hit: bool | None = None) -> list[dict]:
        rows = [e for e in self.events if cache_hit is None or e.get("cache_hit") == cache_hit]
        return rows[-limit:]

    def summary(self) -> dict:
        n = len(self.events)
        if not n:
            return {"queries": 0}
        base = sum(e.get("baseline_tokens", 0) for e in self.events)
        used = sum(e.get("context_tokens", 0) for e in self.events)
        return {
            "queries": n,
            "refused": sum(bool(e.get("refused")) for e in self.events),
            "blocked": sum(e.get("outcome") == "blocked" for e in self.events),
            "shed": sum(e.get("outcome") == "shed" for e in self.events),
            "errors": sum(e.get("outcome") == "error" for e in self.events),
            "cache_hit_ratio": sum(bool(e.get("cache_hit")) for e in self.events) / n,
            "baseline_tokens": base, "context_tokens": used,
            "token_reduction": (base - used) / base if base else 0.0,
        }
