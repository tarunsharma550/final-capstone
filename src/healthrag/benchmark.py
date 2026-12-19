"""Measure how many prompt tokens the pipeline saves versus context stuffing."""

from __future__ import annotations

from .workflow import Workflow


def measure_token_reduction(workflow: Workflow, questions: list[str], repeats: int = 1) -> dict:
    """Ask every question once, then `repeats` more times, and compare context tokens
    sent to an LLM against the baseline of stuffing the full source chunks.

    no_cache: only queries that missed the cache, so it isolates pruning and compact
              cited lines. Unaffected by how warm the cache was beforehand.
    overall:  every query, including cache hits, which send zero tokens.
    """
    rows = [workflow.run(q) for _ in range(1 + repeats) for q in questions]
    pct = lambda rs: round((1 - sum(r["context_tokens"] for r in rs) / sum(r["baseline_tokens"] for r in rs)) * 100, 1)
    missed = [r for r in rows if not r["cache_hit"]]
    return {
        "queries": len(rows),
        "cache_hits": len(rows) - len(missed),
        "no_cache_baseline_tokens": sum(r["baseline_tokens"] for r in missed),
        "no_cache_context_tokens": sum(r["context_tokens"] for r in missed),
        "no_cache_reduction_pct": pct(missed),
        "overall_reduction_pct": pct(rows),
    }
