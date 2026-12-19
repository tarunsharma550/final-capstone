"""LangGraph workflow: redact -> guard -> cache -> retrieve -> answer -> verify -> finalize.

    redact -> guard --refused--> refuse ------------------------------> finalize
                  |--ok--> cache_lookup --hit-----------------------------^
                               |--miss--> retrieve -> synthesize -> verify -^

No LLM is called: the answer is assembled from graph facts, one cited line per
fact. "Tokens" below are what an LLM would receive as context, counted with the
repo's tokenizer (an approximation of a real model tokenizer).
"""

from __future__ import annotations

import time
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from .phi import redact
from .safety import REFUSAL_MESSAGE, check_request
from .telemetry import TelemetryStore
from .tokenizer import count_tokens
from .tools import make_tools

NO_EVIDENCE = "No supporting evidence found in the knowledge graph."


class State(TypedDict, total=False):
    question: str
    max_hops: int
    redacted: str
    phi_found: list[str]
    refusal: str | None
    cache_hit: bool
    seeds: list[str]
    edges: list[dict]
    lines: list[str]
    dropped: list[dict]
    answer: str
    context_tokens: int
    baseline_tokens: int


class Workflow:
    def __init__(self, rag, cache=None, telemetry: TelemetryStore | None = None) -> None:
        self.rag = rag
        self.cache = cache
        self.telemetry = telemetry or TelemetryStore()
        self.tools = make_tools(rag)
        self.graph = self._build()

    # ---- nodes -------------------------------------------------------------
    def _redact(self, s: State) -> State:
        _, found = redact(s["question"])
        return {"redacted": self.tools["phi_redaction_scrubber"].invoke({"text": s["question"]}),
                "phi_found": found}

    def _guard(self, s: State) -> State:
        return {"refusal": check_request(s["redacted"])}

    def _refuse(self, s: State) -> State:
        return {"answer": REFUSAL_MESSAGE, "lines": [], "dropped": [],
                "context_tokens": 0, "baseline_tokens": 0}

    def _key(self, s: State) -> str:
        return f"{s['max_hops']}|{s['redacted']}"

    def _cache_lookup(self, s: State) -> State:
        hit = self.cache.get(self._key(s)) if self.cache is not None else None
        if hit is None:
            return {"cache_hit": False}
        return {"cache_hit": True, "answer": hit["answer"], "lines": hit["lines"], "dropped": [],
                "seeds": hit["seeds"], "baseline_tokens": hit["baseline_tokens"],
                "context_tokens": 0}  # nothing is sent to the LLM on a hit

    def _retrieve(self, s: State) -> State:
        seeds = self.rag.find_seeds(s["redacted"])
        edges = self.tools["multi_hop_subgraph_retriever"].invoke(
            {"seed_entities": seeds, "max_hops": s["max_hops"]}) if seeds else []
        return {"seeds": seeds, "edges": edges}

    def _synthesize(self, s: State) -> State:
        edges = sorted(s["edges"], key=lambda e: (e["hop"], e["edge_id"]))
        lines = [f"{e['source_label']} {e['relation']} {e['target_label']} "
                 f"[Source: {e['docs'][0]} | {e['edge_id']}]" for e in edges]
        return {"lines": lines}

    def _verify(self, s: State) -> State:
        verifier = self.tools["citation_verifier"]
        kept, dropped = [], []
        for line in s["lines"]:
            verdict = verifier.invoke({"claim": line, "subgraph_context": s["edges"]})
            (kept if verdict["supported"] else dropped).append(
                line if verdict["supported"] else {"claim": line, **verdict})
        answer = "\n".join(f"- {l}" for l in kept) if kept else NO_EVIDENCE
        # Tokens an LLM would see: the compact verified lines, versus the baseline of
        # stuffing the full text of every source chunk behind the retrieved edges.
        chunk_ids = {c for e in s["edges"] for c in self._chunks_of(e["edge_id"])}
        baseline = sum(count_tokens(self.rag.chunks[c].text) for c in chunk_ids)
        return {"lines": kept, "dropped": dropped, "answer": answer,
                "context_tokens": count_tokens("\n".join(kept)), "baseline_tokens": baseline}

    def _chunks_of(self, edge_id: str) -> list[str]:
        return self.rag.graph.edges[edge_id].provenance

    def _finalize(self, s: State) -> State:
        answer = self.tools["phi_redaction_scrubber"].invoke({"text": s["answer"]})
        if s.get("phi_found") and not s.get("refusal"):
            answer += "\n(Personal identifiers in the question were removed before processing.)"
        if self.cache is not None and not s.get("refusal") and not s.get("cache_hit") and s.get("lines"):
            self.cache.put(self._key(s), {"answer": s["answer"], "lines": s["lines"],
                                          "seeds": s.get("seeds", []),
                                          "baseline_tokens": s["baseline_tokens"]})
        return {"answer": answer}

    # ---- wiring ------------------------------------------------------------
    def _build(self):
        g = StateGraph(State)
        for name, fn in [("redact", self._redact), ("guard", self._guard), ("refuse", self._refuse),
                         ("cache_lookup", self._cache_lookup), ("retrieve", self._retrieve),
                         ("synthesize", self._synthesize), ("verify", self._verify),
                         ("finalize", self._finalize)]:
            g.add_node(name, fn)
        g.add_edge(START, "redact")
        g.add_edge("redact", "guard")
        g.add_conditional_edges("guard", lambda s: "refuse" if s["refusal"] else "cache_lookup",
                                {"refuse": "refuse", "cache_lookup": "cache_lookup"})
        g.add_conditional_edges("cache_lookup", lambda s: "finalize" if s["cache_hit"] else "retrieve",
                                {"finalize": "finalize", "retrieve": "retrieve"})
        g.add_edge("refuse", "finalize")
        g.add_edge("retrieve", "synthesize")
        g.add_edge("synthesize", "verify")
        g.add_edge("verify", "finalize")
        g.add_edge("finalize", END)
        return g.compile()

    # ---- public ------------------------------------------------------------
    def run(self, question: str, max_hops: int | None = None) -> dict[str, Any]:
        hops = max_hops or self.rag.settings.max_hops
        if not 1 <= hops <= 3:
            raise ValueError("max_hops must be between 1 and 3")
        start = time.perf_counter()
        out = self.graph.invoke({"question": question, "max_hops": hops})
        out["latency_ms"] = (time.perf_counter() - start) * 1000
        # Telemetry stores the redacted question only, never the original.
        self.telemetry.record({
            "question": out["redacted"], "refused": bool(out["refusal"]),
            "cache_hit": out.get("cache_hit", False), "phi_kinds": out["phi_found"],
            "latency_ms": round(out["latency_ms"], 2), "context_tokens": out["context_tokens"],
            "baseline_tokens": out["baseline_tokens"], "dropped_lines": len(out["dropped"]),
        })
        return out
