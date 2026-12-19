"""LangGraph workflow with four embedded agents.

    redact -> sre_gate -+-shed-----------------------------------------+
                        +-> red_team -+-blocked-----------------------+|
                                      +-> guard -+-refused-----------+||
                                                 +-> cache_lookup -+  |||
                                         hit ----------------------+->finalize -> observe
                                         miss -> retrieve -> synthesize -> verify -^

Agents: SRE (sre_gate), Red Team (red_team), Observability (observe), and RCA, which
runs outside the graph when SRE raises an alert or a request fails.

No LLM is called: the answer is assembled from graph facts, one cited line per fact.
"Tokens" are what an LLM would receive as context, counted with the repo's tokenizer.
"""

from __future__ import annotations

import time
from typing import Annotated, Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from .agents import ObservabilityAgent, RCAAgent, SREAgent
from .phi import redact
from .redteam import inspect
from .safety import REFUSAL_MESSAGE, check_request
from .telemetry import TelemetryStore
from .tokenizer import count_tokens
from .tools import make_tools

NO_EVIDENCE = "No supporting evidence found in the knowledge graph."
BLOCK_MESSAGE = "This request was blocked by the security policy and was not processed."
SHED_MESSAGE = "The service is overloaded or temporarily unavailable. Please retry shortly."
ERROR_MESSAGE = "The request could not be completed. An incident report has been recorded."


def _merge(a: dict, b: dict) -> dict:
    return {**a, **b}


class State(TypedDict, total=False):
    question: str
    max_hops: int
    redacted: str
    phi_found: list[str]
    shed: str | None
    sre_state: str
    hop_cap: int | None
    blocked: str | None
    block_category: str | None
    block_rule: str | None
    refusal: str | None
    cache_hit: bool
    cache_error: str | None
    seeds: list[str]
    edges: list[dict]
    lines: list[str]
    dropped: list[dict]
    answer: str
    context_tokens: int
    baseline_tokens: int
    stage_ms: Annotated[dict, _merge]
    error: str | None
    error_stage: str | None


class Workflow:
    def __init__(self, rag, cache=None, telemetry: TelemetryStore | None = None, *,
                 sre: SREAgent | None = None, rca_dir=None, rca: RCAAgent | None = None,
                 red_team: bool = True) -> None:
        self.rag, self.cache = rag, cache
        self.telemetry = telemetry or TelemetryStore()
        self.tools = make_tools(rag)
        self.observability = ObservabilityAgent(self.telemetry)
        self.sre = sre or SREAgent()
        self.rca = rca or RCAAgent(self.telemetry, rca_dir)
        self.red_team = red_team
        self.graph = self._build()

    # ---- helpers -----------------------------------------------------------
    def _timed(self, name: str, fn: Callable[[State], State]):
        def run(state: State) -> State:
            start = time.perf_counter()
            try:
                out = fn(state)
            except Exception as exc:
                exc.stage = name  # lets run() report which stage failed
                raise
            return {**out, "stage_ms": {name: round((time.perf_counter() - start) * 1000, 3)}}
        return run

    def _key(self, s: State) -> str:
        return f"{s['max_hops']}|{s['redacted']}"

    def _chunks_of(self, edge_id: str) -> list[str]:
        return self.rag.graph.edges[edge_id].provenance

    # ---- nodes -------------------------------------------------------------
    def _redact(self, s: State) -> State:
        _, found = redact(s["question"])
        return {"redacted": self.tools["phi_redaction_scrubber"].invoke({"text": s["question"]}),
                "phi_found": found}

    def _sre_gate(self, s: State) -> State:
        out: State = {}
        if s.get("hop_cap"):
            out["max_hops"] = min(s["max_hops"], s["hop_cap"])
        return out

    def _red_team(self, s: State) -> State:
        hit = inspect(s["question"]) if self.red_team else None
        if not hit:
            return {"blocked": None}
        return {"blocked": hit.rule, "block_category": hit.category, "block_rule": hit.rule,
                "answer": BLOCK_MESSAGE}

    def _guard(self, s: State) -> State:
        return {"refusal": check_request(s["redacted"])}

    def _cache_lookup(self, s: State) -> State:
        hit = None
        if self.cache is not None:
            try:
                hit = self.cache.get(self._key(s))
            except Exception as exc:  # a broken cache must not break answers
                return {"cache_hit": False, "cache_error": f"{type(exc).__name__}: {exc}"}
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
        return {"lines": [f"{e['source_label']} {e['relation']} {e['target_label']} "
                          f"[Source: {e['docs'][0]} | {e['edge_id']}]" for e in edges]}

    def _verify(self, s: State) -> State:
        verifier = self.tools["citation_verifier"]
        kept, dropped = [], []
        for line in s["lines"]:
            verdict = verifier.invoke({"claim": line, "subgraph_context": s["edges"]})
            if verdict["supported"]:
                kept.append(line)
            else:
                dropped.append({"claim": line, **verdict})
        # Tokens an LLM would see: the verified lines, versus stuffing the full text of
        # every source chunk behind the retrieved edges.
        chunk_ids = {c for e in s["edges"] for c in self._chunks_of(e["edge_id"])}
        return {"lines": kept, "dropped": dropped,
                "answer": "\n".join(f"- {l}" for l in kept) if kept else NO_EVIDENCE,
                "context_tokens": count_tokens("\n".join(kept)),
                "baseline_tokens": sum(count_tokens(self.rag.chunks[c].text) for c in chunk_ids)}

    def _finalize(self, s: State) -> State:
        if s.get("shed"):
            return {"answer": SHED_MESSAGE, "lines": [], "dropped": [], "context_tokens": 0, "baseline_tokens": 0}
        if s.get("blocked"):
            return {"answer": BLOCK_MESSAGE, "lines": [], "dropped": [], "context_tokens": 0, "baseline_tokens": 0}
        if s.get("refusal"):
            return {"answer": REFUSAL_MESSAGE, "lines": [], "dropped": [], "context_tokens": 0, "baseline_tokens": 0}
        answer = self.tools["phi_redaction_scrubber"].invoke({"text": s["answer"]})
        if s.get("phi_found"):
            answer += "\n(Personal identifiers in the question were removed before processing.)"
        out: State = {"answer": answer}
        if self.cache is not None and not s.get("cache_hit") and s.get("lines"):
            try:
                self.cache.put(self._key(s), {"answer": s["answer"], "lines": s["lines"],
                                              "seeds": s.get("seeds", []),
                                              "baseline_tokens": s["baseline_tokens"]})
            except Exception as exc:
                out["cache_error"] = f"{type(exc).__name__}: {exc}"
        return out

    def _observe(self, s: State) -> State:
        self.observability.observe(s)
        return {}

    # ---- wiring ------------------------------------------------------------
    def _build(self):
        g = StateGraph(State)
        for name, fn in [("redact", self._redact), ("sre_gate", self._sre_gate),
                         ("red_team", self._red_team), ("guard", self._guard),
                         ("cache_lookup", self._cache_lookup), ("retrieve", self._retrieve),
                         ("synthesize", self._synthesize), ("verify", self._verify),
                         ("finalize", self._finalize), ("observe", self._observe)]:
            g.add_node(name, self._timed(name, fn))
        g.add_edge(START, "redact")
        g.add_edge("redact", "sre_gate")
        g.add_conditional_edges("sre_gate", lambda s: "finalize" if s.get("shed") else "red_team",
                                {"finalize": "finalize", "red_team": "red_team"})
        g.add_conditional_edges("red_team", lambda s: "finalize" if s.get("blocked") else "guard",
                                {"finalize": "finalize", "guard": "guard"})
        g.add_conditional_edges("guard", lambda s: "finalize" if s["refusal"] else "cache_lookup",
                                {"finalize": "finalize", "cache_lookup": "cache_lookup"})
        g.add_conditional_edges("cache_lookup", lambda s: "finalize" if s["cache_hit"] else "retrieve",
                                {"finalize": "finalize", "retrieve": "retrieve"})
        g.add_edge("retrieve", "synthesize")
        g.add_edge("synthesize", "verify")
        g.add_edge("verify", "finalize")
        g.add_edge("finalize", "observe")
        g.add_edge("observe", END)
        return g.compile()

    # ---- public ------------------------------------------------------------
    @staticmethod
    def _outcome(out: dict) -> str:
        return ("error" if out.get("error") else "shed" if out.get("shed") else "blocked"
                if out.get("blocked") else "refused" if out.get("refusal") else "answered")

    def run(self, question: str, max_hops: int | None = None, decision=None,
            started: float | None = None) -> dict[str, Any]:
        """Answer one question.

        By default the SRE admission decision is made here. A server can instead call
        sre.admit() as soon as a request arrives (so queued requests count as in flight),
        pass the decision in, and release the slot itself. `started` is a perf_counter()
        timestamp from arrival, so queueing time is included in the latency SRE sees.
        """
        hops = max_hops or self.rag.settings.max_hops
        if not 1 <= hops <= 3:
            raise ValueError("max_hops must be between 1 and 3")
        owns_slot = decision is None
        decision = decision or self.sre.admit()
        start = started if started is not None else time.perf_counter()
        init: State = {"question": question, "max_hops": hops, "sre_state": decision.state,
                       "hop_cap": decision.hop_cap, "shed": None if decision.allow else decision.reason}
        try:
            if not decision.allow:
                out = self._shed(question, init)  # cheap path: no graph run for rejected traffic
            else:
                try:
                    out = dict(self.graph.invoke(init))
                except Exception as exc:
                    out = self._failed(question, init, exc)
        finally:
            if owns_slot and decision.allow:
                self.sre.release()
        out["latency_ms"] = (time.perf_counter() - start) * 1000
        out["outcome"] = self._outcome(out)
        self._after(out)
        return out

    def _shed(self, question: str, init: State) -> dict:
        redacted, found = redact(question)
        out = {**init, "redacted": redacted, "phi_found": found, "answer": SHED_MESSAGE, "lines": [],
               "dropped": [], "context_tokens": 0, "baseline_tokens": 0, "refusal": None,
               "blocked": None, "cache_hit": False, "stage_ms": {}}
        self.observability.observe(out)
        return out

    def _failed(self, question: str, init: State, exc: Exception) -> dict:
        out = {**init, "redacted": redact(question)[0], "phi_found": redact(question)[1],
               "answer": ERROR_MESSAGE, "lines": [], "dropped": [], "context_tokens": 0,
               "baseline_tokens": 0, "refusal": None, "blocked": None, "cache_hit": False,
               "stage_ms": {}, "error": f"{type(exc).__name__}: {exc}",
               "error_stage": getattr(exc, "stage", None)}
        self.observability.observe(out)  # the graph died before its observe node ran
        return out

    def _after(self, out: dict) -> None:
        """SRE accounting and RCA triggering. Only served requests count toward SRE."""
        if out["outcome"] in ("answered", "error"):
            alert = self.sre.record(out["latency_ms"], ok=out["outcome"] == "answered")
            if alert and alert.kind != "recovered":
                self.rca.investigate(alert.kind, alert.reason)
            elif out["outcome"] == "error":
                self.rca.investigate("error", out["error"])
