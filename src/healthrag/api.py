"""FastAPI app: query endpoint, graph and metrics for the UI, health check.

Run:  uvicorn healthrag.api:app --port 8000      (env: see create_app)
"""

from __future__ import annotations

import functools
import os
import time
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
import anyio.to_thread
from fastapi import FastAPI, Response
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from .agents import SREAgent, SREConfig, percentile
from .config import Settings
from .mcp_servers import load_rag
from .rediscache import get_cache
from .telemetry import TelemetryStore
from .tools import CITATION
from .workflow import Workflow

STATIC = Path(__file__).parent / "static"
KIND_BY_RELATION = {"CONTRAINDICATED_IN": "condition", "INHIBITS": "enzyme",
                    "REQUIRES_POLICY": "policy", "COVERED_BY": "policy"}


class QueryIn(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    max_hops: int | None = Field(None, ge=1, le=3)


def build_workflow() -> Workflow:
    """Environment: HEALTHRAG_DATA_DIR, REDIS_URL, AZURE_STORAGE_CONNECTION_STRING,
    HEALTHRAG_MAX_IN_FLIGHT, HEALTHRAG_WORKER_THREADS, HEALTHRAG_TELEMETRY_FILE, HEALTHRAG_RCA_DIR."""
    settings = Settings.from_env()
    sre = SREAgent(SREConfig(max_in_flight=int(os.environ.get("HEALTHRAG_MAX_IN_FLIGHT", "100"))))
    return Workflow(load_rag(os.environ.get("HEALTHRAG_DATA_DIR", "data")), get_cache(settings),
                    TelemetryStore(os.environ.get("HEALTHRAG_TELEMETRY_FILE")),
                    sre=sre, rca_dir=os.environ.get("HEALTHRAG_RCA_DIR"))


def create_app(workflow: Workflow | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.workflow = workflow or build_workflow()
        # The workflow is CPU-bound Python, so more threads only fight over the GIL and
        # starve the event loop that does admission control. Use a few worker threads and let
        # the rest of the in-flight budget wait in the queue, where SRE can count it.
        anyio.to_thread.current_default_thread_limiter().total_tokens = int(
            os.environ.get("HEALTHRAG_WORKER_THREADS", "8"))
        yield

    app = FastAPI(title="Healthcare Graph RAG", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        wf = app.state.workflow
        return {"status": "ok", "sre_state": wf.sre.state, "in_flight": wf.sre.in_flight}

    @app.post("/query")
    async def query(body: QueryIn) -> Response:
        wf = app.state.workflow
        started = time.perf_counter()
        # Admit on the event loop, before waiting for a worker thread, so requests that are
        # queued count as in flight and the SRE agent sees overload as it builds.
        decision = wf.sre.admit()
        try:
            if decision.allow:
                out = await anyio.to_thread.run_sync(
                    functools.partial(wf.run, body.question, body.max_hops, decision, started))
            else:
                out = wf.run(body.question, body.max_hops, decision, started)
        finally:
            if decision.allow:
                wf.sre.release()
        payload = {
            "answer": out["answer"], "outcome": out["outcome"], "cache_hit": out.get("cache_hit", False),
            "latency_ms": round(out["latency_ms"], 1), "max_hops": out.get("max_hops"),
            "context_tokens": out.get("context_tokens", 0), "baseline_tokens": out.get("baseline_tokens", 0),
            "sre_state": out.get("sre_state"),
            "highlight": sorted({edge_id for line in out.get("lines", []) for _, edge_id in CITATION.findall(line)}),
        }
        if out["outcome"] == "shed":
            return JSONResponse(payload, status_code=503, headers={"Retry-After": "5"})
        return JSONResponse(payload, status_code=500 if out["outcome"] == "error" else 200)

    @app.get("/graph")
    def graph() -> dict:
        rag = app.state.workflow.rag
        kinds = {n: "drug" for n in rag.graph.nodes}
        for e in rag.graph.edges.values():
            kinds[e.target] = KIND_BY_RELATION.get(e.relation, kinds[e.target])
        return {
            "nodes": [{"id": n, "label": rag.label(n), "kind": kinds[n]} for n in sorted(rag.graph.nodes)],
            "edges": [{"id": e.edge_id, "source": e.source, "target": e.target,
                       "relation": e.relation, "weight": e.weight} for e in rag.graph.edges.values()],
        }

    @app.get("/metrics")
    def metrics() -> dict:
        wf = app.state.workflow
        events = wf.telemetry.events[-200:]
        lat = [e["latency_ms"] for e in events if e.get("outcome") == "answered"]
        return {
            "summary": wf.telemetry.summary(),
            "outcomes": dict(Counter(e.get("outcome") for e in events)),
            "latency_ms": {"p50": round(percentile(lat, 50), 2), "p95": round(percentile(lat, 95), 2),
                           "samples": len(lat)},
            "sre": {"state": wf.sre.state, "in_flight": wf.sre.in_flight,
                    "max_in_flight": wf.sre.cfg.max_in_flight,
                    "alerts": [{"kind": a.kind, "reason": a.reason} for a in wf.sre.alerts[-5:]]},
            "recent": [{k: e.get(k) for k in ("ts", "outcome", "question", "latency_ms", "cache_hit",
                                              "context_tokens", "block_category")} for e in events[-15:]][::-1],
            "rca_reports": [{"trigger": r["trigger"], "markdown": r["markdown"][:4000]}
                            for r in wf.rca.reports[-3:]][::-1],
        }

    @app.get("/", response_class=HTMLResponse)
    def ui() -> str:
        return (STATIC / "index.html").read_text()

    return app


app = create_app()
