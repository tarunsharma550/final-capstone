import asyncio
import json

import pytest
from mcp import Client

from healthrag.mcp_servers import clinical_terminology, graph_store, telemetry_store
from healthrag.telemetry import TelemetryStore


def call(server, tool, args=None):
    async def go():
        async with Client(server) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            result = await c.call_tool(tool, args or {})
            assert not result.is_error
            return names, json.loads(result.content[0].text)
    return asyncio.run(go())


def test_clinical_terminology_server(rag):
    server = clinical_terminology.build_server(rag)
    names, out = call(server, "lookup_icd10", {"code": "n18"})
    assert names == {"lookup_icd10", "lookup_term"}
    assert out["label"] == "Renal Impairment (ICD-10 N18)" and out["canonical_id"] == "icd10:n18"
    assert call(server, "lookup_term", {"term": "Zorvex"})[1]["canonical_id"] == "zorvexamide"
    assert call(server, "lookup_icd10", {"code": "Z99"})[1]["found"] is False
    assert call(server, "lookup_icd10", {"code": "Zorvex"})[1]["found"] is False  # a drug is not a code


def test_graph_store_server(rag):
    server = graph_store.build_server(rag)
    names, seeds = call(server, "find_entities", {"question": "Which drugs interact with Zorvex?"})
    assert names == {"find_entities", "traverse_subgraph", "get_entity"}
    assert seeds["entities"] == ["zorvexamide"]
    _, edges = call(server, "traverse_subgraph", {"seed_entities": seeds["entities"], "max_hops": 1})
    assert edges["edges"] and {e["hop"] for e in edges["edges"]} == {1}
    _, ent = call(server, "get_entity", {"entity_id": "zorvexamide"})
    assert ent["found"] and "zorvexamide-INHIBITS->cyp9z1" in ent["edges"]


def test_telemetry_server_shares_store_with_workflow(rag):
    from healthrag.workflow import Workflow

    store = TelemetryStore()
    Workflow(rag, telemetry=store).run("Which drugs interact with Zorvex?")
    server = telemetry_store.build_server(store)
    names, rows = call(server, "query_metrics", {"limit": 5})
    assert names == {"record_metric", "query_metrics", "metrics_summary"}
    assert len(rows["events"]) == 1 and rows["events"][0]["question"] == "Which drugs interact with Zorvex?"
    call(server, "record_metric", {"event": {"question": "x", "cache_hit": True}})
    assert len(store.events) == 2
    assert call(server, "metrics_summary")[1]["queries"] == 2
