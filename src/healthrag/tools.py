"""The three LangChain tools used by the workflow (and mirrored by the MCP servers)."""

from __future__ import annotations

import re

from langchain_core.tools import tool

from .phi import redact
from .pipeline import GraphRAG

CITATION = re.compile(r"\[Source:\s*([^|\]]+?)\s*\|\s*([^\]]+?)\s*\]")


def subgraph_as_dicts(rag: GraphRAG, seed_entities: list[str], max_hops: int) -> list[dict]:
    if not 1 <= max_hops <= 3:
        raise ValueError("max_hops must be between 1 and 3")
    sub = rag.graph.traverse(seed_entities, max_hops, rag.settings.top_k_edges)
    return [
        {
            "edge_id": e.edge_id, "source": e.source, "relation": e.relation, "target": e.target,
            "source_label": rag.label(e.source), "target_label": rag.label(e.target),
            "hop": sub.hops[e.edge_id], "weight": e.weight,
            "docs": sorted({rag.chunks[c].doc_id for c in e.provenance}),
        }
        for e in sub.edges
    ]


def verify_claim(claim: str, context: list[dict]) -> dict:
    """A claim is supported if every citation points at an edge in the context, the cited
    document is one of that edge's sources, and the claim text names the edge's two
    entities and its relation."""
    cites = CITATION.findall(claim)
    if not cites:
        return {"supported": False, "reason": "no citation"}
    body = CITATION.sub("", claim).lower()
    by_id = {e["edge_id"]: e for e in context}
    for doc, edge_id in cites:
        edge = by_id.get(edge_id)
        if edge is None:
            return {"supported": False, "reason": f"edge not in context: {edge_id}"}
        if doc not in edge["docs"]:
            return {"supported": False, "reason": f"document {doc} is not a source of {edge_id}"}
        for end in ("source", "target"):
            names = (edge[end], edge[f"{end}_label"].lower())
            if not any(n in body for n in names):
                return {"supported": False, "reason": f"claim does not mention {edge[end]}"}
        if edge["relation"].lower() not in body:
            return {"supported": False, "reason": f"claim does not state {edge['relation']}"}
    return {"supported": True, "reason": "ok"}


def make_tools(rag: GraphRAG) -> dict:
    @tool
    def phi_redaction_scrubber(text: str) -> str:
        """Remove patient identifiers (SSN, email, phone, MRN, dates, cued names) from text."""
        return redact(text)[0]

    @tool
    def multi_hop_subgraph_retriever(seed_entities: list[str], max_hops: int = 2) -> list[dict]:
        """Walk the knowledge graph from canonical entity ids, up to max_hops (1-3), keeping
        only the heaviest edges per node. Returns edges with ids, labels, hop and source docs."""
        return subgraph_as_dicts(rag, seed_entities, max_hops)

    @tool
    def citation_verifier(claim: str, subgraph_context: list[dict]) -> dict:
        """Check that a claim cites '[Source: doc | edge_id]' entries that exist in the
        retrieved subgraph and that the claim text matches the cited edge."""
        return verify_claim(claim, subgraph_context)

    return {t.name: t for t in (phi_redaction_scrubber, multi_hop_subgraph_retriever, citation_verifier)}
