"""Context recall: the share of expected entities that appear in the retrieved subgraph."""

from __future__ import annotations

from .pipeline import GraphRAG


def evaluate(rag: GraphRAG, questions: list[dict]) -> dict:
    per_hop: dict[int, list[float]] = {}
    failures = []
    for q in questions:
        expected = set(q["expected_entities"])
        found = rag.retrieve(q["question"]).subgraph.nodes
        recall = len(expected & found) / len(expected)
        per_hop.setdefault(q["hops"], []).append(recall)
        if recall < 1.0:
            failures.append({"id": q["id"], "question": q["question"],
                             "missing": sorted(expected - found)})
    scores = [s for v in per_hop.values() for s in v]
    return {
        "context_recall": sum(scores) / len(scores) if scores else 0.0,
        "by_hops": {h: sum(v) / len(v) for h, v in sorted(per_hop.items())},
        "questions": len(scores),
        "failures": failures,
    }
