"""Property graph with weighted typed edges and bounded multi-hop traversal."""

from __future__ import annotations

from dataclasses import dataclass, field

from .extraction import Triple


@dataclass
class Edge:
    source: str
    relation: str
    target: str
    weight: int = 0  # number of times the fact was extracted
    provenance: list[str] = field(default_factory=list)  # chunk ids

    @property
    def edge_id(self) -> str:
        return f"{self.source}-{self.relation}->{self.target}"


@dataclass
class Subgraph:
    seeds: list[str]
    edges: list[Edge]
    hops: dict[str, int]  # edge_id -> hop at which it was reached

    @property
    def nodes(self) -> set[str]:
        found = set(self.seeds)
        for e in self.edges:
            found.update((e.source, e.target))
        return found


class PropertyGraph:
    def __init__(self) -> None:
        self.edges: dict[str, Edge] = {}
        self._adj: dict[str, list[str]] = {}

    def add_triple(self, t: Triple) -> None:
        edge = self.edges.get(f"{t.head}-{t.relation}->{t.tail}")
        if edge is None:
            edge = Edge(t.head, t.relation, t.tail)
            self.edges[edge.edge_id] = edge
            self._adj.setdefault(t.head, []).append(edge.edge_id)
            if t.tail != t.head:
                self._adj.setdefault(t.tail, []).append(edge.edge_id)
        edge.weight += 1
        if t.provenance not in edge.provenance:
            edge.provenance.append(t.provenance)

    @property
    def nodes(self) -> set[str]:
        return set(self._adj)

    def traverse(self, seeds: list[str], max_hops: int, top_k_edges: int = 15) -> Subgraph:
        """Breadth-first walk over edges in either direction.

        At each node the unseen incident edges are ranked by weight and only the
        top_k_edges are kept (ties broken by edge id so results are deterministic).
        """
        seen_nodes = {s for s in seeds if s in self._adj}
        frontier = sorted(seen_nodes)
        kept: list[Edge] = []
        hops: dict[str, int] = {}
        for hop in range(1, max_hops + 1):
            next_frontier: list[str] = []
            for node in frontier:
                candidates = [
                    self.edges[eid] for eid in self._adj.get(node, []) if eid not in hops
                ]
                candidates.sort(key=lambda e: (-e.weight, e.edge_id))
                for edge in candidates[:top_k_edges]:
                    hops[edge.edge_id] = hop
                    kept.append(edge)
                    other = edge.target if edge.source == node else edge.source
                    if other not in seen_nodes:
                        seen_nodes.add(other)
                        next_frontier.append(other)
            frontier = next_frontier
            if not frontier:
                break
        return Subgraph(seeds=sorted(seen_nodes & set(seeds)), edges=kept, hops=hops)
