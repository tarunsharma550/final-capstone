"""End-to-end pipeline: documents -> chunks -> triples -> graph + vector index -> retrieval."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .cache import SemanticCache
from .chunking import Chunk, chunk_document
from .config import Settings
from .extraction import Extraction, Triple, extract
from .graph import PropertyGraph, Subgraph
from .index import VectorIndex
from .storage import Store

MIN_ENTITY_VECTOR_SCORE = 0.3


@dataclass
class Retrieval:
    question: str
    seeds: list[str]
    subgraph: Subgraph
    chunks: list[Chunk] = field(default_factory=list)
    cache_hit: bool = False


class GraphRAG:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.cache = SemanticCache(self.settings.cache_threshold)
        self.chunks: dict[str, Chunk] = {}
        self.extraction = Extraction()
        self.graph = PropertyGraph()
        self.chunk_index = VectorIndex()
        self.entity_index = VectorIndex()

    # ---- build -------------------------------------------------------------
    def build(self, documents: dict[str, str]) -> None:
        s = self.settings
        chunks: list[Chunk] = []
        for doc_id, text in sorted(documents.items()):
            chunks.extend(chunk_document(doc_id, text, s.chunk_size, s.chunk_overlap))
        self._load(chunks, extract(chunks))

    def _load(self, chunks: list[Chunk], extraction: Extraction) -> None:
        self.chunks = {c.chunk_id: c for c in chunks}
        self.extraction = extraction
        self.graph = PropertyGraph()
        self.chunk_index = VectorIndex()
        self.entity_index = VectorIndex()
        self.cache = SemanticCache(self.settings.cache_threshold)
        for t in extraction.triples:
            self.graph.add_triple(t)
            # bi-directional pointers: chunk <-> entity
            for ent in (t.head, t.tail):
                ids = self.chunks[t.provenance].entity_ids
                if ent not in ids:
                    ids.append(ent)
        for c in chunks:
            self.chunk_index.add(c.chunk_id, c.text)
        for node in sorted(self.graph.nodes):
            self.entity_index.add(node, self.label(node))

    def label(self, node: str) -> str:
        return self.extraction.labels.get(node, node)

    # ---- retrieval ---------------------------------------------------------
    def find_seeds(self, question: str) -> list[str]:
        """Longest-match lookup of known names in the question, with a vector fallback."""
        q = question.lower()
        taken: list[tuple[int, int]] = []
        seeds: list[str] = []
        for surface in sorted(self.extraction.lexicon, key=len, reverse=True):
            m = re.search(rf"(?<!\w){re.escape(surface)}(?!\w)", q)
            if m and not any(m.start() < e and s < m.end() for s, e in taken):
                taken.append(m.span())
                cid = self.extraction.lexicon[surface]
                if cid in self.graph.nodes and cid not in seeds:
                    seeds.append(cid)
        if not seeds and len(self.entity_index):
            node, score = self.entity_index.search(question, 1)[0]
            if score >= MIN_ENTITY_VECTOR_SCORE:
                seeds.append(node)
        return seeds

    def retrieve(self, question: str, max_hops: int | None = None) -> Retrieval:
        hops = max_hops or self.settings.max_hops
        if not 1 <= hops <= 3:
            raise ValueError("max_hops must be between 1 and 3")
        # The cache key includes the hop radius so a 1-hop result is never served for 2 hops.
        key = f"{hops}|{question}"
        cached = self.cache.get(key)
        if cached is not None:
            return Retrieval(cached.question, cached.seeds, cached.subgraph, cached.chunks, True)

        seeds = self.find_seeds(question)
        sub = self.graph.traverse(seeds, hops, self.settings.top_k_edges)
        chunk_ids = [cid for e in sub.edges for cid in e.provenance]
        chunk_ids += [cid for cid, _ in self.chunk_index.search(question, 3)] if not sub.edges else []
        chunks = [self.chunks[c] for c in dict.fromkeys(chunk_ids)]
        result = Retrieval(question, seeds, sub, chunks)
        self.cache.put(key, result)
        return result

    def answer(self, question: str, max_hops: int | None = None) -> str:
        """Extractive answer: the facts found, each with a citation. No LLM involved."""
        r = self.retrieve(question, max_hops)
        if not r.subgraph.edges:
            return "No supporting evidence found in the knowledge graph."
        lines = []
        for e in sorted(r.subgraph.edges, key=lambda e: (r.subgraph.hops[e.edge_id], e.edge_id)):
            doc = self.chunks[e.provenance[0]].doc_id
            lines.append(
                f"- {self.label(e.source)} {e.relation} {self.label(e.target)} "
                f"[Source: {doc} | {e.edge_id}]"
            )
        return "\n".join(lines)

    # ---- persistence -------------------------------------------------------
    def save(self, store: Store) -> None:
        store.write_json("graph/chunks.json", [c.__dict__ for c in self.chunks.values()])
        store.write_json("graph/triples.json", [t.__dict__ for t in self.extraction.triples])
        store.write_json("graph/names.json", {
            "lexicon": self.extraction.lexicon, "labels": self.extraction.labels,
        })

    @classmethod
    def load(cls, store: Store, settings: Settings | None = None) -> "GraphRAG":
        rag = cls(settings)
        names = store.read_json("graph/names.json")
        extraction = Extraction(
            triples=[Triple(**t) for t in store.read_json("graph/triples.json")],
            lexicon=names["lexicon"], labels=names["labels"],
        )
        rag._load([Chunk(**c) for c in store.read_json("graph/chunks.json")], extraction)
        return rag
