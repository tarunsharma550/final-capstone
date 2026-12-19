# final-capstone: healthcare Graph RAG demo

A small, dependency-free Python project that turns synthetic medical documents into a
fact graph and a search index, then answers multi-hop questions from it.
All drugs, policies and documents are invented; nothing here is medical advice.

## Pipeline
1. **Chunk** (`chunking.py`): split on `## ` section headers, then into windows of 500 tokens with 50 overlap.
2. **Extract** (`extraction.py`): pattern-based `(head, relation, tail, provenance)` triples. Brand names resolve to the generic drug, conditions to ICD-10 codes.
3. **Graph** (`graph.py`): weighted typed edges; breadth-first traversal up to `max_hops`, keeping the top-k heaviest edges per node.
4. **Index** (`index.py`): hashed-text vectors and a brute-force cosine index over chunks and entities.
5. **Cache** (`cache.py`): semantic cache, a hit needs cosine similarity >= 0.94.
6. **Storage** (`storage.py`): Azure Blob Storage if `AZURE_STORAGE_CONNECTION_STRING` is set and `azure-storage-blob` is installed, otherwise `artifacts/` on disk.

## Workflow (`workflow.py`, LangGraph)
`redact -> guard -> cache lookup -> retrieve -> synthesize -> verify -> finalize`
- **redact** (`phi.py`): removes SSNs, emails, phones, MRNs, dates and cued names before anything else sees the question. Telemetry and the cache only ever hold the redacted text.
- **guard** (`safety.py`): refuses diagnosis and prescribing/dosing requests with a fixed message; retrieval never runs. Keyword rules, so unusual paraphrases can slip through. Answers are limited to documented graph facts either way.
- **retrieve / synthesize**: graph facts become one cited line each, `[Source: doc | edge_id]`. No LLM is called.
- **verify**: every line is checked by `citation_verifier`; lines whose citation is missing, not in the retrieved subgraph, or doesn't match the claim are dropped.

**Tools** (`tools.py`, LangChain `@tool`): `phi_redaction_scrubber`, `multi_hop_subgraph_retriever`, `citation_verifier`.

**MCP servers** (`mcp_servers/`, run with `python -m healthrag.mcp_servers.<name>`): `clinical_terminology` (synthetic ICD-10/drug lookup, no real RxNorm), `graph_store` (traversal; local graph, not Cosmos DB), `telemetry_store` (query metrics). The workflow calls the tools directly and writes to the telemetry store; it does not call the MCP servers.

**Redis cache** (`rediscache.py`): set `REDIS_URL` to use Redis, otherwise an in-memory cache is used. Cache hits send zero context tokens.

### Token reduction: measured, not assumed
`python -m healthrag benchmark` compares the context an LLM would receive (counted with the repo's regex tokenizer) with stuffing the full source chunks.

| scenario | reduction |
|---|---|
| no cache hits (pruning + compact lines only) | ~4% |
| every question asked twice (50% cache hits) | ~52% |

So the 40% target is met only through the cache, and only when roughly a third or more of queries are repeats. Pruning saves almost nothing here because the synthetic graph is tiny (no node has more than 15 edges) and its chunks are short. Matching needs a near-identical question (cosine >= 0.94 on word hashes), so paraphrases will not hit.

## Settings (`config.py`)
| name | default | env var |
|---|---|---|
| chunk_size | 500 | HEALTHRAG_CHUNK_SIZE |
| chunk_overlap | 50 | HEALTHRAG_CHUNK_OVERLAP |
| max_hops | 2 (1-3) | HEALTHRAG_MAX_HOPS |
| top_k_edges | 15 | HEALTHRAG_TOP_K_EDGES |
| cache_threshold | 0.94 | HEALTHRAG_CACHE_THRESHOLD |

## Run
```bash
pip install -e '.[dev]'            # add ',azure' for Azure Blob support
python -m healthrag generate       # rewrite data/documents and data/questions.json
python -m healthrag build          # chunk, extract, index, save
python -m healthrag ask "Which drugs interact with Zorvex?"
python -m healthrag eval           # context recall on the test questions
python -m healthrag run "Which drugs interact with Zorvex?"   # full workflow
python -m healthrag benchmark      # token reduction
pytest
```

## Limits
- Extraction only understands the sentence shapes in `extraction.py`; it is not an LLM.
- Embeddings are lexical hashing, not a semantic model such as bge; the index is an exact scan, not HNSW.
- Answers are extractive (facts plus citations); there is no LLM synthesis.
- The Azure Blob path is tested against a stub, and the Redis cache against `fakeredis`; neither has run against a real service. The cache scans keys and compares in Python, not a Redis vector index.
- Not built from the case study: Cosmos DB, the Observability/SRE/RCA/Red Team agents, load tests and Azure deployment.
