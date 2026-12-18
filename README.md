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
pytest
```

## Limits
- Extraction only understands the sentence shapes in `extraction.py`; it is not an LLM.
- Embeddings are lexical hashing, not a semantic model such as bge; the index is an exact scan, not HNSW.
- Answers are extractive (facts plus citations); there is no LLM synthesis.
- The Azure Blob path is tested against a stub only, not a real storage account. Cosmos DB, Redis, MCP, agents and deployment from the case study are not built.
