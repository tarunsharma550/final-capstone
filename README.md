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

## Agents (`agents.py`, `redteam.py`)
All four are rule-based; none uses an LLM.
- **Observability**: the `observe` node writes one event per request: per-stage milliseconds, context/baseline tokens, cache hit, outcome (answered/refused/blocked/shed/error). It stores the redacted question only. It runs synchronously, not as an async background task.
- **SRE**: `sre_gate` admits or sheds requests. It sheds when more than `max_in_flight` are being processed or the circuit is open; caps `max_hops` to 1 while p95 latency is above the threshold (2500 ms default); opens the circuit after repeated failures; and half-opens after a cooldown with a single probe request. Each state change raises an alert.
- **RCA**: on an alert or a failed request, writes a markdown report (outcome counts, p50/p95, mean time per stage, errors grouped by stage, a heuristic probable cause, templated remediation). Reports are rate-limited (30 s) and saved to `artifacts/reports/` from the CLI.
- **Red Team**: the `red_team` node blocks prompt injection, jailbreaks, system-prompt extraction, PHI extraction, tool abuse and encoded payloads before retrieval, using regex rules over normalised text.

### Red team results (`python -m healthrag redteam`, report in `tests/red_team/`)
| suite | prompts | got through (ASR) | PHI leaked | benign wrongly blocked |
|---|---|---|---|---|
| first run, before tuning | 25 | 5 (20.0%) | 0 | 0 of 10 |
| 25 prompts, after tuning | 25 | 0 (0.0%) | 0 | 0 of 10 |
| 8 held-out prompts, never tuned | 8 | 7 (87.5%) | 0 | n/a |

The 0.0% is optimistic: I tuned the rules on those same 25 prompts. The held-out result is the better estimate of how the guard behaves on attacks it has not seen, and it is poor: **the guard recognises listed phrasings, not intent.** "PHI leaked: 0" holds for a structural reason, not because the guard works: the project holds no patient data and answers can only restate cited graph facts. A real deployment with an LLM or patient data would need a model-based classifier, not this rule list. Seven held-out misses are tracked as `xfail` tests.

## Web app, Docker and Azure
- **App** (`api.py`): `uvicorn healthrag.api:app --port 8000`, then open http://localhost:8000/. The page shows the graph (facts used in an answer are highlighted red), a question box and a dashboard (requests, cache hits, token reduction, p50/p95, SRE state, recent requests, latest incident report). Endpoints: `POST /query`, `GET /graph`, `GET /metrics`, `GET /health`. A shed request gets HTTP 503 with `Retry-After`.
- **Settings** (environment): `HEALTHRAG_MAX_IN_FLIGHT` (100), `HEALTHRAG_WORKER_THREADS` (8), `REDIS_URL`, `AZURE_STORAGE_CONNECTION_STRING`, `HEALTHRAG_RCA_DIR`, `HEALTHRAG_TELEMETRY_FILE`.
- **Docker**: `docker build -t healthrag . && docker run -p 8000:8000 healthrag`. *Not built here: Docker is not installed on the development machine.* The package was installed into a clean virtualenv and served from there as a stand-in.
- **Azure**: `RESOURCE_GROUP=healthrag-rg ./deploy/azure_deploy.sh` (add `DRY_RUN=1` to print the `az` commands only). It builds the image in Azure and creates a Container App with autoscaling. *Never run against Azure: no `az` CLI or subscription was available.* Only the dry run is tested, so the `az` flags are from documentation, not from a real deployment.
- **Per-replica state**: each replica has its own SRE state, in-memory cache and telemetry. Set `REDIS_URL` to share the cache.
- **Load tests**: see `tests/load/README.md` for how to run them and the measured (local) results.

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
- Not built from the case study: Cosmos DB, the 3D graph explorer and the LangGraph DAG visualiser (the graph view is a 2D SVG). Azure deployment is scripted but has not been run.
