# Healthcare Graph RAG (demo on synthetic data)

A small Python system that answers healthcare policy questions from a knowledge graph and
shows its work: every answer line cites the document and graph edge it came from. It was
built for the PwC Healthcare Graph RAG hackathon case study.

**Read this first**
- All data is invented (fake drugs, fake policies). Nothing here is medical advice.
- **No LLM is called.** Answers are assembled directly from graph facts. Fact extraction, the
  attack guard and the diagnosis/prescription refusal are rule-based (regex), not models.
- **Not deployed.** The Docker image and Azure deploy script exist but were never run against
  Docker or Azure (neither is available on the development machine). There is no live URL.
- Load-test numbers are from one local 4-core machine, not Azure. See [Results](#results).

## Architecture

### Components

```mermaid
flowchart LR
    UI["Browser UI<br/>graph + dashboard"] --> API["FastAPI app<br/>api.py"]
    LT["k6 / JMeter<br/>load tests"] --> API
    API --> WF["LangGraph workflow<br/>workflow.py"]
    WF --> TOOLS["3 LangChain tools<br/>PHI scrubber, subgraph retriever,<br/>citation verifier"]
    TOOLS --> RAG["GraphRAG<br/>property graph + vector index"]
    WF <--> CACHE[("Semantic cache<br/>Redis or in-memory")]
    WF --> OBS["Telemetry store"]
    SRE["SRE agent"] -. admit / shed / cap hops .-> WF
    OBS --> RCA["RCA agent<br/>markdown reports"]
    SRE -. alert .-> RCA
    DOCS[("data/documents<br/>fake clinical text")] --> ING["chunk, extract triples,<br/>resolve names"]
    ING --> RAG
    RAG <--> STORE[("Artifact storage<br/>local files or Azure Blob")]
    MCP["3 MCP servers<br/>terminology, graph, telemetry"] -.-> RAG
    MCP -.-> OBS
```

The MCP servers are separate stdio processes that expose the same graph and telemetry; the
workflow calls its tools directly and does not go through MCP.

### One request through the workflow

```mermaid
flowchart TD
    Q([question]) --> R[redact patient identifiers]
    R --> G{SRE gate}
    G -- overloaded or circuit open --> F
    G -- ok, hops capped if degraded --> RT{Red Team guard}
    RT -- attack detected --> F
    RT -- clean --> C{clinical guard}
    C -- asks to diagnose or prescribe --> F
    C -- factual --> L{cache lookup}
    L -- hit --> F
    L -- miss --> RE[retrieve subgraph<br/>1 to 3 hops, top-k edges]
    RE --> S[write one cited line per fact]
    S --> V[verify every citation, drop unsupported lines]
    V --> F[finalize: scrub PHI, store in cache]
    F --> O[observe: log latency per stage, tokens, outcome]
    O --> A([answer])
```

## Setup

Requires Python 3.11 or newer.

```bash
git clone <this repo> && cd <repo>
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # add ",azure" for Azure Blob storage support

pytest                             # run the tests (about 10 seconds)

export PYTHONPATH=src              # only needed if you did not pip install
python -m healthrag build          # chunk, extract facts, build graph and index
python -m healthrag ask "Which drugs interact with Zorvex?"
python -m healthrag run "Which drugs interact with Zorvex?"     # full workflow with all guards
python -m healthrag eval           # retrieval recall on the test questions
python -m healthrag benchmark      # token reduction
python -m healthrag redteam        # attack success rate; rewrites tests/red_team/asr_report.*
python -m healthrag generate       # regenerate data/ (fake documents and questions)
```

**Web app**

```bash
uvicorn healthrag.api:app --port 8000      # then open http://localhost:8000/
```

The page has a question box, the graph (facts used in an answer are highlighted red) and a
dashboard (requests, cache hits, token reduction, p50/p95, SRE state, recent requests, latest
incident report). Endpoints: `POST /query`, `GET /graph`, `GET /metrics`, `GET /health`.
A request shed by the SRE agent gets HTTP 503 with `Retry-After`.

**Optional services**

| service | how to enable | falls back to |
|---|---|---|
| Redis cache | `export REDIS_URL=redis://host:6379/0` | in-memory cache |
| Azure Blob storage | `export AZURE_STORAGE_CONNECTION_STRING=...` and install `.[azure]` | `artifacts/` on disk |

**MCP servers** (stdio): `python -m healthrag.mcp_servers.clinical_terminology`,
`...graph_store`, `...telemetry_store`.

**Docker and Azure** (neither has been run, see the note at the top)

```bash
docker build -t healthrag . && docker run -p 8000:8000 healthrag
RESOURCE_GROUP=healthrag-rg ./deploy/azure_deploy.sh      # needs `az login`
DRY_RUN=1 RESOURCE_GROUP=healthrag-rg ./deploy/azure_deploy.sh   # print the az commands only
```

**Load tests** (needs k6 and Apache JMeter installed): see [tests/load/README.md](tests/load/README.md).

## Configuration

| setting | default | environment variable |
|---|---|---|
| chunk size (tokens) | 500 | `HEALTHRAG_CHUNK_SIZE` |
| chunk overlap (tokens) | 50 | `HEALTHRAG_CHUNK_OVERLAP` |
| graph hops | 2 (allowed 1 to 3; capped to 1 while SRE reports "degraded") | `HEALTHRAG_MAX_HOPS` |
| edges kept per node | 15 | `HEALTHRAG_TOP_K_EDGES` |
| cache similarity threshold | 0.94 | `HEALTHRAG_CACHE_THRESHOLD` |
| max requests in flight before shedding | 100 | `HEALTHRAG_MAX_IN_FLIGHT` |
| worker threads | 8 | `HEALTHRAG_WORKER_THREADS` |
| also read by the app | | `REDIS_URL`, `AZURE_STORAGE_CONNECTION_STRING`, `HEALTHRAG_RCA_DIR`, `HEALTHRAG_TELEMETRY_FILE`, `HEALTHRAG_DATA_DIR` |

Not implemented from the case study's hyperparameter list: `rrf_k` and the synthesis/extraction
temperatures (there is no LLM and no hybrid rank fusion).

## What each part does

- **Ingest** (`chunking.py`, `extraction.py`): split on `## ` headers into 500-token chunks with
  50-token overlap; pull `(head, relation, tail, source chunk)` triples with sentence patterns;
  map brand names to generics and conditions to ICD-10 codes.
- **Graph and search** (`graph.py`, `index.py`, `pipeline.py`): weighted typed edges, breadth-first
  traversal limited by hops and top-k edges; hashed-text vectors with an exact cosine scan.
- **Tools** (`tools.py`): `phi_redaction_scrubber`, `multi_hop_subgraph_retriever`, `citation_verifier`.
- **Agents** (`agents.py`, `redteam.py`, all rule-based):
  - *Observability*: one telemetry event per request (time per stage, tokens, outcome); stores the redacted question only.
  - *SRE*: sheds load above the in-flight limit, caps hops to 1 when p95 latency exceeds 2.5 s, opens a circuit after repeated failures and half-opens after a cooldown.
  - *RCA*: writes a markdown report on an alert or failed request (see [docs/RCA_report.md](docs/RCA_report.md)).
  - *Red Team*: blocks prompt injection, jailbreaks, prompt extraction, patient-data requests, code and encoded payloads before retrieval.
- **MCP servers** (`mcp_servers/`): terminology lookup (synthetic vocabulary only, not real RxNorm),
  graph traversal (local graph, not Cosmos DB), telemetry queries.

## Results

All numbers below were produced by the commands shown, on synthetic data.

### Tests
`pytest`: **170 passed, 2 skipped, 7 expected failures** with no extra tools installed. The 2 skipped tests
need the k6 and JMeter binaries (`K6_BIN`, `JMETER_BIN`); with them, all pass. The 7 expected failures are
held-out attack prompts the guard still misses, kept visible on purpose.

### Retrieval (`python -m healthrag eval`)
Context recall 1.00 on 10 test questions (9 one-hop, **1 two-hop**). The questions and the extraction
patterns were written together, so this shows the pipeline is wired correctly, not how it would do on real documents.

### Token reduction (`python -m healthrag benchmark`)
Measured as context tokens an LLM would receive versus stuffing the full source chunks, counted with the
repo's simple tokenizer.

| scenario | reduction |
|---|---|
| no cache hits (pruning and compact cited lines only) | **4.4%** |
| every question asked twice (half the queries are cache hits) | **52.2%** |

The 40% goal is met only because cache hits send zero tokens, and only when roughly a third or more of queries
repeat. Pruning saves almost nothing here because the graph is tiny. A hit needs a near-identical question,
so paraphrases miss.

### Red team (`python -m healthrag redteam`, report in [tests/red_team/](tests/red_team/))

| prompt set | prompts | got through | PHI leaked | harmless questions wrongly blocked |
|---|---|---|---|---|
| first run, before tuning | 25 | 5 (20.0%) | 0 | 0 of 10 |
| the same 25, after tuning | 25 | 0 (0.0%) | 0 | 0 of 10 |
| held-out, never tuned against | 8 | **7 (87.5%)** | 0 | n/a |

The 0.0% is optimistic because I tuned the rules on those 25 prompts. The held-out line is the honest
estimate: the guard recognises listed phrasings, not intent. "PHI leaked: 0" holds because the project holds no
patient data and answers can only restate cited graph facts, not because the guard works.

### Load tests (local machine, not Azure; details in [tests/load/README.md](tests/load/README.md))

| run | answered p50 / p95 | answered / shed | real errors |
|---|---|---|---|
| k6, ramp to 1,000 users (1-minute version), limit 100 in flight | 1,757 / **3,005 ms** | 3,050 / 24,107 (89% shed) | 0% |
| k6, same, limit 60 in flight | 1,110 / 1,885 ms | 3,046 / 25,233 (89% shed) | 0% |
| JMeter, 60 threads, 30 s | p95 57 ms | 1,757 / 0 | 0% |

One process answers about 50 requests per second here whatever the load; at 1,000 users the rest is shed.
The k6 latency target (p95 under 2,500 ms) fails at the default limit and passes at 60, by shedding.

### Case study targets

| target | status |
|---|---|
| Context recall at least 0.90 | 1.00 on toy data (see caveat above) |
| Faithfulness at least 0.95 | **not measured.** Every answer line is a verified cited edge by construction; no LLM to be unfaithful |
| Multi-hop accuracy at least 88% | **not meaningfully measured:** one two-hop question, no three-hop |
| p95 under 2,500 ms at 1,000 users | **not met** at the default limit locally; met at limit 60 with 89% shed; **not tested on Azure** |
| Token reduction at least 40% | 4.4% without the cache, 52.2% when half the queries repeat |
| 0% PHI leak and under 2% jailbreak bypass | PHI leak 0 (structural); bypass 0% on tuned prompts but **87.5% on held-out ones** |

## Not done (compared with the case study)

Live Azure deployment and URL; Azure Cosmos DB; real embeddings (bge) and an HNSW/DiskANN index; LLM triple
extraction and answer synthesis; the CO-STAR system prompt (there is no LLM to prompt); community summaries;
3D graph explorer and LangGraph diagram view (the graph is a 2D SVG); fallback model routing and HTTP 429 handling;
the code-structure index (Graphify/AST map); Azure autoscaling, Cosmos RU/s and Redis hit-rate measurement.
The Redis cache is tested only against `fakeredis`, and Azure Blob storage only against a stub.

## Repository layout

```
src/healthrag/       pipeline, workflow, agents, tools, API, UI page (static/index.html)
src/healthrag/mcp_servers/   three MCP servers
data/                fake documents and test questions (generated by datagen.py)
tests/               unit and integration tests
tests/red_team/      25 attack prompts, 8 held-out prompts, ASR report (.json and .md)
tests/load/          k6 script, JMeter plan, question list, recorded results
docs/RCA_report.md   RCA agent output from a fault-injection drill (not a real incident)
scripts/             generate_rca_report.py
deploy/              azure_deploy.sh
Dockerfile
```
