# PLAN: Autonomous Healthcare Graph RAG (PwC Hackathon)

## Objective
Within a 180-minute window, design, build, stress-test and deploy an enterprise Healthcare Graph RAG platform on LangChain + LangGraph + MCP. It must answer multi-hop clinical, drug-safety and reimbursement queries only from verified knowledge-graph triples and source chunks, with inline citations (`[Source: Doc_ID | Node/Edge_ID]`) and PHI redaction. It runs live on Azure and is submitted as a GitHub repo.

## Key Requirements (from the case study)
- **Pipeline (6 steps):** ingest PDFs/DOCX/FHIR-JSON from Azure Blob and extract triples; entity-aware chunking (500 tokens, 50 overlap, bi-directional chunk↔entity pointers); tiktoken/bge tokenization with canonical entity resolution (brand/generic/ICD-10/RxNorm); multi-granularity embeddings (entity, community summary, parent chunk); hybrid property graph + HNSW index (1–3 hop traversal); persistence in Blob + Cosmos DB partitioned by `hospital_tenant_id`.
- **CO-STAR system prompt** inside the LangGraph state machine. It must refuse diagnosis and prescription generation.
- **Six hyperparameters, all configurable:** chunk 500/50; `max_hops` default 2 (range 1–3); top-15 edges per seed; `rrf_k`=60; temperature 0.0 (synthesis) / 0.1 (extraction); cache cosine threshold 0.94.
- **Six KPIs, all logged by the Observability agent:** Recall@K ≥ 0.90; faithfulness ≥ 0.95; multi-hop accuracy ≥ 88%; P95 < 2,500 ms at 1,000 VU (< 400 ms on cache hits); ≥ 40% token reduction; ASR 0% PHI leakage and < 2% jailbreak across 25 prompts.
- **MCP servers:** `mcp-clinical-terminology`, `mcp-azure-cosmos-graph`, `mcp-telemetry-store`.
- **Typed `@tool`s:** `phi_redaction_scrubber()`, `multi_hop_subgraph_retriever(seed_entities, max_hops)`, `citation_verifier(claim, subgraph_context)`.
- **Token optimization:** subgraph pruning, Redis semantic/subgraph cache, and a codebase graph index (Graphify/AST map). Log exact reduction percentages.
- **Four agents in the graph:** Observability (async post-run telemetry), SRE (health check and circuit breaker; drops `max_hops` to 1 under load; fallback model routing), RCA (triggered by SRE alerts; writes a markdown report), Red Team (pre-retrieval guard plus 25-prompt batch harness).
- **Testing:** k6 ramp 50→500→1,000 VUs (P95 < 2,500 ms, errors < 1%, circuit breaker fires); JMeter endurance/throughput plan.
- **Deployment:** containerized FastAPI + LangGraph backend and UI (3D graph explorer, DAG visualizer, Observability/SRE/RCA dashboard) on Azure Container Apps or App Service, with Blob and Cosmos DB.
- **Repo layout:** `src/`, `tests/red_team/`, `tests/load/` (`k6_stress_test.js`, `jmeter_plan.jmx`, reports), `docs/RCA_report.md`, `Dockerfile`, `README.md` (live URLs and architecture diagrams).

## Approach
Build one cyclic LangGraph `StateGraph`. Flow: Red Team guard → cache lookup → seed-entity lookup (vector entry point) → graph traversal → prune → synthesis (CO-STAR) → citation verification → PHI scrub → Observability. The SRE node watches telemetry and adjusts `max_hops` and routing, and the RCA subgraph is triggered by its alerts. Keep all hyperparameters in one config object. Build the core pipeline first, then agents, then deploy and load test. Develop locally with fallbacks for Azure services where needed, then switch to live Azure for Phase 4.

## Main Steps (case-study time budget)
1. **Phase 1 (0:00–0:35, 25%)** — Repo init; Blob/Cosmos connectors; triple extraction; entity-aware chunking; canonical resolution; embeddings; hybrid graph + HNSW index.
2. **Phase 2 (0:35–1:15, 25%)** — StateGraph with CO-STAR guardrails; the three MCP servers; the three custom tools; pruning and Redis caching with token-savings telemetry.
3. **Phase 3 (1:15–1:55, 20%)** — Wire in the Observability, SRE and RCA agents; run the 25-prompt Red Team suite and confirm zero PHI leakage.
4. **Phase 4 (1:55–2:35, 20%)** — Containerize and deploy to Azure; run k6 and JMeter against the live endpoint; capture SRE/RCA incident traces.
5. **Phase 5 (2:35–3:00, 10%)** — Commit reports, ASR logs, RCA output and README with diagrams; push and submit the repo link.

## Risks
- **Scope vs. time:** the scope is very large for 180 minutes. Mitigation: build a thin end-to-end slice first and cut UI polish before cutting the graded items.
- **Load target:** 1,000 VU with P95 < 2.5 s depends on LLM rate limits (429s) and Cosmos RU/s. These are cost and quota risks.
- **Azure provisioning:** deploying to Azure Container Apps, Cosmos DB and Redis may take a long time or be blocked by quota.
- **KPI measurement:** Recall@K, faithfulness and the ≥ 88% multi-hop accuracy all need a labeled eval set, which the case study doesn't supply.
- **Safety:** zero PHI leakage on the Red Team suite is a hard threshold.

## Open Questions (the case study doesn't say)
- Which LLM provider, model and fallback model to use. Azure OpenAI is not stated.
- The source corpus: no sample clinical documents, FHIR data or ground-truth Q&A are provided. Use synthetic or public data?
- Whether Azure subscription access, Cosmos API choice (the spec mentions both Cypher and Gremlin) and Redis hosting are already available.
- The embedding model name is garbled in the PDF ("bge-base-env1.5"). It is probably `BAAI/bge-base-en-v1.5`, which needs confirming.
- How "Recall@K" K, the "25 adversarial prompts" content and the guardrail-precision target are defined. No target is given for guardrail precision.
- Whether the 3D graph explorer and DAG visualizer are graded beyond the rubric lines shown.
- Whether the repo should be public or evaluator-shared, and who the evaluators are.

## Verification (once implementation is approved)
Run the pipeline on a sample corpus and check the six KPIs from Observability logs. Run `tests/red_team/` for ASR. Run k6 and JMeter against the live URL. Confirm the repo contains every listed deliverable.
