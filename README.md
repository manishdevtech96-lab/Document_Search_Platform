# Document Search Platform

An **Agentic RAG** backend for question answering over your own documents, exposed as a
REST API and driven from **OpenWebUI**. Documents are parsed with **Docling**, indexed
into **PostgreSQL + PGVector** through **LlamaIndex**, and answered by a **CrewAI** crew
of four agents running on a local **Ollama** model. Every inference call is traced to
**Arize Phoenix**, and answer quality is measured with **RAGAs**.

```
                    ┌─────────────┐            ┌─────────────┐
                    │  OpenWebUI  │            │  OpenClaw   │
                    │   chat UI   │            │    agent    │
                    └──────┬──────┘            └──────┬──────┘
                   OpenAI-compatible                  │ MCP
                       REST /v1                       │ (stdio | HTTP)
                           │                   ┌──────┴───────┐
                           │                   │ MCP adapter  │
                           │                   │ 6 tools      │
                           │                   └──────┬───────┘
                           └──────────┬───────────────┘
                                      ▼
                       ┌──────────────────────────────┐
                       │      FastAPI  (app/api)      │
                       │  auth · rate limit · schemas │
                       └──────────────┬───────────────┘
                                      ▼
                       ┌──────────────────────────────┐
                       │   Guardrails  →  Harness     │
                       │  injection/PII   retry·timeout│
                       └──────────────┬───────────────┘
                                      ▼
                       ┌──────────────────────────────┐
                       │      CrewAI  (4 agents)      │
                       │ query · retrieval · critic · │
                       │          answer              │
                       └──────────────┬───────────────┘
                                      ▼
                       ┌──────────────────────────────┐
                       │   LlamaIndex VectorStoreIndex│
                       └──────┬────────────────┬──────┘
                              ▼                ▼
                     ┌────────────────┐  ┌────────────┐
                     │ PostgreSQL +   │  │   Ollama   │
                     │   PGVector     │  │ LLM+embed  │
                     └────────────────┘  └────────────┘
                                      │
                                      ▼  OpenTelemetry / OpenInference
                              ┌────────────────┐
                              │ Arize Phoenix  │
                              └────────────────┘
```

Full diagrams: [diagrams/](diagrams/) · Design rationale: [doc/architecture.md](doc/architecture.md)

---

## Contents

| Document | What it covers |
|---|---|
| [doc/architecture.md](doc/architecture.md) | Solution architecture, component design, data model, key decisions |
| [doc/api.md](doc/api.md) | REST API reference and the exported OpenAPI schema |
| [doc/testing.md](doc/testing.md) | How to verify every layer: tests, stack, smoke test, traces, MCP, OpenClaw |
| [doc/openclaw_mcp_setup.md](doc/openclaw_mcp_setup.md) | MCP adapter and OpenClaw integration |
| [doc/evaluation.md](doc/evaluation.md) | RAGAs methodology, threshold tuning, results |
| [doc/operations.md](doc/operations.md) | Runbook, tuning, troubleshooting, performance notes |
| [doc/security.md](doc/security.md) | Threat model and the controls that address it |
| [diagrams/](diagrams/) | Architecture, ingestion, query and deployment diagrams |
| [presentation/](presentation/) | Presentation deck |

---

## Technology

| Layer | Technology | Where |
|---|---|---|
| Document preprocessing | **Docling** | `app/ingestion/parser.py` |
| Vector database | **PostgreSQL + PGVector** | `app/rag/vector_store.py` |
| Indexing & retrieval | **LlamaIndex** (`PGVectorStore`, `VectorStoreIndex`) | `app/rag/` |
| Multi-agent engine | **CrewAI** (4 agents, 1 tool) | `app/agents/crew.py` |
| LLM & embeddings | **Ollama** (`llama3.2`, `nomic-embed-text`) | `app/llm/ollama_client.py` |
| Observability | **Arize Phoenix** + OpenInference | `app/observability/` |
| Evaluation | **RAGAs** | `evaluation/` |
| Chat frontend | **OpenWebUI** | `docker-compose.yml` |
| Agent integration | **MCP** (stdio + Streamable HTTP) | `mcp_adapter/` |
| REST API | **FastAPI** | `app/api/` |

---

## Quickstart (Docker Compose)

Everything, including the model pull, is handled for you.

```bash
git clone <your-repo-url> document-search-platform
cd document-search-platform

cp .env.example .env
# Edit .env and set at minimum:
#   POSTGRES_PASSWORD, API_KEYS, MCP_API_KEY, WEBUI_SECRET_KEY

docker compose up -d --build
docker compose logs -f ollama-init      # first run pulls ~2.5 GB of models
```

| Service | URL | Notes |
|---|---|---|
| API + Swagger | http://localhost:8000/docs | send `X-API-Key` |
| OpenWebUI | http://localhost:3005 | pre-wired to the backend |
| Phoenix (traces) | http://localhost:6006 | project `document-search-platform` |
| MCP adapter | http://localhost:8001/mcp | Streamable HTTP |
| PostgreSQL | localhost:5434 | |

The backend will not report healthy until PostgreSQL is reachable **and** both Ollama
models are present. That is deliberate — see [Design decisions](#design-decisions).

### Load your documents

```bash
# Put files in ./data/raw (bind-mounted into the container), then:
curl -X POST http://localhost:8000/api/v1/ingestion \
  -H "X-API-Key: $API_KEY" -H 'Content-Type: application/json' \
  -d '{"file_path": "my-handbook.pdf"}'

# Or upload directly:
curl -X POST http://localhost:8000/api/v1/ingestion/upload \
  -H "X-API-Key: $API_KEY" -F "file=@/path/to/my-handbook.pdf"

# Bulk-load a folder (for example an export of the shared Drive folder):
python scripts/ingest_directory.py ./data/raw
```

### Ask a question

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "X-API-Key: $API_KEY" -H 'Content-Type: application/json' \
  -d '{"question": "What happens when a certificate expires?"}'
```

```json
{
  "answer": "A certificate is marked 'expired' once its expiration date has passed ...",
  "sources": [
    {
      "node_id": "…", "filename": "Swan_Aquatics_Cert_Validation_Workflow.pdf",
      "page_number": 7, "section": "Status calculation logic",
      "content": "…", "score": 0.714
    }
  ],
  "status": "SUCCESS",
  "engine": "crewai",
  "trace_id": "a3ef9978858d58e08b807e732ef8112f",
  "latency_ms": 50756
}
```

`trace_id` is the real OpenTelemetry trace id — paste it into Phoenix to see the whole
agent run.

---

## Local development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Dependencies
docker compose up -d db phoenix
ollama pull llama3.2 && ollama pull nomic-embed-text

cp .env.example .env      # set DATABASE_URL to localhost:5434, set API_KEYS
uvicorn app.main:app --reload --port 8000
```

```bash
pytest                                   # 103 unit tests, no external services needed
RUN_INTEGRATION=1 pytest                 # adds tests that need the live stack
python -m evaluation.evaluate            # RAGAs run against the live API
python -m evaluation.tune_threshold      # pick SIMILARITY_THRESHOLD from data
python -m mcp_adapter.server             # MCP over stdio
```

---

## API

Full reference in [`doc/api.md`](doc/api.md); live schema at `/docs` and `/openapi.json`.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/v1/health` | Dependency health (public; 503 when degraded) |
| `POST` | `/api/v1/ingestion` | Index a file already in the data directory |
| `POST` | `/api/v1/ingestion/upload` | Upload and index a document |
| `GET` | `/api/v1/documents` | List indexed documents |
| `GET` | `/api/v1/documents/{id}` | Document metadata and chunk breakdown |
| `DELETE` | `/api/v1/documents/{id}` | Delete a document and its vectors |
| `POST` | `/api/v1/search` | Semantic chunk search with scores |
| `POST` | `/api/v1/chat` | Agentic RAG answer with citations |
| `GET` | `/v1/models` | OpenAI-compatible model list |
| `POST` | `/v1/chat/completions` | OpenAI-compatible completions, **SSE streaming supported** |

Authentication is a static API key in the `X-API-Key` header. Only `/api/v1/health`,
`/health/live` and `/` are public.

---

## How a question is answered

1. **Input guardrails** — length cap, prompt-injection screening, PII masking.
2. **Query Analysis Agent** — rewrites the question into a retrieval query, resolving
   follow-up references from the conversation.
3. **Retrieval Agent** — calls `document_vector_search`, its only permitted tool, which
   runs LlamaIndex retrieval over PGVector.
4. **Validation Agent** — judges whether the evidence supports an answer.
5. **Answer Agent** — writes the answer grounded strictly in the retrieved chunks, with a
   `(filename, p. N)` citation per claim.
6. **Output guardrails** — masks PII in the answer *and* in the returned sources, and
   replaces any answer produced without sources with an explicit refusal.

Each step is a span in Phoenix, with model, prompts, token counts and retrieved documents.

---

## Prompts are configuration

Every agent's identity and instructions live in [`prompts/`](prompts/) — nothing in the
code hardcodes prompt text.

```yaml
# prompts/answer_agent.yaml
name: Answer Agent
version: 3
role: Grounded Response Writer
goal: Write an accurate, concise answer entirely supported by the validated evidence …
backstory: You are a technical writer who treats the provided context as the only world …
system_prompt: |
  Answer the question using ONLY the document context provided below.
  …
task_description: |
  Question: $question
  Document context: $context
expected_output: A concise answer, every factual claim followed by a (filename, p. N) citation.
```

`role`, `goal` and `backstory` build the CrewAI agent; `task_description` and
`expected_output` build its task; `system_prompt` drives the deterministic engine.
Files are re-read when their mtime changes, so **editing a prompt takes effect without a
restart or redeploy**. In Compose, `./prompts` is bind-mounted read-only into the
container for exactly this reason.

The prompt name and version are attached to every LLM span
(`llm.prompt_template.version`), so you can tell in Phoenix which prompt version
produced a given answer.

---

## Observability

Phoenix receives a full span tree per request, not a single opaque node:

```
agentic_rag.pipeline                      CHAIN
├── guardrails.input                      GUARDRAIL
├── crew.kickoff                          AGENT
│   ├── Query Analysis Agent…             AGENT
│   ├── Vector Search & Evidence…         AGENT
│   │   └── tool.document_vector_search   TOOL
│   │       └── retriever.vector_search   RETRIEVER   ← retrieved documents + scores
│   │           └── ollama.embed          EMBEDDING
│   ├── Evidence Critic…                  AGENT
│   └── Grounded Response Writer…         AGENT
└── guardrails.output                     GUARDRAIL
```

Spans carry OpenInference attributes, so Phoenix populates its LLM, embedding and
retrieval views: model name, prompts and completions, token counts, retrieved documents
with scores, and the prompt template version. Errors are recorded on the span with an
error status.

---

## Evaluation

```bash
python -m evaluation.evaluate            # full run, writes evaluation/results/
python -m evaluation.evaluate --limit 5  # smoke run
python -m evaluation.tune_threshold      # sweep the evidence threshold
```

The harness drives the **live API**, so it measures the deployed pipeline rather than a
reimplementation. It reports the four RAGAs metrics plus two things RAGAs does not
cover: latency percentiles, and refusal correctness on deliberately unanswerable
questions. See [`doc/evaluation.md`](doc/evaluation.md).

---

## Design decisions

**Failures are loud.** If Ollama is unreachable or a model is missing, requests fail with
`503`. The service also refuses to start with a missing model
(`REQUIRE_MODELS_ON_STARTUP`). An earlier version fell back to returning the prompt as a
fabricated "answer" and a hash of the text as a fake embedding — which silently wrote
meaningless vectors into the store while reporting success.

**Evidence is gated on similarity, not keywords.** The critic uses the cosine score from
retrieval. A keyword gate rejects correct semantic matches: "What is the PTO
entitlement?" against a corpus that says "annual leave entitlement" shares no words.
Tune the threshold with `evaluation/tune_threshold.py` rather than guessing.

**Degradation is visible.** If the CrewAI crew fails, the deterministic chain answers
instead — and the response says `"engine": "deterministic"` with the reason on the span.
Set `CREW_FALLBACK_TO_DETERMINISTIC=false` to fail hard instead.

**The MCP package is not called `mcp`.** A local package with that name shadows the
installed MCP SDK. It is `mcp_adapter/`, so `python -m mcp_adapter.server` starts what
you expect.

**Native tool calling is off by default.** CrewAI's native function-calling path builds
its own OpenAI client and ignores the Ollama configuration. Small local models are also
more reliable with text-based tool prompting. Turn it on with
`CREW_NATIVE_TOOL_CALLING=true` against a hosted model.

---

## Performance

Measured on 8 CPU cores with `llama3.2:3b` and no GPU:

| Operation | Latency |
|---|---|
| `POST /api/v1/search` | ~150 ms |
| `POST /api/v1/chat` (deterministic engine) | 20–40 s |
| `POST /api/v1/chat` (CrewAI, 4 agents) | 50–90 s |
| Ingestion, 18-page PDF (Docling) | ~40 s warm, ~6 min on first run while Docling downloads its models |

**Ollama serves one request at a time by default.** Concurrent chat requests queue, and
the queue is the dominant cost under load — set `OLLAMA_NUM_PARALLEL` and size the host
accordingly, or point `OLLAMA_BASE_URL` at a GPU-backed deployment. See
[`doc/operations.md`](doc/operations.md#capacity).

---

## Configuration

Every setting is environment-overridable; see [.env.example](.env.example) for the
annotated list. The ones that matter most:

| Variable | Default | Notes |
|---|---|---|
| `API_KEYS` | — | Comma-separated; required when `AUTH_ENABLED` |
| `AGENT_ENGINE` | `crewai` | `crewai` or `deterministic` |
| `SIMILARITY_THRESHOLD` | `0.55` | Evidence floor; tune per corpus |
| `REQUIRE_MODELS_ON_STARTUP` | `true` | Refuse to boot without the models |
| `CREW_FALLBACK_TO_DETERMINISTIC` | `true` | Visible degradation instead of failure |
| `PII_MASK_SOURCES` | `true` | Mask PII in returned sources, not just the answer |
| `ENVIRONMENT` | `development` | `production` enforces auth, CORS and rate limits at boot |

---

## Project layout

```
app/
  api/           routes, schemas, auth, rate limiting, error envelope
  agents/        CrewAI crew, deterministic engine, tools, orchestration
  rag/           LlamaIndex vector store, retriever, indexer, reranker
  ingestion/     loader, Docling parser, chunker, metadata, pipeline
  guardrails/    prompt injection, PII, input/output checks
  harness/       retry, timeout, tool policy, step orchestration
  llm/           Ollama client
  observability/ Phoenix tracing and OpenInference semantics
  prompts/       prompt registry
prompts/         agent prompts (YAML) — externally managed
mcp_adapter/     MCP server and REST client
evaluation/      RAGAs harness, dataset, threshold tuning
scripts/         bulk ingestion, OpenAPI export
tests/           103 tests
doc/             architecture, API, MCP, evaluation, operations, security
diagrams/        architecture and flow diagrams
presentation/    deck
```

---

## License

MIT
