---
marp: true
theme: default
paginate: true
title: Document Search Platform
---

# Document Search Platform

### Agentic RAG over your own documents

Docling · PostgreSQL + PGVector · LlamaIndex · CrewAI · Ollama · Arize Phoenix · RAGAs · OpenWebUI

---

## The problem

Answering questions over a private document corpus is easy to demo and hard to trust.

Three failure modes decide whether anyone can rely on it:

1. **Confident fabrication** — the model answers when it shouldn't
2. **Invisible degradation** — a dependency fails and the API still returns `200`
3. **Unverifiable answers** — no way to check where a claim came from

Everything in this design follows from treating those as the primary risks.

---

## Architecture

```
OpenWebUI ──┐                       ┌── OpenClaw
            │                       │
        REST /v1                   MCP
            │                       │
            └──▶ FastAPI ◀── mcp_adapter
                    │
              Guardrails → Harness
                    │
              CrewAI: query · retrieval · critic · answer
                    │
              LlamaIndex ──▶ PostgreSQL + PGVector
                    │
                  Ollama
                    │
              Arize Phoenix (OTel / OpenInference)
```

---

## Ingestion

```
load → parse → chunk → enrich → index
```

| Stage | What it does | Why it matters |
|---|---|---|
| **Load** | Sanitise filename, hash, validate | Filename is client-controlled |
| **Parse** | Docling layout parsing | Normalised labels → real sections |
| **Chunk** | Split on section boundaries | Chunks keep page + section |
| **Enrich** | Attach filename, page, section | Makes citations resolvable |
| **Index** | LlamaIndex → PGVector | Dimension validated before write |

Every stage runs under the harness: its own span, retry policy and timeout.

Result on the sample corpus: **18-page PDF → 37 chunks across 37 detected sections.**

---

## The agent crew

Four CrewAI agents, sequential. Each built entirely from its prompt file.

| Agent | Tool | Job |
|---|---|---|
| Query Analysis | — | Rewrite question → retrieval query, resolve follow-ups |
| Retrieval | `document_vector_search` | Gather evidence |
| Validation | — | Is the evidence sufficient? |
| Answer | — | Write the grounded, cited answer |

**Only the Retrieval Agent can read the corpus.** `ExecutionPolicy` enforces the
allow-list at call time — a prompt asking an agent not to use a tool is a suggestion; a
policy check is not.

Sources returned to the client come from what the **tool actually retrieved**, not from
the agent's prose summary of it.

---

## Retrieval: score, not keywords

A keyword gate looks reasonable and quietly destroys recall:

> *"What is the PTO entitlement?"* against a corpus that says *"annual leave
> entitlement"* — zero shared words, correct answer discarded.

The gate is a cosine similarity floor, tuned from data:

| threshold | recall | precision | false refusals | noise leak |
|---|---|---|---|---|
| 0.45 | 1.000 | 0.303 | 0 | **2** |
| 0.55 | 0.947 | 0.307 | 1 | 0 |
| **0.60** | **0.947** | **0.330** | **1** | **0** |
| 0.65 | 0.737 | 0.333 | 5 | 0 |

`python -m evaluation.tune_threshold` produces this table. 0.60 is the highest-precision
threshold that still silences unanswerable queries.

---

## Observability

One request → a full span tree, not a single node.

```
agentic_rag.pipeline              CHAIN
├── guardrails.input              GUARDRAIL
├── crew.kickoff                  AGENT
│   ├── Query Analysis Agent      AGENT → LLM
│   ├── Retrieval Agent           AGENT
│   │   └── tool.vector_search    TOOL
│   │       └── retriever         RETRIEVER  ← docs + scores
│   │           └── ollama.embed  EMBEDDING
│   ├── Evidence Critic           AGENT → LLM
│   └── Answer Writer             AGENT → LLM
└── guardrails.output             GUARDRAIL
```

Spans carry OpenInference attributes: model, prompts, **token counts**, retrieved
documents with scores, prompt template version.

The `trace_id` in every chat response is the **real OTel trace id** — paste it into
Phoenix and see the run.

---

## Prompts are configuration

```yaml
# prompts/answer_agent.yaml
name: Answer Agent
version: 4
role: Grounded Response Writer
goal: Write an accurate, concise answer entirely supported by the evidence …
backstory: You treat the provided context as the only world that exists …
system_prompt: |
  Cite every factual claim …
task_description: |
  Question: $question
  Document context: $context
```

- `role` / `goal` / `backstory` → the CrewAI agent
- `task_description` / `expected_output` → its task
- **No prompt text anywhere in the code**
- Files re-read on mtime change → **edit a prompt, next request uses it**
- Version lands on every LLM span → compare prompt versions in Phoenix

---

## Evaluation

`python -m evaluation.evaluate` drives the **live API**, so it measures the deployed
pipeline rather than a reimplementation.

**RAGAs**: faithfulness, answer relevancy, context precision, context recall

**Plus two things RAGAs does not cover:**

- **Latency percentiles** — p50 / p95 / max
- **Refusal correctness** — the dataset contains deliberately unanswerable questions;
  answering them is a failure

21 labelled questions written from the source document, with expected page numbers so
retrieval can be scored independently of generation.

---

## Failing loudly

| Failure | Behaviour |
|---|---|
| Ollama unreachable | `503` — no answer |
| Embedding model missing | **Refuses to start** |
| Wrong vector dimensions | Rejected before the write |
| Document unparseable | `422` |
| Crew fails | Deterministic answer, `"engine": "deterministic"` |

An earlier version returned the prompt back as a fabricated answer, and a hash of the
text as a fake embedding — silently writing meaningless vectors while reporting success.

**An outage is better than a plausible lie, because an outage is visible.**

---

## Security

| Concern | Control |
|---|---|
| Unauthenticated access | `X-API-Key`, constant-time compare |
| **Path traversal on upload** | Basename only; resolved path asserted inside data dir |
| Oversized uploads | Streamed with a hard cap |
| Prompt injection (user) | Pattern screening before inference |
| Prompt injection (documents) | Answer prompt treats content as quoted data |
| **PII leakage** | Masked in the answer **and in the sources** |
| Agent over-reach | Tool allow-list enforced at call time |
| Container privilege | Non-root `USER` |

Two of these were live vulnerabilities: an unauthenticated arbitrary file write, and PII
redacted in the answer but returned in the clear one field over.

---

## Performance and limits

8 CPU cores, `llama3.2:3b`, no GPU:

| Operation | Latency |
|---|---|
| `/api/v1/search` | ~150 ms |
| `/api/v1/chat` — deterministic | 20–40 s |
| `/api/v1/chat` — CrewAI (4 agents) | 50–230 s |
| Ingestion, 18-page PDF | ~40 s |

**Ollama serves one request at a time by default.** Concurrent chats queue, and the
queue dominates apparent latency under load.

Known gaps: no schema migrations, single-tenant, regex-based PII, lexical reranking.

---

## Try it

```bash
cp .env.example .env      # set POSTGRES_PASSWORD, API_KEYS, MCP_API_KEY
docker compose up -d --build

curl -X POST localhost:8000/api/v1/ingestion/upload \
  -H "X-API-Key: $KEY" -F "file=@handbook.pdf"

curl -X POST localhost:8000/api/v1/chat \
  -H "X-API-Key: $KEY" -H 'Content-Type: application/json' \
  -d '{"question":"What happens when a certificate expires?"}'
```

| | |
|---|---|
| Swagger | `localhost:8000/docs` |
| OpenWebUI | `localhost:3005` |
| Phoenix | `localhost:6006` |
| MCP | `localhost:8001/mcp` |

---

# Questions

**103 tests** · **16 documented API operations** · **8 architecture diagrams**

`doc/architecture.md` · `doc/api.md` · `doc/evaluation.md` · `doc/operations.md` · `doc/security.md`
