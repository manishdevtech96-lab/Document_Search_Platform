# Trace tree

What one `POST /api/v1/chat` produces in Phoenix. Every inference call is a span, and
each carries OpenInference attributes so Phoenix's LLM, embedding and retrieval views
are populated rather than empty.

```mermaid
graph TD
    P["agentic_rag.pipeline<br/><i>CHAIN</i><br/>input · output · engine · latency"]
    GI["guardrails.input<br/><i>GUARDRAIL</i><br/>injection hits · pii types"]
    CK["crew.kickoff<br/><i>AGENT</i><br/>process · agents · tool calls"]
    A1["Query Analysis Agent<br/><i>AGENT</i>"]
    L1["llm call<br/><i>LLM</i><br/>model · prompts · tokens"]
    A2["Retrieval Agent<br/><i>AGENT</i>"]
    T["tool.document_vector_search<br/><i>TOOL</i>"]
    R["retriever.vector_search<br/><i>RETRIEVER</i><br/>documents · scores · threshold"]
    E["ollama.embed<br/><i>EMBEDDING</i><br/>model · dims"]
    A3["Evidence Critic<br/><i>AGENT</i>"]
    L3["llm call<br/><i>LLM</i>"]
    A4["Grounded Response Writer<br/><i>AGENT</i>"]
    L4["llm call<br/><i>LLM</i><br/>prompt_template.version"]
    GO["guardrails.output<br/><i>GUARDRAIL</i><br/>pii masked · ungrounded"]

    P --> GI
    P --> CK
    P --> GO
    CK --> A1 --> L1
    CK --> A2 --> T --> R --> E
    CK --> A3 --> L3
    CK --> A4 --> L4

    classDef chain fill:#eef2f7,stroke:#5a7a9a
    classDef llm fill:#f4eef8,stroke:#7a5a99
    classDef ret fill:#eaf5ee,stroke:#4a8560
    classDef guard fill:#fdf1ec,stroke:#b5734f
    classDef agent fill:#fdf8e8,stroke:#a89550

    class P,CK chain
    class L1,L3,L4 llm
    class R,E,T ret
    class GI,GO guard
    class A1,A2,A3,A4 agent
```

## What each span carries

| Span kind | Attributes |
|---|---|
| `CHAIN` | `input.value`, `output.value`, `pipeline.engine`, `pipeline.status`, `pipeline.latency_ms` |
| `LLM` | `llm.model_name`, `llm.provider`, input/output messages, `llm.token_count.*`, `llm.prompt_template.version` |
| `EMBEDDING` | `embedding.model_name`, `embedding.count`, `embedding.dimensions` |
| `RETRIEVER` | `retrieval.documents.N.document.{id,content,score,metadata}`, `retrieval.min_score` |
| `TOOL` | `tool.name`, `tool.top_k` |
| `GUARDRAIL` | `guardrail.injection_hits`, `guardrail.pii_types`, `guardrail.sources_masked` |

The `trace_id` returned in the chat response is this tree's OpenTelemetry trace id, so a
support ticket quoting it can be looked up directly.
