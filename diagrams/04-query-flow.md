# Query flow

```mermaid
sequenceDiagram
    autonumber
    participant U as OpenWebUI / client
    participant API as POST /api/v1/chat
    participant G as Guardrails
    participant OR as Orchestrator
    participant CR as CrewAI crew
    participant T as vector_search tool
    participant LI as LlamaIndex
    participant O as Ollama
    participant PX as Phoenix

    U->>API: {"question": "..."}
    API->>G: input check
    Note over G: length cap · injection screen · PII mask
    G-->>OR: sanitised question

    OR->>CR: kickoff (engine = crewai)
    CR->>O: Query Analysis Agent
    O-->>CR: retrieval query
    CR->>T: Retrieval Agent calls its only tool
    T->>LI: retrieve(top_k)
    LI->>O: embed(query)
    O-->>LI: vector
    LI-->>T: chunks + cosine scores
    Note over T: below SIMILARITY_THRESHOLD → dropped
    T-->>CR: evidence
    CR->>O: Validation Agent — SUFFICIENT / INSUFFICIENT
    O-->>CR: verdict
    CR->>O: Answer Agent — grounded answer
    O-->>CR: answer with (filename, p. N)
    CR-->>OR: answer + collected sources

    alt crew fails or times out
        OR->>OR: deterministic chain
        Note over OR: response reports engine="deterministic"<br/>degradation is visible, never silent
    end

    OR->>G: output check
    Note over G: PII masked in the answer AND in sources;<br/>answer without sources → refusal
    G-->>API: guarded result
    API-->>U: answer, sources, engine, trace_id, latency_ms

    OR-->>PX: span tree (spans emitted throughout)
```
