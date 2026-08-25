# Component architecture

Each layer depends only on the one beneath it. Guardrails and the harness wrap the
agent layer rather than sitting beside it.

```mermaid
graph TD
    subgraph edge["Edge — app/api"]
        routes["Routes<br/>health · documents · ingestion · search · chat"]
        auth["API-key auth<br/><i>deps.py</i>"]
        ratelimit["Rate limiting<br/><i>slowapi</i>"]
        errors["Error envelope<br/><i>errors.py</i>"]
        schemas["Pydantic schemas<br/><i>OpenAPI</i>"]
    end

    subgraph safety["Safety — app/guardrails · app/harness"]
        ginput["Input guardrails<br/>injection · PII · length"]
        goutput["Output guardrails<br/>PII in answer AND sources"]
        harness["Harness<br/>retry · timeout · tool policy"]
    end

    subgraph agents["Agents — app/agents"]
        orch["Orchestrator<br/><i>engine dispatch</i>"]
        crew["CrewAI crew<br/><i>4 agents</i>"]
        det["Deterministic chain<br/><i>fallback / streaming</i>"]
        tools["document_vector_search<br/><i>policy-enforced tool</i>"]
    end

    subgraph rag["RAG — app/rag"]
        index["LlamaIndex<br/>VectorStoreIndex"]
        retriever["Retriever<br/><i>+ score threshold</i>"]
        reranker["Reranker"]
        indexer["Indexer"]
    end

    subgraph ingestion["Ingestion — app/ingestion"]
        loader["Loader<br/><i>hash · path safety</i>"]
        parser["Docling parser"]
        chunker["Structure-aware chunker"]
        metadata["Metadata enricher"]
    end

    subgraph infra["Infrastructure"]
        pg[("PostgreSQL + PGVector")]
        ollama["Ollama client<br/><i>no silent fallbacks</i>"]
        tracing["Phoenix tracing<br/><i>OpenInference</i>"]
    end

    routes --> auth --> ratelimit --> ginput
    routes --> schemas
    routes --> errors
    ginput --> orch
    orch --> crew
    orch --> det
    orch --> harness
    crew --> tools
    tools --> retriever
    det --> retriever
    retriever --> index
    reranker --> retriever
    indexer --> index
    index --> pg
    index --> ollama
    crew --> ollama
    det --> ollama
    orch --> goutput

    loader --> parser --> chunker --> metadata --> indexer

    agents -.-> tracing
    rag -.-> tracing
    ingestion -.-> tracing

    style edge fill:#eef3f8,stroke:#5a7a9a
    style safety fill:#fdf1ec,stroke:#b5734f
    style agents fill:#f0f4ec,stroke:#6f8c5a
    style rag fill:#f3eff7,stroke:#7d6a99
    style ingestion fill:#fdf8e8,stroke:#a89550
    style infra fill:#f2f2f4,stroke:#8a8a94
```
