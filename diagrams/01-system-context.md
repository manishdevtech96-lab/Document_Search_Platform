# System context

Two front doors: a human chat UI and an agent runtime. Both reach the same API.

```mermaid
graph TB
    user([Person]):::actor
    agent([Agent runtime<br/>OpenClaw, Claude Code, …]):::actor

    subgraph platform["Document Search Platform"]
        webui["OpenWebUI<br/><i>chat interface</i>"]
        api["FastAPI backend<br/><i>Agentic RAG</i>"]
        mcpsrv["MCP adapter<br/><i>6 tools</i>"]
    end

    subgraph deps["Dependencies"]
        pg[("PostgreSQL<br/>+ PGVector")]
        ollama["Ollama<br/><i>llama3.2 · nomic-embed-text</i>"]
        phoenix["Arize Phoenix<br/><i>traces</i>"]
    end

    user -->|browser| webui
    webui -->|"OpenAI-compatible<br/>POST /v1/chat/completions (SSE)"| api
    agent -->|"MCP<br/>stdio or Streamable HTTP"| mcpsrv
    mcpsrv -->|"REST + X-API-Key"| api

    api -->|"vectors & registry"| pg
    api -->|"generation & embeddings"| ollama
    api -.->|"OTLP spans"| phoenix

    classDef actor fill:#e8eef7,stroke:#3d5a80,stroke-width:2px
    style platform fill:#f7f9fb,stroke:#98a6b3
    style deps fill:#fbf8f4,stroke:#b3a698
```
