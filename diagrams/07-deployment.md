# Deployment

```mermaid
graph TB
    subgraph host["Docker host"]
        subgraph net["compose network"]
            be["<b>backend</b><br/>FastAPI<br/>:8000<br/><i>non-root, healthcheck</i>"]
            mcpc["<b>mcp</b><br/>MCP adapter<br/>:8001"]
            wui["<b>open-webui</b><br/>:8080"]
            db[("<b>db</b><br/>pgvector/pg16<br/>:5432")]
            oll["<b>ollama</b><br/>:11434"]
            init["<b>ollama-init</b><br/><i>pulls models, exits</i>"]
            px["<b>phoenix</b><br/>:6006 UI<br/>:4317 OTLP"]
        end

        vols[("volumes<br/>pgdata · ollama_storage<br/>phoenix_data · openwebui_storage")]
        binds[("bind mounts<br/>./data · ./prompts (ro)")]
    end

    user([Browser]) -->|":3005"| wui
    api_client([API client]) -->|":8000"| be
    agent([OpenClaw]) -->|":8001"| mcpc
    ops([Operator]) -->|":6006"| px

    wui --> be
    mcpc --> be
    be --> db
    be --> oll
    be -.->|OTLP| px
    init -->|pull| oll

    db -.- vols
    oll -.- vols
    px -.- vols
    be -.- binds

    style be fill:#eaf1f8,stroke:#4a6fa5,stroke-width:2px
    style init fill:#f5f0e4,stroke:#a89550,stroke-dasharray: 4 3
    style net fill:#fafbfc,stroke:#c2cad2
```

## Startup order

`ollama-init` pulls the models and exits; `backend` waits for
`service_completed_successfully` on it and `service_healthy` on `db`. The backend's own
startup then verifies both models are present and refuses to boot without them, so the
stack cannot come up in the state where every embedding silently fails.

## Host ports

| Service | Host | Container | Variable |
|---|---|---|---|
| backend | 8000 | 8000 | `BACKEND_PORT` |
| open-webui | 3005 | 8080 | `OPENWEBUI_PORT` |
| mcp | 8001 | 8001 | `MCP_PORT` |
| phoenix | 6006 / 4317 / 4318 | same | — |
| db | 5434 | 5432 | `POSTGRES_PORT` |
| ollama | 11435 | 11434 | `OLLAMA_PORT` |
