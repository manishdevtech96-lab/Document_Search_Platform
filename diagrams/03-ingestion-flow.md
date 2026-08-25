# Ingestion flow

Every stage runs under the harness, so each has a span, a retry policy and a timeout,
and every stage is recorded against the ingestion job.

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant API as POST /ingestion/upload
    participant L as Loader
    participant P as Docling parser
    participant CH as Chunker
    participant M as Metadata enricher
    participant IX as LlamaIndex indexer
    participant O as Ollama
    participant DB as PostgreSQL + PGVector

    C->>API: multipart file
    API->>L: sanitise filename
    Note over L: basename only; traversal rejected<br/>before any filesystem write
    API->>DB: create IngestionJob (RUNNING)

    API->>L: hash + validate type/size
    L-->>API: sha256, size
    API->>DB: duplicate hash?
    alt already indexed
        DB-->>API: existing document
        API->>DB: job = SKIPPED_DUPLICATE
        API-->>C: 200 {"status": "skipped"}
    else new document
        API->>P: parse
        Note over P: labels normalised;<br/>no binary-as-text fallback
        P-->>API: elements + pages
        API->>DB: create Document (PROCESSING)
        API->>CH: chunk by section
        CH-->>API: chunks with page + section
        API->>M: enrich
        Note over M: attaches filename, document_id,<br/>page, section — this is what<br/>makes citations resolvable
        M-->>API: enriched chunks
        API->>IX: insert nodes
        IX->>O: embed batch
        alt embedding fails
            O-->>IX: error
            IX-->>API: raise
            API->>DB: job = FAILED, document = FAILED
            API-->>C: 503
        else
            O-->>IX: 768-dim vectors
            Note over IX: dimension validated<br/>before any write
            IX->>DB: upsert nodes
            API->>DB: document = PROCESSED, job = COMPLETED
            API-->>C: 200 {"status": "success", "indexed_chunks": n}
        end
    end
```
