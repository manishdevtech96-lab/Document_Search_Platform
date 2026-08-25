# Data model

The relational registry is ours; the vector table is managed by LlamaIndex's
`PGVectorStore`. `app/rag/vector_store.py` is the only module that knows the physical
layout of the latter.

```mermaid
erDiagram
    documents ||--o{ ingestion_jobs : "has"
    documents ||--o{ data_document_chunks : "indexed as"

    documents {
        uuid id PK
        varchar filename
        varchar title
        varchar source
        varchar file_path
        varchar file_hash UK "sha256 — dedupe key"
        int page_count
        int chunk_count
        varchar status "PENDING|PROCESSING|PROCESSED|FAILED"
        jsonb metadata
        timestamptz created_at
        timestamptz updated_at
    }

    ingestion_jobs {
        uuid id PK
        uuid document_id FK
        varchar status "PENDING|RUNNING|COMPLETED|FAILED|SKIPPED_DUPLICATE"
        text error_message
        int chunks_indexed
        timestamptz started_at
        timestamptz completed_at
    }

    data_document_chunks {
        bigserial id PK "managed by LlamaIndex"
        varchar node_id
        text text
        jsonb metadata_ "document_id, filename, page_number, section, chunk_index"
        vector embedding "768 dims, HNSW cosine"
    }
```

**Notes**

- `file_hash` is a SHA-256 of the file bytes and is unique, so re-uploading identical
  content is skipped rather than duplicated.
- Chunk vectors are linked to a document through `metadata_->>'document_id'`, and each
  node's `ref_doc_id` is the document UUID so a document can be deleted as a unit.
- The HNSW index uses `vector_cosine_ops`, matching the cosine similarity the retriever
  thresholds on.
- Chunk metadata carries `filename`, `page_number` and `section` — this is what makes a
  citation like `(handbook.pdf, p. 7)` resolvable.
