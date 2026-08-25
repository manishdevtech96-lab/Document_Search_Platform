# REST API Guide & Reference

You can explore the interactive API documentation directly in your browser at: **`http://localhost:8002/docs`** (Swagger UI).

---

## 1. Authentication

Most endpoints require an API key to work. You can pass your key using either of these HTTP headers:

- **`Authorization: Bearer <YOUR_API_KEY>`** (Standard header used by OpenWebUI)
- **`X-API-Key: <YOUR_API_KEY>`** (Standard custom header)

The default development key is: `dev-local-key-please-change`

---

## 2. Common API Responses & HTTP Status Codes

| Status Code | Meaning | Common Cause |
|---|---|---|
| **200 OK** | Success | Request completed successfully. |
| **401 Unauthorized** | Security Error | API Key is missing or invalid. |
| **404 Not Found** | Missing Resource | The requested document ID or job ID does not exist. |
| **413 File Too Large** | Size Limit | Uploaded file size exceeds max allowed limit. |
| **422 Validation Error** | Bad Request Data | Malformed input or Docling PDF parsing error. |
| **503 Service Unavailable**| Backend Offline | Database or Ollama service is unreachable. |

---

## 3. Core API Endpoints

### 3.1 Health Check (`GET /api/v1/health`)
Public endpoint. Returns the operational health status of PostgreSQL, Ollama LLM (`llama3.2`), Embeddings (`nomic-embed-text`), and Arize Phoenix tracing.

---

### 3.2 Upload Document (`POST /api/v1/documents/upload`)
Uploads a PDF file, parses it with **Docling**, splits text into chunks, and saves vector embeddings into **PostgreSQL (PGVector)**.

#### Example Upload Command (`curl`):
```bash
curl -X POST http://localhost:8002/api/v1/documents/upload \
  -H "X-API-Key: dev-local-key-please-change" \
  -F "file=@your_document.pdf"
```

---

### 3.3 Check Ingestion Job (`GET /api/v1/documents/jobs/{job_id}`)
Checks the real-time processing status of an uploaded document. Returns status (`COMPLETED` or `FAILED`), page count, and chunk count.

---

### 3.4 Vector Search (`POST /api/v1/search`)
Performs similarity vector search against PostgreSQL PGVector and returns matching document chunks with cosine scores (no LLM generation).

#### Example Search Command (`curl`):
```bash
curl -X POST http://localhost:8002/api/v1/search \
  -H "X-API-Key: dev-local-key-please-change" \
  -H "Content-Type: application/json" \
  -d '{"query": "certificate verification", "top_k": 3}'
```

---

### 3.5 RAG Chat Pipeline (`POST /api/v1/chat`)
Executes the full RAG pipeline: Query Rewriting ➔ Vector Search ➔ Evidence Validation ➔ Grounded LLM Generation ➔ Page Citations.

#### Example Chat Command (`curl`):
```bash
curl -X POST http://localhost:8002/api/v1/chat \
  -H "X-API-Key: dev-local-key-please-change" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the certificate verification process?"}'
```

---

### 3.6 OpenWebUI Compatibility (`POST /v1/chat/completions`)
OpenAI-compatible chat completion endpoint used by **OpenWebUI**. Supports `stream: true` to stream real-time word tokens directly into the chat interface.

Exposes two model choices to OpenWebUI:
- **`document-search-agent`**: Main Agentic RAG chat model.
- **`pgvector-similarity-search`**: Direct passage retrieval model.
