# Testing & Verification Guide

This guide explains how to test every component of the platform, from unit tests to live API testing.

---

## 1. Running Unit Tests

Run the automated test suite locally (no background services needed):

```bash
pytest -v
```

All unit tests verify core business logic, schema validation, and guardrails.

---

## 2. Testing the Live Stack with Docker Compose

1. Start all container services:
   ```bash
   sudo docker compose up -d
   ```

2. Check container status:
   ```bash
   sudo docker compose ps
   ```

3. Check health status endpoint:
   ```bash
   curl -s http://localhost:8002/api/v1/health | jq
   ```

---

## 3. Testing Document Upload & Ingestion

Upload a PDF file to test **Docling parsing** and **PGVector vector indexing**:

```bash
curl -X POST http://localhost:8002/api/v1/documents/upload \
  -H "X-API-Key: dev-local-key-please-change" \
  -F "file=@data/raw/Swan_Aquatics_Cert_Validation_Workflow.pdf"
```

Check the job status:
```bash
curl -s http://localhost:8002/api/v1/documents/jobs/YOUR_JOB_ID \
  -H "X-API-Key: dev-local-key-please-change"
```

---

## 4. Testing Chat & Vector Search Endpoints

### 4.1 Test Vector Similarity Search (`POST /api/v1/search`)
```bash
curl -X POST http://localhost:8002/api/v1/search \
  -H "X-API-Key: dev-local-key-please-change" \
  -H "Content-Type: application/json" \
  -d '{"query": "certificate verification", "top_k": 3}'
```

### 4.2 Test Full RAG Chat Pipeline (`POST /api/v1/chat`)
```bash
curl -X POST http://localhost:8002/api/v1/chat \
  -H "X-API-Key: dev-local-key-please-change" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the certificate verification process?"}'
```

---

## 5. Testing OpenWebUI Frontend

1. Open **http://localhost:3005** in your browser.
2. Select model **`document-search-agent`**.
3. Ask a question and verify real-time word token streaming with page citations.

---

## 6. Verifying Traces in Arize Phoenix

1. Open **http://localhost:6006** in your browser.
2. Select project **`document-search-platform`**.
3. Click any trace to review latency, prompts, and retrieved chunks.
