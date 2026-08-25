# Operations & Deployment Runbook

This guide explains how to start, monitor, troubleshoot, and maintain the Document Search Platform.

---

## 1. Quick Health Check

Run this command in your terminal to check if all services are healthy:

```bash
curl -s http://localhost:8002/api/v1/health | jq
```

- **`200 OK`**: Everything is healthy (PostgreSQL database connected, Ollama LLM `llama3.2` and Embeddings `nomic-embed-text` are ready).
- **`503 Service Unavailable`**: One of the background dependencies is offline or initializing.

---

## 2. Managing Docker Services

Use Docker Compose to manage all services:

```bash
# Start all containers in the background
sudo docker compose up -d

# Check status of running containers
sudo docker compose ps

# View backend logs in real time
sudo docker logs -f dsp_backend

# Restart the backend service
sudo docker compose restart backend
```

---

## 3. Real-Time Tracing & Logs (Arize Phoenix)

Open **http://localhost:6006** in your browser to view **Arize Phoenix**.

For every user request, you can inspect:
- The exact user prompt and rewritten search query.
- The retrieved document text chunks and similarity scores.
- Step-by-step latency timing (in milliseconds).

---

## 4. Performance & Speed Optimization

### Engine Modes:
- **`deterministic` (Recommended / Default)**: Fastest mode (~2 to 5 seconds). Supports real-time word streaming in OpenWebUI.
- **`crewai`**: Multi-agent sequential reasoning mode.

If requests feel slow on CPU hardware, make sure `AGENT_ENGINE=deterministic` is set in your `.env` file.

---

## 5. Editing Prompts Live

All AI prompts live inside the `prompts/` folder:
- `prompts/query_agent.yaml` (Query analysis & typo correction)
- `prompts/answer_agent.yaml` (Answer generation & citation rules)

You can edit these files anytime. The system automatically reads prompt changes without needing a container restart.

---

## 6. Common Troubleshooting Steps

| Issue | Cause | Solution |
|---|---|---|
| **`401 Unauthorized`** | Missing or incorrect API key | Ensure `Authorization: Bearer dev-local-key-please-change` or `X-API-Key` is sent. |
| **`503 Service Unavailable`** | Ollama or DB offline | Verify containers are running with `sudo docker compose ps`. |
| **Model Dropdown Empty in OpenWebUI** | Connection unauthenticated | Restart OpenWebUI with `sudo docker compose restart open-webui`. |
| **`INSUFFICIENT_EVIDENCE`** | Query threshold too high or user typo | Similarity threshold is tuned to `0.55`. Automatic typo correction cleans misspelled words. |
