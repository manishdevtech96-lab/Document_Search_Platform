# OpenClaw & MCP integration

The platform ships an MCP server that exposes six tools over the Model Context Protocol.
Any MCP-capable runtime can use it; the examples below use OpenClaw.

## Architecture

The MCP server is a thin adapter in front of the REST API. It holds no state and no
business logic — it translates `tools/list` and `tools/call` into authenticated HTTP
calls.

```
   OpenClaw ──MCP (stdio | Streamable HTTP)──▶ mcp_adapter ──REST + X-API-Key──▶ FastAPI
```

## Package naming

The adapter package is **`mcp_adapter`**, not `mcp`.

A local package named `mcp` shadows the installed MCP SDK. An earlier version worked
around this by appending itself to the SDK's `__path__`, but the SDK owns the `server`
submodule, so `python -m mcp.server` resolved to the SDK's module and crashed instead of
starting this server. Renaming removes the collision entirely.

```bash
python -m mcp_adapter.server        # correct
python -m mcp.server                # the SDK's own module — not this project
```

## Tools

| Tool | Inputs | Backend call | Mutates |
|---|---|---|---|
| `search_documents` | `query`, `top_k=5` | `POST /api/v1/search` | no |
| `ask_document_question` | `question` | `POST /api/v1/chat` | no |
| `list_documents` | — | `GET /api/v1/documents` | no |
| `get_document` | `document_id` | `GET /api/v1/documents/{id}` | no |
| `upload_document` | `filename` | `POST /api/v1/ingestion` | **yes** |
| `delete_document` | `document_id` | `DELETE /api/v1/documents/{id}` | **yes, destructive** |

Read-only tools are annotated `readOnlyHint: true`; `delete_document` is annotated
`destructiveHint: true`, so a runtime that honours annotations can require approval.

`upload_document` takes a **filename**, not a path. The backend resolves it inside the
managed data directory and rejects anything that escapes.

## Errors

Tools raise `ToolError`, so the protocol reports `isError: true`.

This matters more than it sounds. Returning `{"error": "..."}` as a successful result —
the previous behaviour — leaves the calling agent unable to tell failure from data, and
it will reason over the error text as though it were a document.

```
get_document("00000000-…")   →  isError: true
                                "No document with id 00000000-… ."
```

## Configuration

The adapter is configured entirely through the environment:

| Variable | Default | Purpose |
|---|---|---|
| `FASTAPI_URL` | `http://localhost:8000` | Backend base URL — **set this**, the default will not match a Compose deployment on a different host port |
| `DOCUMENT_SEARCH_API_KEY` | — | Sent as `X-API-Key`; required when the backend has auth on |
| `MCP_HOST` | `127.0.0.1` | Bind address for HTTP transports |
| `MCP_PORT` | `8001` | Port for HTTP transports |
| `MCP_CHAT_TIMEOUT` | `300` | Seconds; a four-agent crew run can exceed a minute |

## Option 1 — stdio

OpenClaw launches the server as a subprocess.

```bash
openclaw mcp add document-search \
  --env FASTAPI_URL=http://localhost:8000 \
  --env DOCUMENT_SEARCH_API_KEY=your-api-key \
  -- /absolute/path/to/project/.venv/bin/python -m mcp_adapter.server
```

Use the absolute path to the virtualenv's interpreter; the subprocess does not inherit
your shell's activation.

## Option 2 — Streamable HTTP

Run the server as a network service. This is what the `mcp` service in
`docker-compose.yml` does.

```bash
python -m mcp_adapter.server --http --host 0.0.0.0 --port 8001
```

```bash
openclaw mcp add document-search \
  --url http://localhost:8001/mcp \
  --transport streamable-http
```

**The URL path and the transport must agree.** The server serves Streamable HTTP at
`/mcp` and legacy SSE at `/sse`. Pointing a `streamable-http` client at `/sse` fails —
that mismatch was present in an earlier version of this document.

| Transport | Flag | Path |
|---|---|---|
| Streamable HTTP | `--http` | `/mcp` |
| SSE (legacy) | `--sse` | `/sse` |

Bind `0.0.0.0` only when the server must be reachable off-box, and put it behind
authentication if so. The default is `127.0.0.1`.

### Config file

```json
{
  "mcp": {
    "servers": {
      "document-search": {
        "url": "http://localhost:8001/mcp",
        "transport": "streamable-http",
        "requestTimeoutMs": 300000
      }
    }
  }
}
```

`requestTimeoutMs` should exceed your worst-case chat latency — see the performance table
in the [README](../README.md#performance).

## Verifying

```bash
openclaw mcp status --verbose
openclaw mcp probe document-search --json
openclaw mcp doctor document-search --probe
```

Without OpenClaw, the SDK client works too:

```python
import asyncio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async def main():
    params = StdioServerParameters(
        command=".venv/bin/python", args=["-m", "mcp_adapter.server"],
        env={"FASTAPI_URL": "http://localhost:8000",
             "DOCUMENT_SEARCH_API_KEY": "your-api-key"},
    )
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            print([t.name for t in tools])
            result = await session.call_tool("search_documents", {"query": "expiry", "top_k": 2})
            print(result.content[0].text[:400])

asyncio.run(main())
```

## Security

Write tools (`upload_document`, `delete_document`) change the knowledge base. In shared
or production deployments:

1. Give the adapter an API key scoped to what it needs.
2. Require human approval for the two annotated write tools.
3. Keep the HTTP transport on the internal network, or behind a proxy that authenticates.
4. Remember the backend rate-limits per API key — a busy agent shares the budget with
   everything else using that key.

## Troubleshooting

| Symptom | Cause |
|---|---|
| `Connection closed` on initialize | Wrong module — use `mcp_adapter.server` |
| `The Document Search Platform rejected the API key` | `DOCUMENT_SEARCH_API_KEY` unset or not in the backend's `API_KEYS` |
| `Cannot reach the Document Search Platform` | `FASTAPI_URL` wrong; check the published host port |
| Client connects but no tools | Transport/path mismatch — `/mcp` for streamable-http |
| Tool call times out | Raise `requestTimeoutMs` and `MCP_CHAT_TIMEOUT`; crew runs are slow on CPU |
