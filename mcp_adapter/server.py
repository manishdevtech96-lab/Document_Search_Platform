"""MCP server exposing the Document Search Platform to agent runtimes.

Run over stdio (default) or Streamable HTTP:

    python -m mcp_adapter.server                       # stdio
    python -m mcp_adapter.server --http --port 8001    # streamable-http
    python -m mcp_adapter.server --sse  --port 8001    # legacy SSE
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from typing import Annotated

from fastmcp import FastMCP
from pydantic import Field

from mcp_adapter import tools as api

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper())
logger = logging.getLogger(__name__)

mcp = FastMCP(
    name="Document-Search-Platform",
    instructions=(
        "Tools for a document knowledge base backed by Agentic RAG. "
        "Use `search_documents` to find passages, `ask_document_question` for a grounded "
        "answer with citations, and the document tools to inspect or manage the corpus. "
        "`upload_document` and `delete_document` modify the knowledge base."
    ),
)


def _dump(payload: object) -> str:
    return json.dumps(payload, indent=2, default=str)


@mcp.tool(
    name="search_documents",
    description=(
        "Search the document knowledge base by semantic similarity. Returns matching "
        "chunks with filename, page number and similarity score. Use this to find "
        "source passages; use ask_document_question for a written answer."
    ),
    annotations={"readOnlyHint": True, "openWorldHint": False},
)
async def search_documents(
    query: Annotated[str, Field(description="Natural-language search query.")],
    top_k: Annotated[int, Field(description="Maximum chunks to return.", ge=1, le=20)] = 5,
) -> str:
    return _dump(await api.search_documents(query=query, top_k=top_k))


@mcp.tool(
    name="ask_document_question",
    description=(
        "Ask a question and get an answer grounded in the indexed documents, produced "
        "by the CrewAI multi-agent RAG pipeline. The response includes the source "
        "chunks used and the Phoenix trace id."
    ),
    annotations={"readOnlyHint": True, "openWorldHint": False},
)
async def ask_document_question(
    question: Annotated[str, Field(description="The question to answer from the documents.")],
) -> str:
    return _dump(await api.ask_document_question(question=question))


@mcp.tool(
    name="list_documents",
    description="List every indexed document with its status, page count and chunk count.",
    annotations={"readOnlyHint": True, "openWorldHint": False},
)
async def list_documents() -> str:
    return _dump(await api.list_documents())


@mcp.tool(
    name="get_document",
    description="Get one document's metadata and its indexed chunk breakdown.",
    annotations={"readOnlyHint": True, "openWorldHint": False},
)
async def get_document(
    document_id: Annotated[str, Field(description="Document UUID, from list_documents.")],
) -> str:
    return _dump(await api.get_document(document_id=document_id))


@mcp.tool(
    name="upload_document",
    description=(
        "Index a document that is already present in the platform's managed data "
        "directory. Pass the filename only - paths outside that directory are rejected. "
        "This modifies the knowledge base."
    ),
    annotations={"readOnlyHint": False, "destructiveHint": False, "openWorldHint": False},
)
async def upload_document(
    filename: Annotated[
        str, Field(description="Filename within the managed data directory, e.g. 'policy.pdf'.")
    ],
) -> str:
    return _dump(await api.upload_document(filename=filename))


@mcp.tool(
    name="delete_document",
    description=(
        "Permanently remove a document and all of its vectors from the knowledge base. "
        "This is destructive and cannot be undone."
    ),
    annotations={"readOnlyHint": False, "destructiveHint": True, "openWorldHint": False},
)
async def delete_document(
    document_id: Annotated[str, Field(description="Document UUID to delete.")],
) -> str:
    return _dump(await api.delete_document(document_id=document_id))


def main() -> None:
    parser = argparse.ArgumentParser(description="Document Search Platform MCP server")
    parser.add_argument("--http", action="store_true", help="Serve Streamable HTTP.")
    parser.add_argument("--sse", action="store_true", help="Serve legacy SSE.")
    parser.add_argument("--host", default=os.getenv("MCP_HOST", "127.0.0.1"))
    parser.add_argument("--port", "-p", type=int, default=int(os.getenv("MCP_PORT", "8001")))
    args = parser.parse_args()

    if args.http or args.sse:
        transport = "sse" if args.sse else "http"
        logger.info(
            "Starting MCP server (%s) on %s:%s -> backend %s",
            transport, args.host, args.port, api.API_BASE_URL,
        )
        mcp.run(transport=transport, host=args.host, port=args.port)
    else:
        logger.info("Starting MCP server (stdio) -> backend %s", api.API_BASE_URL)
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
