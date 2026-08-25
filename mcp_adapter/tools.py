"""REST client used by the MCP tools.

Failures raise :class:`ToolError` so the MCP protocol reports ``isError``. Returning
an ``{"error": ...}`` payload as a successful result leaves the calling agent unable
to distinguish a failure from data, and it will reason over the error text as if it
were a document.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

import httpx
from fastmcp.exceptions import ToolError

logger = logging.getLogger(__name__)

API_BASE_URL = os.getenv("FASTAPI_URL", "http://localhost:8000").rstrip("/")
API_KEY = os.getenv("DOCUMENT_SEARCH_API_KEY", "")

DEFAULT_TIMEOUT = float(os.getenv("MCP_HTTP_TIMEOUT", "60"))
CHAT_TIMEOUT = float(os.getenv("MCP_CHAT_TIMEOUT", "300"))


def _headers() -> Dict[str, str]:
    return {"X-API-Key": API_KEY} if API_KEY else {}


async def _request(method: str, path: str, *, timeout: float, **kwargs: Any) -> Any:
    url = f"{API_BASE_URL}{path}"
    try:
        async with httpx.AsyncClient(timeout=timeout, headers=_headers()) as client:
            response = await client.request(method, url, **kwargs)
    except httpx.HTTPError as exc:
        raise ToolError(
            f"Cannot reach the Document Search Platform at {API_BASE_URL}: {exc}. "
            f"Check that the backend is running and FASTAPI_URL is correct."
        ) from exc

    if response.status_code == 401:
        raise ToolError(
            "The Document Search Platform rejected the API key. "
            "Set DOCUMENT_SEARCH_API_KEY for this MCP server."
        )
    if response.status_code == 404:
        raise ToolError(_detail(response) or "The requested resource does not exist.")
    if response.status_code == 429:
        raise ToolError("Rate limited by the Document Search Platform. Retry shortly.")
    if response.status_code >= 400:
        raise ToolError(
            f"Document Search Platform returned {response.status_code}: "
            f"{_detail(response) or response.text[:300]}"
        )
    return response.json()


def _detail(response: httpx.Response) -> Optional[str]:
    try:
        return response.json().get("detail")
    except Exception:
        return None


async def search_documents(query: str, top_k: int = 5) -> Dict[str, Any]:
    return await _request(
        "POST", "/api/v1/search", timeout=DEFAULT_TIMEOUT, json={"query": query, "top_k": top_k}
    )


async def ask_document_question(question: str) -> Dict[str, Any]:
    return await _request(
        "POST", "/api/v1/chat", timeout=CHAT_TIMEOUT, json={"question": question}
    )


async def list_documents() -> List[Dict[str, Any]]:
    return await _request("GET", "/api/v1/documents", timeout=DEFAULT_TIMEOUT)


async def get_document(document_id: str) -> Dict[str, Any]:
    return await _request("GET", f"/api/v1/documents/{document_id}", timeout=DEFAULT_TIMEOUT)


async def upload_document(filename: str) -> Dict[str, Any]:
    return await _request(
        "POST", "/api/v1/ingestion", timeout=CHAT_TIMEOUT, json={"file_path": filename}
    )


async def delete_document(document_id: str) -> Dict[str, Any]:
    return await _request("DELETE", f"/api/v1/documents/{document_id}", timeout=DEFAULT_TIMEOUT)
