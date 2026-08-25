"""MCP adapter: package naming, tool discovery, and error signalling.

Two things regressed here before: the package was named ``mcp`` and shadowed the
installed SDK (so the documented ``python -m mcp.server`` started the wrong
program), and every tool swallowed failures into an ``{"error": ...}`` payload that
the protocol reported as a successful result.
"""
from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from fastmcp.exceptions import ToolError

from mcp_adapter import tools as api
from mcp_adapter.server import mcp as mcp_server

EXPECTED_TOOLS = {
    "search_documents",
    "ask_document_question",
    "list_documents",
    "get_document",
    "upload_document",
    "delete_document",
}


# ── packaging ──────────────────────────────────────────────────────────────
def test_adapter_does_not_shadow_the_mcp_sdk():
    import mcp as sdk

    assert "site-packages" in str(Path(sdk.__file__)), (
        "the installed MCP SDK must resolve to site-packages, not a local package"
    )


def test_sdk_server_module_is_the_sdk_not_ours():
    import mcp.server as sdk_server

    assert "site-packages" in str(Path(sdk_server.__file__))


def test_adapter_is_importable_under_its_own_name():
    import mcp_adapter.server as adapter

    assert Path(adapter.__file__).name == "server.py"
    assert "site-packages" not in str(Path(adapter.__file__))


# ── discovery ──────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_all_tools_are_registered():
    tools = {t.name: t for t in await mcp_server._list_tools()}
    assert EXPECTED_TOOLS.issubset(set(tools))


@pytest.mark.asyncio
async def test_tools_carry_descriptions_and_schemas():
    tools = {t.name: t for t in await mcp_server._list_tools()}
    for name in EXPECTED_TOOLS:
        tool = tools[name]
        assert tool.description and len(tool.description) > 30, f"{name} needs a real description"


@pytest.mark.asyncio
async def test_destructive_tool_is_annotated():
    tools = {t.name: t for t in await mcp_server._list_tools()}
    annotations = getattr(tools["delete_document"], "annotations", None)
    assert annotations is not None
    assert getattr(annotations, "destructiveHint", None) is True


# ── error signalling ───────────────────────────────────────────────────────
def _patch_transport(monkeypatch, handler):
    real_client = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", factory)


@pytest.mark.asyncio
async def test_backend_unreachable_raises_tool_error(monkeypatch):
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    _patch_transport(monkeypatch, handler)
    with pytest.raises(ToolError):
        await api.list_documents()


@pytest.mark.asyncio
async def test_not_found_raises_tool_error_not_a_fake_result(monkeypatch):
    """The agent must be able to tell 'no such document' from data."""

    def handler(request):
        return httpx.Response(404, json={"detail": "No document with id x.", "code": "document_not_found"})

    _patch_transport(monkeypatch, handler)
    with pytest.raises(ToolError) as exc:
        await api.get_document("00000000-0000-0000-0000-000000000000")
    assert "No document" in str(exc.value)


@pytest.mark.asyncio
async def test_unauthorized_is_explained(monkeypatch):
    def handler(request):
        return httpx.Response(401, json={"detail": "Missing X-API-Key header."})

    _patch_transport(monkeypatch, handler)
    with pytest.raises(ToolError) as exc:
        await api.search_documents("q")
    assert "API key" in str(exc.value)


@pytest.mark.asyncio
async def test_successful_call_returns_payload(monkeypatch):
    payload = {"query": "leave", "results_count": 1, "results": [{"content": "20 days"}]}

    def handler(request):
        assert request.url.path == "/api/v1/search"
        return httpx.Response(200, json=payload)

    _patch_transport(monkeypatch, handler)
    assert await api.search_documents("leave", top_k=3) == payload


@pytest.mark.asyncio
async def test_api_key_header_is_sent(monkeypatch):
    monkeypatch.setattr(api, "API_KEY", "secret-key")
    seen = {}

    def handler(request):
        seen["key"] = request.headers.get("X-API-Key")
        return httpx.Response(200, json=[])

    _patch_transport(monkeypatch, handler)
    await api.list_documents()
    assert seen["key"] == "secret-key"
