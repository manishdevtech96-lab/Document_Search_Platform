"""The Ollama client must fail loudly rather than fabricate.

The previous implementation returned the prompt back as a confident answer when
Ollama was unreachable, and a SHA-256 hash expanded to 768 floats when the embedding
model was missing - which was silently written into the vector store.
"""
from __future__ import annotations

import httpx
import pytest

from app.config import settings
from app.exceptions import UpstreamUnavailableError
from app.llm.ollama_client import OllamaClient


def _client_with(transport: httpx.MockTransport, monkeypatch) -> OllamaClient:
    real_async_client = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = transport
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", factory)
    client = OllamaClient(base_url="http://ollama.test")
    client._retry.max_retries = 0
    return client


@pytest.mark.asyncio
async def test_generate_raises_when_ollama_is_unreachable(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    client = _client_with(httpx.MockTransport(handler), monkeypatch)
    with pytest.raises(UpstreamUnavailableError):
        await client.generate("Question: how many days?")


@pytest.mark.asyncio
async def test_generate_never_echoes_the_prompt_back(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    client = _client_with(httpx.MockTransport(handler), monkeypatch)
    try:
        result = await client.generate("Context: secret\n\nQuestion: what?")
    except UpstreamUnavailableError:
        return
    pytest.fail(f"expected a raise, got a fabricated answer: {result!r}")


@pytest.mark.asyncio
async def test_generate_rejects_empty_completions(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"response": "   "})

    client = _client_with(httpx.MockTransport(handler), monkeypatch)
    with pytest.raises(UpstreamUnavailableError):
        await client.generate("anything")


@pytest.mark.asyncio
async def test_generate_captures_token_counts(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"response": "42 days", "prompt_eval_count": 128, "eval_count": 7},
        )

    client = _client_with(httpx.MockTransport(handler), monkeypatch)
    result = await client.generate("how many days?")
    assert result.text == "42 days"
    assert result.prompt_tokens == 128
    assert result.completion_tokens == 7
    assert result.total_tokens == 135


@pytest.mark.asyncio
async def test_embed_raises_instead_of_returning_a_hash_vector(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model 'nomic-embed-text' not found"})

    client = _client_with(httpx.MockTransport(handler), monkeypatch)
    with pytest.raises(UpstreamUnavailableError):
        await client.embed("annual leave policy")


@pytest.mark.asyncio
async def test_embed_rejects_wrong_dimensions(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embeddings": [[0.1] * 384]})

    client = _client_with(httpx.MockTransport(handler), monkeypatch)
    with pytest.raises(UpstreamUnavailableError) as exc:
        await client.embed("text")
    assert "dimensions" in str(exc.value).lower()


@pytest.mark.asyncio
async def test_embed_returns_real_vectors(monkeypatch):
    expected = [0.01 * i for i in range(settings.EMBED_DIMENSIONS)]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embeddings": [expected]})

    client = _client_with(httpx.MockTransport(handler), monkeypatch)
    vector = await client.embed("text")
    assert len(vector) == settings.EMBED_DIMENSIONS
    assert vector == pytest.approx(expected)
