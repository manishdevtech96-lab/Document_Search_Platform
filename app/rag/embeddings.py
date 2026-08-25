"""LlamaIndex embedding adapter backed by the platform's Ollama client.

Using an adapter rather than ``llama_index.embeddings.ollama.OllamaEmbedding``
directly keeps one embedding code path, so dimension validation and the
"never fabricate a vector" rule apply to everything LlamaIndex indexes or queries.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, List

from llama_index.core.base.embeddings.base import BaseEmbedding

from app.config import settings
from app.llm.ollama_client import OllamaClient, ollama_client

logger = logging.getLogger(__name__)


def _run_sync(coro: Any) -> Any:
    """Run a coroutine from a synchronous caller.

    LlamaIndex calls the sync hooks from CrewAI's worker threads, which have no
    running event loop. If a loop *is* running in this thread the caller is on the
    async path and should be using the ``a*`` methods.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    raise RuntimeError(
        "Synchronous embedding was called from inside a running event loop. "
        "Use the async embedding methods on this code path."
    )


class OllamaBackedEmbedding(BaseEmbedding):
    """Adapter exposing :class:`OllamaClient` as a LlamaIndex embedding model."""

    _client: OllamaClient

    def __init__(self, client: OllamaClient | None = None, **kwargs: Any) -> None:
        super().__init__(
            model_name=(client or ollama_client).embed_model,
            embed_batch_size=kwargs.pop("embed_batch_size", 16),
            **kwargs,
        )
        object.__setattr__(self, "_client", client or ollama_client)

    @classmethod
    def class_name(cls) -> str:
        return "OllamaBackedEmbedding"

    # ── async (primary path) ───────────────────────────────────────────────
    async def _aget_query_embedding(self, query: str) -> List[float]:
        return await self._client.embed(query)

    async def _aget_text_embedding(self, text: str) -> List[float]:
        return await self._client.embed(text)

    async def _aget_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        return await self._client.embed_batch(texts)

    # ── sync (CrewAI tool path) ────────────────────────────────────────────
    def _get_query_embedding(self, query: str) -> List[float]:
        return _run_sync(self._client.embed(query))

    def _get_text_embedding(self, text: str) -> List[float]:
        return _run_sync(self._client.embed(text))

    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        return _run_sync(self._client.embed_batch(texts))


def build_embedding_model() -> OllamaBackedEmbedding:
    logger.info(
        "Embedding model: %s (%d dims) via %s",
        settings.OLLAMA_EMBED_MODEL,
        settings.EMBED_DIMENSIONS,
        settings.OLLAMA_BASE_URL,
    )
    return OllamaBackedEmbedding()
