"""Semantic retrieval through the LlamaIndex vector index."""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from app.config import settings
from app.exceptions import UpstreamUnavailableError
from app.observability import semconv as sc
from app.observability.phoenix_tracing import set_retrieval_documents, span
from app.rag.vector_store import get_index

logger = logging.getLogger(__name__)


def _node_to_dict(node_with_score: Any) -> Dict[str, Any]:
    node = node_with_score.node
    meta = node.metadata or {}
    return {
        "node_id": node.node_id,
        "document_id": meta.get("document_id"),
        "filename": meta.get("filename"),
        "page_number": meta.get("page_number"),
        "section": meta.get("section"),
        "chunk_index": meta.get("chunk_index"),
        "content": node.get_content(),
        "score": float(node_with_score.score) if node_with_score.score is not None else 0.0,
    }


class PGVectorRetriever:
    """Thin wrapper over ``VectorStoreIndex.as_retriever`` returning plain dicts."""

    def __init__(self, top_k: Optional[int] = None) -> None:
        self.top_k = top_k or settings.SIMILARITY_TOP_K

    async def retrieve(
        self, query: str, top_k: Optional[int] = None, min_score: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        query = (query or "").strip()
        if not query:
            return []

        k = top_k or self.top_k
        threshold = settings.SIMILARITY_THRESHOLD if min_score is None else min_score

        with span("retriever.vector_search", sc.SpanKind.RETRIEVER, input_value=query) as rspan:
            rspan.set_attribute("retrieval.top_k", k)
            rspan.set_attribute("retrieval.min_score", threshold)
            try:
                retriever = get_index().as_retriever(similarity_top_k=k)
                nodes = await retriever.aretrieve(query)
            except UpstreamUnavailableError:
                raise
            except Exception as exc:
                raise UpstreamUnavailableError(
                    f"Vector search failed: {type(exc).__name__}: {exc}"
                ) from exc

            results = [_node_to_dict(n) for n in nodes]
            kept = [r for r in results if r["score"] >= threshold]

            rspan.set_attribute("retrieval.returned", len(results))
            rspan.set_attribute("retrieval.above_threshold", len(kept))
            set_retrieval_documents(rspan, kept)

            logger.info(
                "Vector search '%s...': %d hits, %d above score %.2f",
                query[:48], len(results), len(kept), threshold,
            )
            return kept


def retrieve_sync(
    query: str, top_k: Optional[int] = None, min_score: Optional[float] = None
) -> List[Dict[str, Any]]:
    """Synchronous retrieval for CrewAI tools.

    Uses LlamaIndex's sync path, which goes through PGVectorStore's psycopg2 engine.
    Calling the async path from a worker thread would reuse asyncpg connections
    across event loops.
    """
    query = (query or "").strip()
    if not query:
        return []

    k = top_k or settings.SIMILARITY_TOP_K
    threshold = settings.SIMILARITY_THRESHOLD if min_score is None else min_score

    with span("retriever.vector_search_sync", sc.SpanKind.RETRIEVER, input_value=query) as rspan:
        rspan.set_attribute("retrieval.top_k", k)
        rspan.set_attribute("retrieval.min_score", threshold)
        try:
            nodes = get_index().as_retriever(similarity_top_k=k).retrieve(query)
        except Exception as exc:
            raise UpstreamUnavailableError(
                f"Vector search failed: {type(exc).__name__}: {exc}"
            ) from exc

        results = [_node_to_dict(n) for n in nodes]
        kept = [r for r in results if r["score"] >= threshold]
        rspan.set_attribute("retrieval.returned", len(results))
        rspan.set_attribute("retrieval.above_threshold", len(kept))
        set_retrieval_documents(rspan, kept)
        return kept
