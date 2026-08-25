"""LlamaIndex vector store and index.

PostgreSQL + PGVector is fronted by LlamaIndex's ``PGVectorStore``; retrieval goes
through a ``VectorStoreIndex``. This module is the only place that knows about
LlamaIndex's physical table layout.
"""
from __future__ import annotations

import logging
import threading
from typing import Any, Dict, List

from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings

logger = logging.getLogger(__name__)

#: LlamaIndex prefixes its physical table with "data_".
VECTOR_TABLE_NAME = "document_chunks"
PHYSICAL_TABLE = f"data_{VECTOR_TABLE_NAME}"

_lock = threading.RLock()
_index = None
_vector_store = None


def _connection_params() -> Dict[str, Any]:
    url = make_url(settings.DATABASE_URL)
    return {
        "host": url.host or "localhost",
        "port": url.port or 5432,
        "user": url.username or "postgres",
        "password": url.password or "",
        "database": url.database or "document_search",
    }


def build_vector_store():
    from llama_index.vector_stores.postgres import PGVectorStore

    params = _connection_params()
    return PGVectorStore.from_params(
        **params,
        table_name=VECTOR_TABLE_NAME,
        embed_dim=settings.EMBED_DIMENSIONS,
        hybrid_search=False,
        use_jsonb=True,
        hnsw_kwargs={
            "hnsw_m": 16,
            "hnsw_ef_construction": 64,
            "hnsw_ef_search": 40,
            "hnsw_dist_method": "vector_cosine_ops",
        },
    )


def get_index():
    """Return the process-wide :class:`VectorStoreIndex`, creating it on first use."""
    global _index, _vector_store
    if _index is not None:
        return _index
    with _lock:
        if _index is not None:
            return _index

        from llama_index.core import Settings as LlamaSettings
        from llama_index.core import StorageContext, VectorStoreIndex

        from app.rag.embeddings import build_embedding_model

        # No global LLM: LlamaIndex is used for indexing and retrieval only.
        # Answer synthesis is the CrewAI Answer Agent's job.
        LlamaSettings.llm = None
        LlamaSettings.embed_model = build_embedding_model()
        LlamaSettings.chunk_size = settings.CHUNK_SIZE
        LlamaSettings.chunk_overlap = settings.CHUNK_OVERLAP

        _vector_store = build_vector_store()
        storage_context = StorageContext.from_defaults(vector_store=_vector_store)
        _index = VectorStoreIndex.from_vector_store(
            vector_store=_vector_store,
            storage_context=storage_context,
            embed_model=LlamaSettings.embed_model,
        )
        logger.info("LlamaIndex VectorStoreIndex ready (table=%s).", PHYSICAL_TABLE)
        return _index


def get_vector_store():
    get_index()
    return _vector_store


def reset_index() -> None:
    """Drop cached handles. Used by tests."""
    global _index, _vector_store
    with _lock:
        _index = None
        _vector_store = None


# ── read helpers ───────────────────────────────────────────────────────────
async def count_chunks(session: AsyncSession, document_id: str) -> int:
    result = await session.execute(
        text(
            f"SELECT count(*) FROM {PHYSICAL_TABLE} "  # noqa: S608 - fixed identifier
            "WHERE metadata_->>'document_id' = :doc_id"
        ),
        {"doc_id": str(document_id)},
    )
    return int(result.scalar() or 0)


async def list_chunks(
    session: AsyncSession, document_id: str, limit: int = 200
) -> List[Dict[str, Any]]:
    result = await session.execute(
        text(
            f"SELECT node_id, text, metadata_ FROM {PHYSICAL_TABLE} "  # noqa: S608
            "WHERE metadata_->>'document_id' = :doc_id "
            "ORDER BY (metadata_->>'chunk_index')::int NULLS LAST "
            "LIMIT :limit"
        ),
        {"doc_id": str(document_id), "limit": limit},
    )
    rows = result.mappings().all()
    chunks: List[Dict[str, Any]] = []
    for row in rows:
        meta = row["metadata_"] or {}
        chunks.append(
            {
                "node_id": row["node_id"],
                "document_id": meta.get("document_id"),
                "filename": meta.get("filename"),
                "page_number": meta.get("page_number"),
                "section": meta.get("section"),
                "chunk_index": meta.get("chunk_index"),
                "content": row["text"] or "",
            }
        )
    return chunks


async def delete_document_chunks(session: AsyncSession, document_id: str) -> int:
    """Remove every vector belonging to a document. Returns the number deleted."""
    result = await session.execute(
        text(
            f"DELETE FROM {PHYSICAL_TABLE} "  # noqa: S608
            "WHERE metadata_->>'document_id' = :doc_id"
        ),
        {"doc_id": str(document_id)},
    )
    await session.commit()
    return int(result.rowcount or 0)


async def total_chunk_count(session: AsyncSession) -> int:
    try:
        result = await session.execute(text(f"SELECT count(*) FROM {PHYSICAL_TABLE}"))  # noqa: S608
        return int(result.scalar() or 0)
    except Exception:
        return 0
