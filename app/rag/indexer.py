"""Write enriched chunks into the LlamaIndex vector store."""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Sequence

from app.observability import semconv as sc
from app.observability.phoenix_tracing import span
from app.rag.vector_store import get_index

logger = logging.getLogger(__name__)

#: Metadata keys excluded from the text the embedding model sees, so that vectors
#: represent document content rather than bookkeeping fields.
_EXCLUDED_EMBED_KEYS = ["document_id", "chunk_id", "chunk_index", "file_hash"]


def _to_nodes(chunks: Sequence[Dict[str, Any]]) -> List[Any]:
    from llama_index.core.schema import NodeRelationship, RelatedNodeInfo, TextNode

    nodes: List[Any] = []
    for chunk in chunks:
        content = (chunk.get("content") or "").strip()
        if not content:
            continue
        metadata = dict(chunk.get("metadata") or {})
        metadata.setdefault("document_id", chunk.get("document_id"))
        metadata.setdefault("filename", chunk.get("filename"))
        metadata.setdefault("page_number", chunk.get("page_number"))
        metadata.setdefault("section", chunk.get("section"))
        metadata.setdefault("chunk_index", chunk.get("chunk_index"))

        node = TextNode(
            id_=str(chunk.get("chunk_id")) if chunk.get("chunk_id") else None,
            text=content,
            metadata={k: v for k, v in metadata.items() if v is not None},
            excluded_embed_metadata_keys=list(_EXCLUDED_EMBED_KEYS),
            excluded_llm_metadata_keys=list(_EXCLUDED_EMBED_KEYS),
        )
        document_id = chunk.get("document_id")
        if document_id:
            # Gives every node a ref_doc_id so a document can be deleted as a unit.
            node.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(
                node_id=str(document_id)
            )
        nodes.append(node)
    return nodes


class PGVectorIndexer:
    """Indexes chunks through LlamaIndex into PostgreSQL + PGVector."""

    async def index_chunks(self, chunks: Sequence[Dict[str, Any]]) -> int:
        nodes = _to_nodes(chunks)
        if not nodes:
            logger.warning("No non-empty chunks to index.")
            return 0

        with span("index.upsert_nodes", sc.SpanKind.CHAIN) as index_span:
            index_span.set_attribute("index.node_count", len(nodes))
            index = get_index()
            await index.ainsert_nodes(nodes)
            logger.info("Indexed %d chunks into the vector store.", len(nodes))
            return len(nodes)
