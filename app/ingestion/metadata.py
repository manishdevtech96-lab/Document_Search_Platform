"""Chunk metadata enrichment.

Runs as a required stage of the ingestion pipeline. When it was skipped, chunks
carried no ``filename``, so every generated citation fell back to the literal
string "Doc" and readers could not tell which document an answer came from.
"""
from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional, Sequence


class MetadataEnricher:
    @staticmethod
    def enrich(
        chunks: Sequence[Dict[str, Any]],
        document_id: str,
        filename: str,
        *,
        file_hash: Optional[str] = None,
        source: Optional[str] = None,
        title: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        enriched: List[Dict[str, Any]] = []
        for index, chunk in enumerate(chunks):
            chunk_id = chunk.get("chunk_id") or str(uuid.uuid4())
            page_number = chunk.get("page_number", 1)
            section = chunk.get("section") or "Introduction"
            chunk_index = chunk.get("chunk_index", index)

            metadata = {
                "document_id": str(document_id),
                "chunk_id": chunk_id,
                "chunk_index": chunk_index,
                "filename": filename,
                "page_number": page_number,
                "section": section,
            }
            if title:
                metadata["title"] = title
            if source:
                metadata["source"] = source
            if file_hash:
                metadata["file_hash"] = file_hash

            enriched.append(
                {
                    "chunk_id": chunk_id,
                    "document_id": str(document_id),
                    "chunk_index": chunk_index,
                    "filename": filename,
                    "content": chunk["content"],
                    "page_number": page_number,
                    "section": section,
                    "metadata": metadata,
                }
            )
        return enriched
