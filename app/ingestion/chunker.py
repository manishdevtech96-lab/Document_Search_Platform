"""Structure-aware chunking.

Chunks respect section boundaries: a new heading starts a new chunk rather than
being glued onto the previous section's text. Page numbers follow the source
elements so citations point at the right page.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Iterable, List

from app.config import settings
from app.ingestion.parser import HEADING_LABELS

logger = logging.getLogger(__name__)

DEFAULT_SECTION = "Introduction"


class DocumentChunker:
    def __init__(self, chunk_size: int | None = None, chunk_overlap: int | None = None) -> None:
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")

    def chunk(self, parsed_doc: Dict[str, Any]) -> List[Dict[str, Any]]:
        elements: Iterable[Dict[str, Any]] = parsed_doc.get("elements") or []
        chunks: List[Dict[str, Any]] = []

        section = DEFAULT_SECTION
        buffer: List[str] = []
        buffer_pages: List[int] = []

        def flush() -> None:
            if not buffer:
                return
            words = " ".join(buffer).split()
            page = min(buffer_pages) if buffer_pages else 1
            step = self.chunk_size - self.chunk_overlap
            for start in range(0, len(words), step):
                window = words[start : start + self.chunk_size]
                if not window:
                    continue
                chunks.append(
                    {
                        "content": " ".join(window),
                        "page_number": page,
                        "section": section,
                    }
                )
                if start + self.chunk_size >= len(words):
                    break
            buffer.clear()
            buffer_pages.clear()

        for element in elements:
            text = (element.get("text") or "").strip()
            if not text:
                continue
            label = (element.get("label") or "text").lower()
            page = int(element.get("page") or 1)

            if label in HEADING_LABELS:
                flush()
                section = text[:250]
                continue

            buffer.append(text)
            buffer_pages.append(page)

            if len(" ".join(buffer).split()) >= self.chunk_size:
                flush()

        flush()

        logger.info(
            "Chunked '%s' into %d chunks (size=%d overlap=%d).",
            parsed_doc.get("filename"), len(chunks), self.chunk_size, self.chunk_overlap,
        )
        return chunks

    def chunk_document(self, parsed_doc: Dict[str, Any], document_id: str) -> List[Dict[str, Any]]:
        chunks = self.chunk(parsed_doc)
        for index, chunk in enumerate(chunks):
            chunk["document_id"] = document_id
            chunk["chunk_index"] = index
        return chunks


StructureAwareChunker = DocumentChunker
