"""Document registry endpoints."""
from __future__ import annotations

import logging
import uuid
from typing import List

from fastapi import APIRouter, Depends, File, Request, Response, UploadFile
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.rate_limit import limiter
from app.api.schemas import (
    ERROR_RESPONSES,
    ChunkSummary,
    DeleteDocumentResponse,
    DocumentDetail,
    DocumentSummary,
    IngestionResponse,
)
from app.config import settings
from app.database.db import get_db
from app.database.models import Document
from app.exceptions import DocumentNotFoundError, InvalidDocumentIdError
from app.rag.vector_store import delete_document_chunks, list_chunks

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["Documents"], responses=ERROR_RESPONSES)


def _parse_uuid(document_id: str) -> uuid.UUID:
    try:
        return uuid.UUID(str(document_id))
    except (ValueError, AttributeError, TypeError) as exc:
        raise InvalidDocumentIdError(
            f"'{document_id}' is not a valid document id. Expected a UUID."
        ) from exc


def _to_summary(doc: Document) -> DocumentSummary:
    return DocumentSummary(
        id=str(doc.id),
        filename=doc.filename,
        title=doc.title,
        file_hash=doc.file_hash,
        status=doc.status,
        page_count=doc.page_count,
        chunk_count=doc.chunk_count,
        metadata=doc.doc_metadata or {},
        created_at=doc.created_at,
    )


@router.get(
    "",
    response_model=List[DocumentSummary],
    summary="List indexed documents",
    description="Every document in the registry with its indexing status and chunk count.",
)
async def list_documents(db: AsyncSession = Depends(get_db)) -> List[DocumentSummary]:
    result = await db.execute(select(Document).order_by(Document.created_at.desc()))
    return [_to_summary(doc) for doc in result.scalars().all()]


@router.get(
    "/{document_id}",
    response_model=DocumentDetail,
    summary="Get a document and its chunk breakdown",
    description="Registry metadata plus the indexed chunks, in document order.",
)
async def get_document(document_id: str, db: AsyncSession = Depends(get_db)) -> DocumentDetail:
    doc_uuid = _parse_uuid(document_id)
    doc = await db.get(Document, doc_uuid)
    if doc is None:
        raise DocumentNotFoundError(f"No document with id {document_id}.")

    chunks = await list_chunks(db, str(doc.id))
    return DocumentDetail(
        **_to_summary(doc).model_dump(),
        total_chunks=len(chunks),
        chunks=[
            ChunkSummary(
                node_id=c["node_id"],
                document_id=c.get("document_id"),
                filename=c.get("filename"),
                page_number=c.get("page_number"),
                section=c.get("section"),
                chunk_index=c.get("chunk_index"),
                content_snippet=(c.get("content") or "")[:200],
            )
            for c in chunks
        ],
    )


@router.delete(
    "/{document_id}",
    response_model=DeleteDocumentResponse,
    summary="Delete a document and its vectors",
    description="Removes the registry entry and every chunk vector belonging to the document.",
)
async def delete_document(
    document_id: str, db: AsyncSession = Depends(get_db)
) -> DeleteDocumentResponse:
    doc_uuid = _parse_uuid(document_id)
    doc = await db.get(Document, doc_uuid)
    if doc is None:
        raise DocumentNotFoundError(f"No document with id {document_id}.")

    filename = doc.filename
    removed = await delete_document_chunks(db, str(doc.id))
    await db.delete(doc)
    await db.commit()

    logger.info("Deleted document %s ('%s') and %d chunks.", document_id, filename, removed)
    return DeleteDocumentResponse(
        status="deleted", document_id=str(doc_uuid), filename=filename, chunks_removed=removed
    )


@router.post(
    "/upload",
    response_model=IngestionResponse,
    summary="Upload and index a document",
    description=(
        "Alias of `POST /api/v1/ingestion/upload`. Accepts a multipart file, stores it "
        "in the managed data directory under a sanitised name, and indexes it."
    ),
)
@limiter.limit(settings.RATE_LIMIT_INGEST)
async def upload_document_endpoint(
    request: Request,
    response: Response,
    file: UploadFile = File(..., description="PDF, Markdown, text, DOCX or HTML document."),
    db: AsyncSession = Depends(get_db),
) -> IngestionResponse:
    from app.api.ingestion import store_and_ingest

    return await store_and_ingest(file, db)
