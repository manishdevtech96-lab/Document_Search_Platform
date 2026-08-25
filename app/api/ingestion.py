"""Ingestion endpoints."""
from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter, Depends, File, Request, Response, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.rate_limit import limiter
from app.api.schemas import ERROR_RESPONSES, IngestionRequest, IngestionResponse
from app.config import settings
from app.database.db import get_db
from app.exceptions import FileTooLargeError, SourceFileNotFoundError
from app.ingestion.loader import resolve_within_raw_dir, validate_extension
from app.ingestion.pipeline import ingestion_pipeline

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/ingestion", tags=["Ingestion"], responses=ERROR_RESPONSES)

_UPLOAD_CHUNK = 1024 * 1024


@router.post(
    "",
    response_model=IngestionResponse,
    summary="Index a file already on the server",
    description=(
        "Parses, chunks, embeds and indexes a document that already exists in the "
        "managed data directory. The path is resolved inside that directory; absolute "
        "paths and traversal sequences are rejected. Content-identical documents are "
        "skipped rather than duplicated."
    ),
)
@limiter.limit(settings.RATE_LIMIT_INGEST)
async def run_ingestion(
    request: Request,
    response: Response,
    payload: IngestionRequest,
    db: AsyncSession = Depends(get_db),
) -> IngestionResponse:
    target = resolve_within_raw_dir(payload.file_path)
    if not target.is_file():
        raise SourceFileNotFoundError(
            f"'{Path(payload.file_path).name}' is not present in the managed data directory."
        )
    validate_extension(target.name)

    result = await ingestion_pipeline.ingest(target, db, source="local")
    return IngestionResponse(**result.__dict__)


@router.post(
    "/upload",
    response_model=IngestionResponse,
    summary="Upload and index a document",
    description=(
        "Accepts a multipart upload, writes it into the managed data directory under a "
        "sanitised basename, then parses, chunks, embeds and indexes it."
    ),
)
@limiter.limit(settings.RATE_LIMIT_INGEST)
async def upload_and_ingest_document(
    request: Request,
    response: Response,
    file: UploadFile = File(..., description="PDF, Markdown, text, DOCX or HTML document."),
    db: AsyncSession = Depends(get_db),
) -> IngestionResponse:
    return await store_and_ingest(file, db)


async def store_and_ingest(file: UploadFile, db: AsyncSession) -> IngestionResponse:
    """Shared upload implementation used by both upload routes."""
    # sanitise before touching the filesystem: the client controls this string.
    target = resolve_within_raw_dir(file.filename or "upload")
    validate_extension(target.name)

    written = 0
    try:
        with target.open("wb") as sink:
            while chunk := await file.read(_UPLOAD_CHUNK):
                written += len(chunk)
                if written > settings.MAX_UPLOAD_BYTES:
                    sink.close()
                    target.unlink(missing_ok=True)
                    raise FileTooLargeError(
                        f"Upload exceeds the {settings.MAX_UPLOAD_BYTES / 1_048_576:.0f} MB limit."
                    )
                sink.write(chunk)
    except FileTooLargeError:
        raise
    except Exception:
        target.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    logger.info("Stored upload as %s (%d bytes).", target.name, written)
    result = await ingestion_pipeline.ingest(target, db, source="upload")
    return IngestionResponse(**result.__dict__)
