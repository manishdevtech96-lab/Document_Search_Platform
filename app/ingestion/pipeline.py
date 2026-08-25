"""End-to-end ingestion: load -> parse -> chunk -> enrich -> index -> register.

Every stage runs under the execution harness, so each has its own span, retry
policy and timeout, and every stage is recorded against the ingestion job.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models import Document, DocumentStatus, IngestionJob, JobStatus
from app.exceptions import IngestionFailedError, PlatformError
from app.harness.orchestrator import AIHarnessOrchestrator
from app.ingestion.chunker import DocumentChunker
from app.ingestion.loader import DocumentLoader
from app.ingestion.metadata import MetadataEnricher
from app.ingestion.parser import DoclingParser
from app.observability import semconv as sc
from app.observability.phoenix_tracing import span
from app.rag.indexer import PGVectorIndexer

logger = logging.getLogger(__name__)


@dataclass
class IngestionResult:
    status: str
    document_id: str
    filename: str
    indexed_chunks: int
    job_id: str
    page_count: Optional[int] = None
    message: Optional[str] = None


class IngestionPipeline:
    def __init__(self) -> None:
        self.loader = DocumentLoader()
        self.parser = DoclingParser()
        self.chunker = DocumentChunker()
        self.indexer = PGVectorIndexer()
        self.harness = AIHarnessOrchestrator()

    async def ingest(
        self,
        file_path: str | Path,
        session: AsyncSession,
        *,
        source: Optional[str] = None,
    ) -> IngestionResult:
        path = Path(file_path)

        job = IngestionJob(status=JobStatus.RUNNING)
        session.add(job)
        await session.commit()
        await session.refresh(job)
        job_id = str(job.id)

        with span("ingestion.pipeline", sc.SpanKind.CHAIN, input_value=str(path)) as pipeline_span:
            pipeline_span.set_attribute("ingestion.job_id", job_id)
            try:
                identity = await self.harness.run_step(
                    "ingestion.load",
                    lambda: self._load(path),
                    timeout=60.0,
                    record_output=False,
                )
                file_hash = identity["file_hash"]
                filename = identity["filename"]
                pipeline_span.set_attribute("document.filename", filename)
                pipeline_span.set_attribute("document.file_hash", file_hash)

                existing = await self._find_by_hash(session, file_hash)
                if existing is not None:
                    job.status = JobStatus.SKIPPED_DUPLICATE
                    job.document_id = existing.id
                    job.completed_at = datetime.now(timezone.utc)
                    await session.commit()
                    pipeline_span.set_attribute("ingestion.skipped", True)
                    logger.info("Skipping '%s': identical content already ingested.", filename)
                    return IngestionResult(
                        status="skipped",
                        document_id=str(existing.id),
                        filename=existing.filename,
                        indexed_chunks=existing.chunk_count,
                        job_id=job_id,
                        page_count=existing.page_count,
                        message="A document with identical content is already indexed.",
                    )

                parsed = await self.harness.run_step(
                    "ingestion.parse",
                    lambda: self._parse(path),
                    timeout=600.0,
                    record_output=False,
                )
                page_count = int(parsed.get("total_pages") or 1)
                pipeline_span.set_attribute("document.page_count", page_count)
                pipeline_span.set_attribute("document.parser", parsed.get("parser", "unknown"))

                document = Document(
                    filename=filename,
                    title=parsed.get("title"),
                    source=source,
                    file_path=str(path),
                    file_hash=file_hash,
                    page_count=page_count,
                    status=DocumentStatus.PROCESSING,
                    doc_metadata={
                        "total_pages": page_count,
                        "parser": parsed.get("parser"),
                        "size_bytes": identity.get("size_bytes"),
                        "source": source,
                    },
                )
                session.add(document)
                await session.commit()
                await session.refresh(document)
                document_id = str(document.id)
                job.document_id = document.id
                await session.commit()

                chunks = await self.harness.run_step(
                    "ingestion.chunk",
                    lambda: self._chunk(parsed, document_id),
                    timeout=120.0,
                    record_output=False,
                )
                if not chunks:
                    raise IngestionFailedError(
                        f"'{filename}' produced no text chunks. It may be an empty or "
                        f"image-only document."
                    )

                enriched = MetadataEnricher.enrich(
                    chunks,
                    document_id=document_id,
                    filename=filename,
                    file_hash=file_hash,
                    source=source,
                )
                pipeline_span.set_attribute("ingestion.chunk_count", len(enriched))

                indexed = await self.harness.run_step(
                    "ingestion.index",
                    lambda: self.indexer.index_chunks(enriched),
                    timeout=1800.0,
                    record_output=False,
                )

                document.status = DocumentStatus.PROCESSED
                document.chunk_count = indexed
                job.status = JobStatus.COMPLETED
                job.chunks_indexed = indexed
                job.completed_at = datetime.now(timezone.utc)
                await session.commit()

                pipeline_span.set_attribute("ingestion.indexed_chunks", indexed)
                logger.info("Ingested '%s' as %s (%d chunks).", filename, document_id, indexed)

                return IngestionResult(
                    status="success",
                    document_id=document_id,
                    filename=filename,
                    indexed_chunks=indexed,
                    job_id=job_id,
                    page_count=page_count,
                )

            except Exception as exc:
                await self._fail_job(session, job, exc)
                if isinstance(exc, PlatformError):
                    raise
                raise IngestionFailedError(f"Ingestion failed: {exc}") from exc

    # ── stages ─────────────────────────────────────────────────────────────
    async def _load(self, path: Path) -> Dict[str, Any]:
        return self.loader.load_document(path)

    async def _parse(self, path: Path) -> Dict[str, Any]:
        return self.parser.parse(path)

    async def _chunk(self, parsed: Dict[str, Any], document_id: str) -> List[Dict[str, Any]]:
        return self.chunker.chunk_document(parsed, document_id=document_id)

    @staticmethod
    async def _find_by_hash(session: AsyncSession, file_hash: str) -> Optional[Document]:
        result = await session.execute(select(Document).where(Document.file_hash == file_hash))
        return result.scalar_one_or_none()

    @staticmethod
    async def _fail_job(session: AsyncSession, job: IngestionJob, exc: Exception) -> None:
        """Record the failure on its own transaction so the job history survives."""
        job_id = getattr(job, "id", None)
        doc_id = getattr(job, "document_id", None)
        try:
            await session.rollback()
            if job_id:
                db_job = await session.get(IngestionJob, job_id)
                if db_job:
                    db_job.status = JobStatus.FAILED
                    db_job.error_message = f"{type(exc).__name__}: {exc}"[:2000]
                    db_job.completed_at = datetime.now(timezone.utc)
            if doc_id:
                doc = await session.get(Document, doc_id)
                if doc is not None:
                    doc.status = DocumentStatus.FAILED
            await session.commit()
        except Exception:  # pragma: no cover
            await session.rollback()
            logger.exception("Could not record ingestion failure for job %s", str(job_id) if job_id else "unknown")


ingestion_pipeline = IngestionPipeline()
