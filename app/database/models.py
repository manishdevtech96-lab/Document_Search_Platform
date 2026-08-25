"""Relational models.

Chunk vectors live in the table managed by LlamaIndex's ``PGVectorStore``
(``data_document_chunks``); see :mod:`app.rag.vector_store`. These models hold the
document registry and ingestion job history that the vector store does not track.
"""
import uuid
from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class DocumentStatus:
    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    PROCESSED = "PROCESSED"
    FAILED = "FAILED"


class JobStatus:
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    SKIPPED_DUPLICATE = "SKIPPED_DUPLICATE"


class Document(Base):
    """Registry of ingested source documents."""

    __tablename__ = "documents"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    filename = Column(String(255), nullable=False)
    title = Column(String(255), nullable=True)
    source = Column(String(255), nullable=True)
    file_path = Column(String(1024), nullable=True)
    file_hash = Column(String(64), nullable=False, unique=True, index=True)
    page_count = Column(Integer, nullable=True)
    chunk_count = Column(Integer, nullable=False, default=0)
    status = Column(String(50), nullable=False, default=DocumentStatus.PENDING, index=True)
    doc_metadata = Column("metadata", JSONB, default=dict)
    created_at = Column(DateTime(timezone=True), default=_utcnow)
    updated_at = Column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    ingestion_jobs = relationship(
        "IngestionJob", back_populates="document", cascade="all, delete-orphan"
    )


class IngestionJob(Base):
    """One ingestion attempt for one document."""

    __tablename__ = "ingestion_jobs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_id = Column(
        UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"), nullable=True
    )
    status = Column(String(50), nullable=False, default=JobStatus.PENDING, index=True)
    error_message = Column(Text, nullable=True)
    chunks_indexed = Column(Integer, nullable=False, default=0)
    started_at = Column(DateTime(timezone=True), default=_utcnow)
    completed_at = Column(DateTime(timezone=True), nullable=True)

    document = relationship("Document", back_populates="ingestion_jobs")
