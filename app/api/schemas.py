"""Pydantic request/response models.

Every route declares a response model so the generated OpenAPI schema documents
real shapes rather than bare ``200: {}``.
"""
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


# ── Shared ─────────────────────────────────────────────────────────────────
class ErrorDetail(BaseModel):
    """Standard error envelope returned by every failing endpoint."""

    detail: str = Field(..., description="Human-readable description of the failure.")
    code: str = Field(..., description="Stable machine-readable error code.")
    request_id: Optional[str] = Field(None, description="Correlates with server logs and traces.")

    model_config = {
        "json_schema_extra": {
            "example": {
                "detail": "Document not found",
                "code": "document_not_found",
                "request_id": "8f14e45f-ea0d-4c1b-9c1a-2b3d4e5f6a7b",
            }
        }
    }


ERROR_RESPONSES: Dict[int | str, Dict[str, Any]] = {
    400: {"model": ErrorDetail, "description": "Malformed request"},
    401: {"model": ErrorDetail, "description": "Missing or invalid API key"},
    404: {"model": ErrorDetail, "description": "Resource not found"},
    413: {"model": ErrorDetail, "description": "Uploaded file exceeds the size limit"},
    415: {"model": ErrorDetail, "description": "Unsupported file type"},
    422: {"model": ErrorDetail, "description": "Request failed validation"},
    429: {"model": ErrorDetail, "description": "Rate limit exceeded"},
    503: {"model": ErrorDetail, "description": "A required upstream service is unavailable"},
}


# ── Health ─────────────────────────────────────────────────────────────────
class ComponentHealth(BaseModel):
    status: Literal["healthy", "unhealthy", "disabled"]
    detail: Optional[str] = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"] = Field(..., description="Overall service status.")
    service: str
    version: str
    environment: str
    components: Dict[str, ComponentHealth] = Field(
        ..., description="Per-dependency health: database, ollama_llm, ollama_embeddings, tracing."
    )


# ── Documents ──────────────────────────────────────────────────────────────
class DocumentSummary(BaseModel):
    id: str
    filename: str
    title: Optional[str] = None
    file_hash: str
    status: str
    page_count: Optional[int] = None
    chunk_count: int
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: Optional[datetime] = None


class ChunkSummary(BaseModel):
    node_id: str
    document_id: Optional[str] = None
    filename: Optional[str] = None
    page_number: Optional[int] = None
    section: Optional[str] = None
    chunk_index: Optional[int] = None
    content_snippet: str


class DocumentDetail(DocumentSummary):
    total_chunks: int
    chunks: List[ChunkSummary]


class DeleteDocumentResponse(BaseModel):
    status: Literal["deleted"]
    document_id: str
    filename: str
    chunks_removed: int


# ── Ingestion ──────────────────────────────────────────────────────────────
class IngestionRequest(BaseModel):
    file_path: str = Field(
        ...,
        description="Path to a file already present on the server, relative to the configured raw data directory.",
        examples=["Swan_Aquatics_Cert_Validation_Workflow.pdf"],
    )


class IngestionResponse(BaseModel):
    status: Literal["success", "skipped"]
    document_id: str
    filename: str
    indexed_chunks: int
    page_count: Optional[int] = None
    job_id: str
    message: Optional[str] = None


# ── Search ─────────────────────────────────────────────────────────────────
class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4096, examples=["certificate validation steps"])
    top_k: int = Field(5, ge=1, le=50)
    min_score: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Override the configured similarity floor."
    )


class RetrievedChunk(BaseModel):
    node_id: str
    document_id: Optional[str] = None
    filename: Optional[str] = None
    page_number: Optional[int] = None
    section: Optional[str] = None
    content: str
    score: float = Field(..., description="Cosine similarity in 0..1; higher is closer.")


class SearchResponse(BaseModel):
    query: str
    results_count: int
    results: List[RetrievedChunk]


# ── Chat ───────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4096)
    top_k: Optional[int] = Field(None, ge=1, le=50)


class ChatResponse(BaseModel):
    answer: str
    sources: List[RetrievedChunk]
    status: Literal["SUCCESS", "INSUFFICIENT_EVIDENCE"]
    engine: Literal["crewai", "deterministic"] = Field(
        ..., description="Which pipeline produced this answer."
    )
    trace_id: str = Field(
        ..., description="OpenTelemetry trace id; searchable directly in Arize Phoenix."
    )
    latency_ms: int


# ── OpenAI-compatible ──────────────────────────────────────────────────────
class OpenAIMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class OpenAIChatRequest(BaseModel):
    model: str = "document-search-agent"
    messages: List[OpenAIMessage]
    stream: bool = False
    temperature: Optional[float] = None


class OpenAIModel(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int
    owned_by: str


class OpenAIModelList(BaseModel):
    object: Literal["list"] = "list"
    data: List[OpenAIModel]


class OpenAIChoice(BaseModel):
    index: int
    message: OpenAIMessage
    finish_reason: str


class OpenAIUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class OpenAIChatResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: List[OpenAIChoice]
    usage: OpenAIUsage
