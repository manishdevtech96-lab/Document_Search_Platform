"""Direct semantic search over indexed chunks."""
from __future__ import annotations

import logging

from fastapi import APIRouter, Request, Response

from app.api.rate_limit import limiter
from app.api.schemas import ERROR_RESPONSES, RetrievedChunk, SearchRequest, SearchResponse
from app.config import settings
from app.guardrails.input_guardrails import InputGuardrails
from app.guardrails.pii import PIIScrubber
from app.rag.query_engine import rag_query_engine

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/search", tags=["Search"], responses=ERROR_RESPONSES)


@router.post(
    "",
    response_model=SearchResponse,
    summary="Semantic chunk search",
    description=(
        "Vector similarity search across indexed document chunks, followed by "
        "reranking. Each result carries its similarity score, so callers can tell a "
        "strong match from a weak one. Results below the configured score floor are "
        "omitted rather than returned as filler."
    ),
)
@limiter.limit(settings.RATE_LIMIT_SEARCH)
async def direct_search(
    request: Request, response: Response, payload: SearchRequest
) -> SearchResponse:
    query = InputGuardrails.validate_and_sanitize(payload.query)
    chunks = await rag_query_engine.query(
        query, top_k=payload.top_k, top_n=payload.top_k, min_score=payload.min_score
    )
    if settings.PII_MASK_SOURCES:
        chunks = PIIScrubber.mask_chunks(chunks)

    return SearchResponse(
        query=payload.query,
        results_count=len(chunks),
        results=[RetrievedChunk(**{k: c.get(k) for k in RetrievedChunk.model_fields}) for c in chunks],
    )
