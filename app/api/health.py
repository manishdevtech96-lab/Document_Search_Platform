"""Liveness and dependency health."""
from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.schemas import ComponentHealth, HealthResponse
from app.config import settings
from app.database.db import get_db
from app.llm.ollama_client import ollama_client
from app.observability.phoenix_tracing import tracing_enabled

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service and dependency health",
    description=(
        "Reports the status of every dependency the platform needs: PostgreSQL, the "
        "Ollama chat and embedding models, and the tracing exporter. Returns 503 when "
        "any required dependency is unavailable, so orchestrators do not route traffic "
        "to an instance that cannot answer."
    ),
)
async def health_check(response: Response, db: AsyncSession = Depends(get_db)) -> HealthResponse:
    components: dict[str, ComponentHealth] = {}

    try:
        await db.execute(text("SELECT 1"))
        components["database"] = ComponentHealth(status="healthy")
    except Exception as exc:
        components["database"] = ComponentHealth(status="unhealthy", detail=str(exc)[:200])

    availability = await ollama_client.check_models()
    if not availability.reachable:
        detail = availability.error or "unreachable"
        components["ollama_llm"] = ComponentHealth(status="unhealthy", detail=detail[:200])
        components["ollama_embeddings"] = ComponentHealth(status="unhealthy", detail=detail[:200])
    else:
        components["ollama_llm"] = ComponentHealth(
            status="healthy" if settings.OLLAMA_LLM_MODEL not in availability.missing else "unhealthy",
            detail=f"model '{settings.OLLAMA_LLM_MODEL}'"
            + ("" if settings.OLLAMA_LLM_MODEL not in availability.missing else " is not pulled"),
        )
        components["ollama_embeddings"] = ComponentHealth(
            status="healthy" if settings.OLLAMA_EMBED_MODEL not in availability.missing else "unhealthy",
            detail=f"model '{settings.OLLAMA_EMBED_MODEL}'"
            + ("" if settings.OLLAMA_EMBED_MODEL not in availability.missing else " is not pulled"),
        )

    components["tracing"] = ComponentHealth(
        status="healthy" if tracing_enabled() else ("disabled" if not settings.TRACING_ENABLED else "unhealthy"),
        detail=settings.PHOENIX_PROJECT_NAME if tracing_enabled() else None,
    )

    required_unhealthy = any(
        components[name].status == "unhealthy"
        for name in ("database", "ollama_llm", "ollama_embeddings")
    )
    if required_unhealthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return HealthResponse(
        status="degraded" if required_unhealthy else "ok",
        service=settings.APP_NAME,
        version=settings.APP_VERSION,
        environment=settings.ENVIRONMENT,
        components=components,
    )


@router.get(
    "/health/live",
    summary="Liveness probe",
    description="Always 200 while the process is running. Does not touch dependencies.",
)
async def liveness() -> dict:
    return {"status": "alive"}
