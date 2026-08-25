"""FastAPI application entry point."""
from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from starlette.responses import JSONResponse

from app.api import api_router, public_router
from app.api.errors import register_exception_handlers
from app.api.rate_limit import limiter
from app.config import settings
from app.database.db import dispose_db, init_db
from app.observability.phoenix_tracing import setup_phoenix_tracing, shutdown_tracing
from app.startup import validate_models, validate_prompts, validate_settings

logging.basicConfig(
    level=settings.LOG_LEVEL.upper(),
    format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

DESCRIPTION = """
Agentic RAG platform for searching and answering questions over your document corpus.

**Pipeline** - Docling parsing, structure-aware chunking, Ollama embeddings, PostgreSQL +
PGVector storage through LlamaIndex, and a CrewAI crew of four agents (query analysis,
retrieval, evidence validation, grounded answering) wrapped in input and output guardrails.

**Observability** - every inference call is an OpenTelemetry span with OpenInference
attributes, exported to Arize Phoenix. The `trace_id` in each chat response is the real
OTel trace id and can be searched directly in the Phoenix UI.

**Authentication** - send your key in the `X-API-Key` header. `/api/v1/health` is open so
orchestrators can probe it.
"""

TAGS_METADATA = [
    {"name": "Health", "description": "Liveness and dependency status."},
    {"name": "Ingestion", "description": "Add documents to the knowledge base."},
    {"name": "Documents", "description": "Inspect and remove indexed documents."},
    {"name": "Search", "description": "Direct semantic search over document chunks."},
    {
        "name": "Agentic RAG Chat",
        "description": "Grounded question answering, including the OpenAI-compatible surface for OpenWebUI.",
    },
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting %s v%s (%s)", settings.APP_NAME, settings.APP_VERSION, settings.ENVIRONMENT)
    validate_settings()
    validate_prompts()
    setup_phoenix_tracing()
    await init_db()
    await validate_models()
    logger.info("Startup complete. Agent engine: %s", settings.AGENT_ENGINE)
    try:
        yield
    finally:
        logger.info("Shutting down.")
        shutdown_tracing()
        await dispose_db()


app = FastAPI(
    title=settings.APP_NAME,
    description=DESCRIPTION,
    version=settings.APP_VERSION,
    openapi_tags=TAGS_METADATA,
    lifespan=lifespan,
    contact={"name": "Document Search Platform"},
    license_info={"name": "MIT"},
)

app.state.limiter = limiter
app.add_middleware(SlowAPIMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=settings.CORS_ALLOW_CREDENTIALS,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-API-Key"],
)


@app.middleware("http")
async def request_context(request: Request, call_next):
    """Attach a request id and record server-side latency."""
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = request_id
    started = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Response-Time-ms"] = str(elapsed_ms)
    logger.info(
        "%s %s -> %s (%dms) [request_id=%s]",
        request.method, request.url.path, response.status_code, elapsed_ms, request_id,
    )
    return response


@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    return JSONResponse(
        status_code=429,
        content={
            "detail": f"Rate limit exceeded: {exc.detail}",
            "code": "rate_limit_exceeded",
            "request_id": getattr(request.state, "request_id", None),
        },
    )


register_exception_handlers(app)

app.include_router(public_router)
app.include_router(api_router)
# OpenWebUI points at <base>/v1 and expects the OpenAI routes directly beneath it.
from app.api.chat import router as _chat_router  # noqa: E402
from app.api.deps import require_api_key  # noqa: E402
from fastapi import Depends  # noqa: E402

app.include_router(_chat_router, prefix="/v1", dependencies=[Depends(require_api_key)])


@app.get("/", tags=["Health"], summary="Service banner")
async def root() -> dict:
    return {
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs": "/docs",
        "openapi": "/openapi.json",
        "health": "/api/v1/health",
        "chat_ui": "OpenWebUI, configured against this service's /v1 endpoint",
    }
