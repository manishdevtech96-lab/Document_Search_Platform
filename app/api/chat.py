"""Agentic RAG chat endpoints, including the OpenAI-compatible surface OpenWebUI uses."""
from __future__ import annotations

import json
import logging
import time
import uuid
from typing import AsyncIterator, List, Optional

from fastapi import APIRouter, Request, Response
from fastapi.responses import StreamingResponse

from app.api.rate_limit import limiter
from app.api.schemas import (
    ERROR_RESPONSES,
    ChatRequest,
    ChatResponse,
    OpenAIChatRequest,
    OpenAIChatResponse,
    OpenAIChoice,
    OpenAIMessage,
    OpenAIModel,
    OpenAIModelList,
    OpenAIUsage,
    RetrievedChunk,
)
from app.agents.orchestration import AgenticRAGOrchestrator
from app.config import settings
from app.guardrails.pii import PIIScrubber
from app.rag.query_engine import rag_query_engine

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Agentic RAG Chat"], responses=ERROR_RESPONSES)

AGENT_MODEL_ID = "document-search-agent"
SEARCH_MODEL_ID = "pgvector-similarity-search"
MAX_HISTORY_TURNS = 6

_orchestrator = AgenticRAGOrchestrator()


def _to_chunk_models(chunks) -> List[RetrievedChunk]:
    return [RetrievedChunk(**{k: c.get(k) for k in RetrievedChunk.model_fields}) for c in chunks]


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Ask a question over the indexed documents",
    description=(
        "Runs the Agentic RAG pipeline: input guardrails, query analysis, vector "
        "retrieval, evidence validation, grounded answer generation and output "
        "guardrails. The response reports which engine answered, the OpenTelemetry "
        "trace id (searchable in Arize Phoenix) and end-to-end latency."
    ),
)
@limiter.limit(settings.RATE_LIMIT_CHAT)
async def chat_endpoint(
    request: Request, response: Response, payload: ChatRequest
) -> ChatResponse:
    result = await _orchestrator.run_pipeline(payload.question, top_k=payload.top_k)
    return ChatResponse(
        answer=result.answer,
        sources=_to_chunk_models(result.sources),
        status=result.status,
        engine=result.engine,
        trace_id=result.trace_id,
        latency_ms=result.latency_ms,
    )


# ── OpenAI-compatible surface ──────────────────────────────────────────────
@router.get(
    "/models",
    response_model=OpenAIModelList,
    summary="List available models (OpenAI-compatible)",
    description="Model identifiers selectable from OpenWebUI or any OpenAI-compatible client.",
)
async def list_models() -> OpenAIModelList:
    created = int(time.time())
    return OpenAIModelList(
        data=[
            OpenAIModel(id=AGENT_MODEL_ID, created=created, owned_by="document-search-platform"),
            OpenAIModel(id=SEARCH_MODEL_ID, created=created, owned_by="document-search-platform"),
        ]
    )


def _extract_question(payload: OpenAIChatRequest) -> str:
    for message in reversed(payload.messages):
        if message.role == "user" and message.content.strip():
            return message.content.strip()
    return ""


def _extract_history(payload: OpenAIChatRequest) -> str:
    """Render prior turns so follow-up questions can resolve their references."""
    prior = [m for m in payload.messages if m.role in ("user", "assistant")]
    if len(prior) <= 1:
        return ""
    turns = prior[:-1][-MAX_HISTORY_TURNS:]
    return "\n".join(f"{m.role}: {m.content.strip()}" for m in turns if m.content.strip())


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data, separators=(',', ':'))}\n\n"


def _chunk_frame(completion_id: str, model: str, created: int, delta: dict, finish: Optional[str]) -> dict:
    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


@router.post(
    "/chat/completions",
    summary="Chat completions (OpenAI-compatible)",
    description=(
        "OpenAI-compatible endpoint used by OpenWebUI. Honours `stream: true` by "
        "returning Server-Sent Events (`text/event-stream`) with incremental "
        "`chat.completion.chunk` frames terminated by `data: [DONE]`. Conversation "
        "history is used to resolve follow-up questions. Selecting the "
        "`pgvector-similarity-search` model returns raw retrieval results instead of a "
        "generated answer."
    ),
    responses={
        200: {
            "description": "A completion, or an SSE stream when `stream` is true.",
            "content": {
                "application/json": {"schema": OpenAIChatResponse.model_json_schema()},
                "text/event-stream": {"schema": {"type": "string"}},
            },
        },
        **ERROR_RESPONSES,
    },
)
@limiter.limit(settings.RATE_LIMIT_CHAT)
async def openai_chat_completions(request: Request, payload: OpenAIChatRequest):
    question = _extract_question(payload) or "Summarise the indexed documents."
    history = _extract_history(payload)
    model_id = payload.model or AGENT_MODEL_ID
    completion_id = f"chatcmpl-{uuid.uuid4()}"
    created = int(time.time())

    if model_id == SEARCH_MODEL_ID:
        text = await _render_raw_search(question)
        if payload.stream:
            return StreamingResponse(
                _stream_static(completion_id, model_id, created, text),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        return _completion(completion_id, model_id, created, question, text)

    if payload.stream:
        return StreamingResponse(
            _stream_pipeline(completion_id, model_id, created, question, history),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    result = await _orchestrator.run_pipeline(question, history=history)
    return _completion(completion_id, model_id, created, question, result.answer)


async def _render_raw_search(question: str) -> str:
    chunks = await rag_query_engine.query(question, top_k=settings.SIMILARITY_TOP_K)
    if settings.PII_MASK_SOURCES:
        chunks = PIIScrubber.mask_chunks(chunks)
    if not chunks:
        return "No document chunks matched that query above the similarity threshold."
    lines = ["Retrieved chunks from PostgreSQL + PGVector:\n"]
    for i, chunk in enumerate(chunks, 1):
        lines.append(
            f"[{i}] {chunk.get('filename', 'unknown')} - p. {chunk.get('page_number', 1)} "
            f"- section: {chunk.get('section', 'n/a')} - score {float(chunk.get('score') or 0):.3f}\n"
            f"{chunk.get('content', '')}\n"
        )
    return "\n".join(lines)


def _completion(completion_id: str, model: str, created: int, question: str, text: str) -> OpenAIChatResponse:
    return OpenAIChatResponse(
        id=completion_id,
        created=created,
        model=model,
        choices=[
            OpenAIChoice(
                index=0,
                message=OpenAIMessage(role="assistant", content=text),
                finish_reason="stop",
            )
        ],
        usage=OpenAIUsage(
            prompt_tokens=len(question.split()),
            completion_tokens=len(text.split()),
            total_tokens=len(question.split()) + len(text.split()),
        ),
    )


async def _stream_static(completion_id: str, model: str, created: int, text: str) -> AsyncIterator[str]:
    yield _sse(_chunk_frame(completion_id, model, created, {"role": "assistant"}, None))
    for i in range(0, len(text), 400):
        yield _sse(_chunk_frame(completion_id, model, created, {"content": text[i : i + 400]}, None))
    yield _sse(_chunk_frame(completion_id, model, created, {}, "stop"))
    yield "data: [DONE]\n\n"


async def _stream_pipeline(
    completion_id: str, model: str, created: int, question: str, history: str
) -> AsyncIterator[str]:
    yield _sse(_chunk_frame(completion_id, model, created, {"role": "assistant"}, None))
    try:
        async for kind, value in _orchestrator.stream_pipeline(question, history=history):
            if kind == "delta" and value:
                yield _sse(_chunk_frame(completion_id, model, created, {"content": value}, None))
    except Exception as exc:
        logger.exception("Streaming completion failed")
        # Surface the failure inside the stream: a silent truncation would look like
        # a short answer rather than an error.
        message = f"\n\n[error] The answer could not be completed: {type(exc).__name__}."
        yield _sse(_chunk_frame(completion_id, model, created, {"content": message}, None))
        yield _sse(_chunk_frame(completion_id, model, created, {}, "stop"))
        yield "data: [DONE]\n\n"
        return

    yield _sse(_chunk_frame(completion_id, model, created, {}, "stop"))
    yield "data: [DONE]\n\n"
