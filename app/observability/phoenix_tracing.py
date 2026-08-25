"""Arize Phoenix / OpenTelemetry tracing.

Every inference call is a real span. Spans carry OpenInference semantic attributes
so Phoenix can populate its LLM, embedding and retrieval views (model, prompts,
token counts, retrieved documents, prompt template version) rather than showing a
single opaque node.
"""
from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Sequence

from app.config import settings
from app.observability import semconv as sc

logger = logging.getLogger(__name__)

_tracer = None
_enabled = False
_MAX_ATTR_CHARS = 8000


def setup_phoenix_tracing() -> bool:
    """Initialise the tracer provider and auto-instrumentation.

    Returns True when tracing is live. Never raises: an observability outage must
    not take the API down, but it is logged at WARNING and reported by /health.
    """
    global _tracer, _enabled

    if not settings.TRACING_ENABLED:
        logger.info("Tracing disabled by configuration.")
        _enabled = False
        return False

    try:
        from phoenix.otel import register

        tracer_provider = register(
            project_name=settings.PHOENIX_PROJECT_NAME,
            endpoint=settings.OTEL_EXPORTER_OTLP_ENDPOINT,
            batch=settings.OTEL_USE_BATCH_PROCESSOR,
            set_global_tracer_provider=True,
            auto_instrument=False,
        )
        _tracer = tracer_provider.get_tracer("document-search-platform")
        _enabled = True

        _instrument_all(tracer_provider)

        logger.info(
            "Phoenix tracing initialised (project=%s endpoint=%s batch=%s)",
            settings.PHOENIX_PROJECT_NAME,
            settings.OTEL_EXPORTER_OTLP_ENDPOINT,
            settings.OTEL_USE_BATCH_PROCESSOR,
        )
        return True
    except Exception as exc:  # pragma: no cover - depends on the environment
        logger.warning("Phoenix tracing unavailable: %s", exc)
        _tracer = None
        _enabled = False
        return False


def _instrument_all(tracer_provider) -> None:
    """Enable OpenInference auto-instrumentation for every inference path.

    LlamaIndex covers retrieval and embeddings; CrewAI covers agent and task steps;
    LiteLLM covers the model calls CrewAI makes, which is where token counts and
    prompts come from. Without the LiteLLM instrumentor the crew's LLM calls produce
    no LLM spans at all.
    """
    instrumentors = (
        ("llama_index", "openinference.instrumentation.llama_index", "LlamaIndexInstrumentor"),
        ("crewai", "openinference.instrumentation.crewai", "CrewAIInstrumentor"),
        ("litellm", "openinference.instrumentation.litellm", "LiteLLMInstrumentor"),
    )
    for label, module_path, class_name in instrumentors:
        try:
            module = __import__(module_path, fromlist=[class_name])
            getattr(module, class_name)().instrument(
                tracer_provider=tracer_provider, skip_dep_check=True
            )
            logger.info("%s auto-instrumentation enabled.", label)
        except Exception as exc:
            logger.warning("%s auto-instrumentation unavailable: %s", label, exc)


def tracing_enabled() -> bool:
    return _enabled and _tracer is not None


def shutdown_tracing() -> None:
    """Flush pending spans on shutdown so the last requests are not lost."""
    try:
        from opentelemetry import trace as _trace

        provider = _trace.get_tracer_provider()
        if hasattr(provider, "force_flush"):
            provider.force_flush()
        if hasattr(provider, "shutdown"):
            provider.shutdown()
    except Exception as exc:  # pragma: no cover
        logger.debug("Tracer shutdown note: %s", exc)


def _truncate(value: Any) -> Any:
    if isinstance(value, str) and len(value) > _MAX_ATTR_CHARS:
        return value[:_MAX_ATTR_CHARS] + f"... [truncated {len(value) - _MAX_ATTR_CHARS} chars]"
    return value


class _NullSpan:
    """No-op span so call sites never need to branch on whether tracing is on."""

    def set_attribute(self, *_args, **_kwargs) -> None:
        return None

    def set_attributes(self, *_args, **_kwargs) -> None:
        return None

    def record_exception(self, *_args, **_kwargs) -> None:
        return None

    def set_status(self, *_args, **_kwargs) -> None:
        return None

    def add_event(self, *_args, **_kwargs) -> None:
        return None

    def get_span_context(self):
        return None


@contextmanager
def span(
    name: str,
    kind: str = sc.SpanKind.CHAIN,
    *,
    input_value: Optional[str] = None,
    attributes: Optional[Dict[str, Any]] = None,
) -> Iterator[Any]:
    """Start a child span that records exceptions and sets an error status.

    Yields a no-op object when tracing is disabled so callers stay branch-free.
    """
    if not tracing_enabled():
        yield _NullSpan()
        return

    with _tracer.start_as_current_span(name) as otel_span:
        try:
            otel_span.set_attribute(sc.SPAN_KIND, kind)
            if input_value is not None:
                otel_span.set_attribute(sc.INPUT_VALUE, _truncate(str(input_value)))
            for key, value in (attributes or {}).items():
                if value is not None:
                    otel_span.set_attribute(key, _truncate(value))
            yield otel_span
        except Exception as exc:
            _mark_error(otel_span, exc)
            raise


def _mark_error(otel_span: Any, exc: BaseException) -> None:
    try:
        from opentelemetry.trace import Status, StatusCode

        otel_span.record_exception(exc)
        otel_span.set_status(Status(StatusCode.ERROR, str(exc)))
    except Exception:  # pragma: no cover
        pass


def set_output(otel_span: Any, value: Any) -> None:
    if otel_span is not None:
        otel_span.set_attribute(sc.OUTPUT_VALUE, _truncate(str(value)))


def set_prompt_template(otel_span: Any, prompt: Any, variables: Optional[Dict[str, Any]] = None) -> None:
    """Record which externalised prompt (and version) produced this call."""
    if otel_span is None or prompt is None:
        return
    otel_span.set_attribute(sc.LLM_PROMPT_TEMPLATE, _truncate(getattr(prompt, "system_prompt", "") or ""))
    otel_span.set_attribute(sc.LLM_PROMPT_TEMPLATE_VERSION, str(getattr(prompt, "version", "")))
    if variables:
        otel_span.set_attribute(
            sc.LLM_PROMPT_TEMPLATE_VARIABLES, _truncate(json.dumps(variables, default=str))
        )


def set_llm_attributes(
    otel_span: Any,
    *,
    model: str,
    system_prompt: Optional[str],
    user_prompt: str,
    completion: Optional[str] = None,
    prompt_tokens: Optional[int] = None,
    completion_tokens: Optional[int] = None,
    invocation_parameters: Optional[Dict[str, Any]] = None,
) -> None:
    if otel_span is None:
        return
    otel_span.set_attribute(sc.LLM_MODEL_NAME, model)
    otel_span.set_attribute(sc.LLM_PROVIDER, "ollama")
    otel_span.set_attribute(sc.LLM_SYSTEM, "ollama")
    if invocation_parameters:
        otel_span.set_attribute(
            sc.LLM_INVOCATION_PARAMETERS, json.dumps(invocation_parameters, default=str)
        )

    index = 0
    if system_prompt:
        otel_span.set_attribute(sc.llm_input_message(index, "role"), "system")
        otel_span.set_attribute(sc.llm_input_message(index, "content"), _truncate(system_prompt))
        index += 1
    otel_span.set_attribute(sc.llm_input_message(index, "role"), "user")
    otel_span.set_attribute(sc.llm_input_message(index, "content"), _truncate(user_prompt))

    if completion is not None:
        otel_span.set_attribute(sc.llm_output_message(0, "role"), "assistant")
        otel_span.set_attribute(sc.llm_output_message(0, "content"), _truncate(completion))
        otel_span.set_attribute(sc.OUTPUT_VALUE, _truncate(completion))

    if prompt_tokens is not None:
        otel_span.set_attribute(sc.LLM_TOKEN_COUNT_PROMPT, prompt_tokens)
    if completion_tokens is not None:
        otel_span.set_attribute(sc.LLM_TOKEN_COUNT_COMPLETION, completion_tokens)
    if prompt_tokens is not None and completion_tokens is not None:
        otel_span.set_attribute(sc.LLM_TOKEN_COUNT_TOTAL, prompt_tokens + completion_tokens)


def set_embedding_attributes(
    otel_span: Any, *, model: str, texts: Sequence[str], dimensions: Optional[int] = None
) -> None:
    if otel_span is None:
        return
    otel_span.set_attribute(sc.EMBEDDING_MODEL_NAME, model)
    for i, text in enumerate(texts[:10]):
        otel_span.set_attribute(sc.embedding_field(i, "text"), _truncate(text))
    if dimensions is not None:
        otel_span.set_attribute("embedding.dimensions", dimensions)
    otel_span.set_attribute("embedding.count", len(texts))


def set_retrieval_documents(otel_span: Any, documents: List[Dict[str, Any]]) -> None:
    """Populate Phoenix's retrieved-documents view."""
    if otel_span is None:
        return
    for i, doc in enumerate(documents[:20]):
        otel_span.set_attribute(sc.retrieval_document(i, "id"), str(doc.get("node_id", i)))
        otel_span.set_attribute(sc.retrieval_document(i, "content"), _truncate(doc.get("content", "")))
        if doc.get("score") is not None:
            otel_span.set_attribute(sc.retrieval_document(i, "score"), float(doc["score"]))
        meta = {
            k: doc.get(k)
            for k in ("document_id", "filename", "page_number", "section")
            if doc.get(k) is not None
        }
        if meta:
            otel_span.set_attribute(
                sc.retrieval_document(i, "metadata"), json.dumps(meta, default=str)
            )
    otel_span.set_attribute("retrieval.document_count", len(documents))


def current_trace_id() -> str:
    """Hex OTel trace id of the active span, directly searchable in Phoenix.

    Returns an empty string when there is no recording span, so callers can tell the
    difference between a real trace id and a placeholder.
    """
    try:
        from opentelemetry import trace as _trace

        ctx = _trace.get_current_span().get_span_context()
        if ctx and ctx.is_valid:
            return format(ctx.trace_id, "032x")
    except Exception:  # pragma: no cover
        pass
    return ""
