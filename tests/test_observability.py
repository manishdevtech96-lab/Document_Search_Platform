"""Tracing helpers.

The previous implementation emitted one span per request and called six log lines
'traces'. These tests assert the shape of what is now recorded.
"""
from __future__ import annotations

import inspect

from app.observability import semconv as sc
from app.observability.phoenix_tracing import current_trace_id, span, tracing_enabled


def test_span_is_a_noop_when_tracing_is_off():
    """Call sites must never need to branch on whether tracing is configured."""
    with span("test.step", sc.SpanKind.CHAIN, input_value="hello") as s:
        s.set_attribute("anything", 1)
        s.set_attributes({"more": 2})
        s.record_exception(ValueError("x"))
    assert True


def test_current_trace_id_returns_empty_when_no_span():
    if not tracing_enabled():
        assert current_trace_id() == ""


def test_span_kinds_cover_every_inference_type():
    for kind in ("LLM", "EMBEDDING", "RETRIEVER", "TOOL", "AGENT", "CHAIN", "GUARDRAIL"):
        assert hasattr(sc.SpanKind, kind)


def test_openinference_attribute_names_are_the_documented_ones():
    assert sc.SPAN_KIND == "openinference.span.kind"
    assert sc.LLM_MODEL_NAME == "llm.model_name"
    assert sc.LLM_TOKEN_COUNT_PROMPT == "llm.token_count.prompt"
    assert sc.EMBEDDING_MODEL_NAME == "embedding.model_name"
    assert sc.retrieval_document(0, "content") == "retrieval.documents.0.document.content"
    assert sc.LLM_PROMPT_TEMPLATE_VERSION == "llm.prompt_template.version"


def test_inference_call_sites_are_instrumented():
    """Every place that calls a model must open a span."""
    import importlib

    # app.llm re-exports the client *instance* under the same name as the module,
    # so `import app.llm.ollama_client as m` binds the instance. Resolve the module.
    client_module = importlib.import_module("app.llm.ollama_client")
    source = inspect.getsource(client_module)
    assert 'span("ollama.generate"' in source or "span_name" in source
    assert 'span("ollama.embed"' in source


def test_trace_id_returned_to_callers_is_the_otel_one():
    """The API used to return a random uuid4 that appeared nowhere in Phoenix."""
    from app.agents import orchestration

    source = inspect.getsource(orchestration)
    assert "current_trace_id()" in source
    assert "uuid4" not in source
