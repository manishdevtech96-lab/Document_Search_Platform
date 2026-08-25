"""Agentic RAG orchestration.

Applies input guardrails, runs the selected engine under a timeout, applies output
guardrails, and reports which engine actually produced the answer. If the CrewAI
crew fails and fallback is enabled, the deterministic chain runs instead and the
response says so - the degradation is visible to the caller and on the span.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.agents.answer_agent import AnswerAgent
from app.agents.query_agent import QueryAnalysisAgent
from app.agents.retrieval_agent import RetrievalAgent
from app.agents.validation_agent import ValidationAgent
from app.config import settings
from app.guardrails.input_guardrails import InputGuardrails
from app.guardrails.output_guardrails import INSUFFICIENT_EVIDENCE, OutputGuardrails
from app.harness.orchestrator import AIHarnessOrchestrator
from app.harness.timeout import StepTimeoutError, TimeoutController
from app.observability import semconv as sc
from app.observability.phoenix_tracing import current_trace_id, set_output, span
from app.prompts import get_prompt

logger = logging.getLogger(__name__)

STATUS_SUCCESS = "SUCCESS"
STATUS_INSUFFICIENT = "INSUFFICIENT_EVIDENCE"


@dataclass
class PipelineResult:
    answer: str
    sources: List[Dict[str, Any]] = field(default_factory=list)
    status: str = STATUS_SUCCESS
    engine: str = "deterministic"
    trace_id: str = ""
    latency_ms: int = 0
    degraded: bool = False
    detail: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "answer": self.answer,
            "sources": self.sources,
            "status": self.status,
            "engine": self.engine,
            "trace_id": self.trace_id,
            "latency_ms": self.latency_ms,
            "degraded": self.degraded,
            "detail": self.detail,
        }


class DeterministicRAGEngine:
    """Prompt-driven, non-agentic chain: rewrite -> retrieve -> gate -> answer."""

    name = "deterministic"

    def __init__(self) -> None:
        self.query_agent = QueryAnalysisAgent()
        self.retrieval_agent = RetrievalAgent()
        self.validation_agent = ValidationAgent()
        self.answer_agent = AnswerAgent()
        self.harness = AIHarnessOrchestrator()

    async def run(
        self, question: str, top_k: Optional[int] = None, history: str = ""
    ) -> Dict[str, Any]:
        search_query = await self.harness.run_step(
            "agent.query_analysis",
            lambda: self.query_agent.analyze_and_rewrite(question, history=history),
            timeout=settings.STEP_TIMEOUT_LLM,
            span_kind=sc.SpanKind.AGENT,
            input_value=question,
        )

        chunks = await self.harness.run_step(
            "agent.retrieval",
            lambda: self.retrieval_agent.fetch_context(search_query, top_k=top_k),
            timeout=settings.STEP_TIMEOUT_RETRIEVAL,
            span_kind=sc.SpanKind.AGENT,
            input_value=search_query,
            record_output=False,
        )

        validation = await self.harness.run_step(
            "agent.validation",
            lambda: self.validation_agent.validate_evidence(search_query, chunks),
            timeout=30.0,
            span_kind=sc.SpanKind.AGENT,
            record_output=False,
        )

        if not validation.is_valid:
            return {
                "answer": INSUFFICIENT_EVIDENCE,
                "sources": [],
                "status": STATUS_INSUFFICIENT,
                "detail": {"validation": validation.reason, "search_query": search_query},
            }

        answer = await self.harness.run_step(
            "agent.answer",
            lambda: self.answer_agent.generate_answer(search_query or question, validation.chunks),
            timeout=settings.STEP_TIMEOUT_LLM,
            span_kind=sc.SpanKind.AGENT,
        )

        return {
            "answer": answer,
            "sources": validation.chunks,
            "status": STATUS_SUCCESS,
            "detail": {
                "validation": validation.reason,
                "search_query": search_query,
                "top_score": validation.top_score,
                "prompt_versions": {
                    "query_agent": get_prompt("query_agent").label,
                    "answer_agent": get_prompt("answer_agent").label,
                },
            },
        }


class AgenticRAGOrchestrator:
    """Entry point used by the REST API and the MCP adapter."""

    def __init__(self, engine: Optional[str] = None) -> None:
        self.engine_name = (engine or settings.AGENT_ENGINE).lower()
        self.deterministic = DeterministicRAGEngine()

    async def run_pipeline(
        self, user_question: str, top_k: Optional[int] = None, history: str = ""
    ) -> PipelineResult:
        started = time.perf_counter()

        with span(
            "agentic_rag.pipeline", sc.SpanKind.CHAIN, input_value=user_question
        ) as pipeline_span:
            trace_id = current_trace_id()
            pipeline_span.set_attribute("pipeline.requested_engine", self.engine_name)

            check = InputGuardrails.inspect(user_question)
            question = check.text
            if not question:
                guarded = OutputGuardrails.apply(INSUFFICIENT_EVIDENCE, [])
                return PipelineResult(
                    answer=guarded.answer,
                    status=STATUS_INSUFFICIENT,
                    engine=self.engine_name,
                    trace_id=trace_id,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    detail={"reason": "Empty question after input guardrails."},
                )

            raw, engine_used, degraded, degrade_reason = await self._dispatch(
                question, top_k, history
            )

            guarded = OutputGuardrails.apply(raw.get("answer", ""), raw.get("sources") or [])
            status = raw.get("status", STATUS_SUCCESS)
            if guarded.ungrounded:
                status = STATUS_INSUFFICIENT

            detail = dict(raw.get("detail") or {})
            detail.update(
                {
                    "input_truncated": check.truncated,
                    "injection_patterns_removed": len(check.injection_patterns),
                    "pii_masked_in_answer": guarded.pii_masked,
                }
            )
            if degrade_reason:
                detail["degraded_reason"] = degrade_reason

            latency_ms = int((time.perf_counter() - started) * 1000)
            pipeline_span.set_attribute("pipeline.engine", engine_used)
            pipeline_span.set_attribute("pipeline.status", status)
            pipeline_span.set_attribute("pipeline.degraded", degraded)
            pipeline_span.set_attribute("pipeline.source_count", len(guarded.sources))
            pipeline_span.set_attribute("pipeline.latency_ms", latency_ms)
            set_output(pipeline_span, guarded.answer)

            return PipelineResult(
                answer=guarded.answer,
                sources=guarded.sources,
                status=status,
                engine=engine_used,
                trace_id=trace_id,
                latency_ms=latency_ms,
                degraded=degraded,
                detail=detail,
            )

    async def _dispatch(self, question: str, top_k: Optional[int], history: str = ""):
        if self.engine_name != "crewai":
            result = await self._run_deterministic(question, top_k, history)
            return result, "deterministic", False, None

        try:
            from app.agents.crew import crew_engine

            crew_result = await TimeoutController.run_with_timeout(
                lambda: crew_engine.run(question, top_k=top_k),
                timeout_seconds=settings.CREW_TIMEOUT_SECONDS,
                label="crew.kickoff",
            )
            # The critic's verdict is advisory, not authoritative. On a small local
            # model it produces false INSUFFICIENT verdicts even when retrieval found
            # good evidence and the answer agent wrote a grounded answer. The
            # authoritative signals are: did retrieval clear the similarity gate, and
            # did the answer agent actually answer? The verdict is still recorded on
            # the span and in `detail` so the disagreement is visible.
            refused = (
                not crew_result.sources
                or not crew_result.answer
                or INSUFFICIENT_EVIDENCE.lower()[:40] in crew_result.answer.lower()
            )
            status = STATUS_INSUFFICIENT if refused else STATUS_SUCCESS
            return (
                {
                    "answer": crew_result.answer,
                    "sources": crew_result.sources,
                    "status": status,
                    "detail": {
                        "validation_verdict": crew_result.validation_verdict,
                        "tool_calls": crew_result.tool_calls,
                        "prompt_versions": crew_result.prompt_versions,
                    },
                },
                "crewai",
                False,
                None,
            )
        except (StepTimeoutError, Exception) as exc:
            if not settings.CREW_FALLBACK_TO_DETERMINISTIC:
                raise
            reason = f"{type(exc).__name__}: {exc}"
            logger.warning("CrewAI engine failed (%s); falling back to the deterministic chain.", reason)
            result = await self._run_deterministic(question, top_k, history)
            return result, "deterministic", True, reason

    async def _run_deterministic(
        self, question: str, top_k: Optional[int], history: str = ""
    ) -> Dict[str, Any]:
        return await TimeoutController.run_with_timeout(
            lambda: self.deterministic.run(question, top_k=top_k, history=history),
            timeout_seconds=settings.PIPELINE_TIMEOUT_SECONDS,
            label="deterministic.pipeline",
        )

    async def stream_pipeline(
        self, user_question: str, top_k: Optional[int] = None, history: str = ""
    ):
        """Yield ``("delta", text)`` chunks then ``("done", PipelineResult)``.

        Streaming always uses the deterministic engine: retrieval and evidence gating
        complete first, then the answer is streamed token by token from Ollama. The
        CrewAI crew produces its output in discrete task steps and cannot be streamed
        token-wise, so a streaming request that asked for the crew is answered by the
        deterministic chain and the final result reports ``engine="deterministic"``.
        """
        from app.agents.tools import format_context
        from app.guardrails.pii import StreamingPIIMasker
        from app.llm.ollama_client import ollama_client

        started = time.perf_counter()

        with span(
            "agentic_rag.pipeline.stream", sc.SpanKind.CHAIN, input_value=user_question
        ) as pipeline_span:
            trace_id = current_trace_id()
            pipeline_span.set_attribute("pipeline.engine", "deterministic")
            pipeline_span.set_attribute("pipeline.streaming", True)

            check = InputGuardrails.inspect(user_question)
            question = check.text

            engine = self.deterministic
            search_query = await engine.query_agent.analyze_and_rewrite(question, history=history)
            chunks = await engine.retrieval_agent.fetch_context(search_query, top_k=top_k)
            validation = await engine.validation_agent.validate_evidence(search_query, chunks)

            if not validation.is_valid:
                guarded = OutputGuardrails.apply(INSUFFICIENT_EVIDENCE, [])
                yield "delta", guarded.answer
                latency_ms = int((time.perf_counter() - started) * 1000)
                pipeline_span.set_attribute("pipeline.status", STATUS_INSUFFICIENT)
                yield "done", PipelineResult(
                    answer=guarded.answer,
                    sources=[],
                    status=STATUS_INSUFFICIENT,
                    engine="deterministic",
                    trace_id=trace_id,
                    latency_ms=latency_ms,
                    detail={"validation": validation.reason, "search_query": search_query},
                )
                return

            prompt = get_prompt("answer_agent")
            context = format_context(validation.chunks)
            variables = {"question": search_query or question, "context": context}

            masker = StreamingPIIMasker()
            collected: List[str] = []

            with span("agent.answer.stream", sc.SpanKind.LLM, input_value=question) as llm_span:
                llm_span.set_attribute(sc.LLM_MODEL_NAME, ollama_client.model)
                llm_span.set_attribute(sc.LLM_PROVIDER, "ollama")
                async for piece in ollama_client.stream_generate(
                    prompt=prompt.render_task(**variables),
                    system_prompt=prompt.render_system(**variables),
                ):
                    collected.append(piece)
                    emitted = masker.feed(piece)
                    if emitted:
                        yield "delta", emitted
                tail = masker.flush()
                if tail:
                    yield "delta", tail
                set_output(llm_span, "".join(collected))

            raw_answer = "".join(collected)
            guarded = OutputGuardrails.apply(raw_answer, validation.chunks)
            latency_ms = int((time.perf_counter() - started) * 1000)

            pipeline_span.set_attribute("pipeline.status", STATUS_SUCCESS)
            pipeline_span.set_attribute("pipeline.source_count", len(guarded.sources))
            pipeline_span.set_attribute("pipeline.latency_ms", latency_ms)
            set_output(pipeline_span, guarded.answer)

            yield "done", PipelineResult(
                answer=guarded.answer,
                sources=guarded.sources,
                status=STATUS_SUCCESS,
                engine="deterministic",
                trace_id=trace_id,
                latency_ms=latency_ms,
                detail={
                    "validation": validation.reason,
                    "search_query": search_query,
                    "prompt_versions": {"answer_agent": prompt.label},
                },
            )
