"""CrewAI multi-agent implementation of the Agentic RAG pipeline.

Four agents run sequentially, each built entirely from its externalised prompt file:

  Query Analysis Agent  -> rewrites the question into a retrieval query
  Retrieval Agent       -> calls the document_vector_search tool (its only capability)
  Validation Agent      -> judges whether the evidence supports an answer
  Answer Agent          -> writes the grounded, cited answer

Nothing here hardcodes prompt text: ``role``, ``goal``, ``backstory``,
``task_description`` and ``expected_output`` all come from ``prompts/*.yaml``.
"""
from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from opentelemetry import context as otel_context

from app.config import settings
from app.agents.tools import SearchCollector, build_vector_search_tool
from app.exceptions import UpstreamUnavailableError
from app.observability import semconv as sc
from app.observability.phoenix_tracing import set_output, span
from app.prompts import get_prompt

logger = logging.getLogger(__name__)

AGENT_KEYS = ("query_agent", "retrieval_agent", "validation_agent", "answer_agent")


@dataclass
class CrewRunResult:
    answer: str
    sources: List[Dict[str, Any]] = field(default_factory=list)
    validation_verdict: str = "UNKNOWN"
    prompt_versions: Dict[str, str] = field(default_factory=dict)
    tool_calls: int = 0


def _build_llm():
    """CrewAI LLM bound to the configured Ollama deployment.

    Two details matter and both were found the hard way:

    * The model id keeps the ``ollama/`` prefix and ``provider`` is left unset. That
      routes CrewAI through LiteLLM's Ollama provider. Passing ``provider="ollama"``
      instead switches CrewAI to an OpenAI-compatible client that posts to
      ``{base_url}/chat/completions``, which Ollama does not serve at that path, so
      every call retries and eventually times out.
    * Native function calling is disabled (see below), because that path builds its
      own OpenAI client regardless of the provider.
    """
    from crewai import LLM

    llm = LLM(
        model=f"ollama/{settings.OLLAMA_LLM_MODEL}",
        base_url=settings.OLLAMA_BASE_URL,
        timeout=settings.OLLAMA_REQUEST_TIMEOUT,
        temperature=0.1,
    )

    if not settings.CREW_NATIVE_TOOL_CALLING:
        # CrewAI picks its native function-calling path from this predicate, and that
        # path ignores the Ollama configuration above. Small local models are also
        # markedly more reliable with CrewAI's text-based tool protocol.
        object.__setattr__(llm, "supports_function_calling", lambda: False)

    return llm


def _agent_from_prompt(key: str, llm, tools: Optional[List[Any]] = None):
    from crewai import Agent

    prompt = get_prompt(key)
    return Agent(
        role=prompt.role,
        goal=prompt.goal,
        backstory=prompt.backstory,
        tools=tools or [],
        llm=llm,
        allow_delegation=prompt.allow_delegation,
        max_iter=min(prompt.max_iter, settings.CREW_MAX_ITER),
        verbose=False,
        cache=False,
    )


def _task_from_prompt(key: str, agent, variables: Dict[str, Any], context: Optional[List[Any]] = None):
    from crewai import Task

    prompt = get_prompt(key)
    return Task(
        description=prompt.render_task(**variables),
        expected_output=prompt.expected_output,
        agent=agent,
        context=context or [],
    )


def _extract_verdict(text: str) -> str:
    if not text:
        return "UNKNOWN"
    head = text.strip().upper()
    if re.search(r"\bINSUFFICIENT\b", head[:200]):
        return "INSUFFICIENT"
    if re.search(r"\bSUFFICIENT\b", head[:200]):
        return "SUFFICIENT"
    return "UNKNOWN"


class CrewAIRAGEngine:
    """Runs the crew for one question."""

    name = "crewai"

    def __init__(self) -> None:
        self._llm = None

    def _llm_instance(self):
        if self._llm is None:
            self._llm = _build_llm()
        return self._llm

    async def run(self, question: str, top_k: Optional[int] = None) -> CrewRunResult:
        collector = SearchCollector()
        parent_context = otel_context.get_current()

        def _kickoff() -> Dict[str, str]:
            # CrewAI is synchronous; run it off the event loop and carry the trace
            # context across so agent spans nest under the request span.
            token = otel_context.attach(parent_context)
            try:
                return self._run_crew(question, collector, top_k)
            finally:
                otel_context.detach(token)

        with span("crew.kickoff", sc.SpanKind.AGENT, input_value=question) as crew_span:
            crew_span.set_attribute("crew.process", "sequential")
            crew_span.set_attribute("crew.agents", ",".join(AGENT_KEYS))
            try:
                outputs = await asyncio.to_thread(_kickoff)
            except UpstreamUnavailableError:
                raise
            except Exception as exc:
                logger.exception("CrewAI execution failed")
                raise UpstreamUnavailableError(f"Multi-agent execution failed: {exc}") from exc

            verdict = _extract_verdict(outputs.get("validation", ""))
            sources = collector.best(settings.RERANK_TOP_N)
            answer = (outputs.get("answer") or "").strip()

            crew_span.set_attribute("crew.validation_verdict", verdict)
            crew_span.set_attribute("crew.tool_calls", collector.calls)
            crew_span.set_attribute("crew.sources", len(sources))
            set_output(crew_span, answer)

            return CrewRunResult(
                answer=answer,
                sources=sources,
                validation_verdict=verdict,
                prompt_versions={k: get_prompt(k).label for k in AGENT_KEYS},
                tool_calls=collector.calls,
            )

    # ── synchronous body, executed on a worker thread ──────────────────────
    def _run_crew(
        self, question: str, collector: SearchCollector, top_k: Optional[int]
    ) -> Dict[str, str]:
        from crewai import Crew, Process

        llm = self._llm_instance()
        search_tool = build_vector_search_tool(collector, agent_name=get_prompt("retrieval_agent").name)

        query_agent = _agent_from_prompt("query_agent", llm)
        retrieval_agent = _agent_from_prompt("retrieval_agent", llm, tools=[search_tool])
        validation_agent = _agent_from_prompt("validation_agent", llm)
        answer_agent = _agent_from_prompt("answer_agent", llm)

        variables = {
            "question": question,
            "search_query": question,
            "context": "(use the retrieval results from the previous task)",
            "top_k": top_k or settings.SIMILARITY_TOP_K,
        }

        query_task = _task_from_prompt("query_agent", query_agent, variables)
        retrieval_task = _task_from_prompt(
            "retrieval_agent", retrieval_agent, variables, context=[query_task]
        )
        validation_task = _task_from_prompt(
            "validation_agent", validation_agent, variables, context=[query_task, retrieval_task]
        )
        answer_task = _task_from_prompt(
            "answer_agent",
            answer_agent,
            variables,
            context=[query_task, retrieval_task, validation_task],
        )

        crew = Crew(
            agents=[query_agent, retrieval_agent, validation_agent, answer_agent],
            tasks=[query_task, retrieval_task, validation_task, answer_task],
            process=Process.sequential,
            verbose=False,
            memory=False,
        )
        crew.kickoff()

        def _output(task) -> str:
            out = getattr(task, "output", None)
            return (getattr(out, "raw", None) or str(out or "")).strip()

        return {
            "query": _output(query_task),
            "retrieval": _output(retrieval_task),
            "validation": _output(validation_task),
            "answer": _output(answer_task),
        }


crew_engine = CrewAIRAGEngine()
