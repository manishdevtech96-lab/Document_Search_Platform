"""Tools exposed to the CrewAI agents.

Every tool is wrapped by the execution policy, so an agent can only call a tool its
role is allow-listed for. Tools run on CrewAI's worker thread and therefore use
LlamaIndex's synchronous retrieval path.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Type

from pydantic import BaseModel, Field

from app.harness.policies import ExecutionPolicy
from app.observability import semconv as sc
from app.observability.phoenix_tracing import set_retrieval_documents, span

logger = logging.getLogger(__name__)

TOOL_NAME = "document_vector_search"


class VectorSearchInput(BaseModel):
    query: str = Field(..., description="The search query to run against the document knowledge base.")
    top_k: int = Field(5, ge=1, le=20, description="How many chunks to return.")


class SearchCollector:
    """Captures what the tool retrieved so the API can return real source records.

    The agent's prose summary is not trustworthy as provenance; these are the actual
    chunks the vector store returned.
    """

    def __init__(self) -> None:
        self.chunks: List[Dict[str, Any]] = []
        self.calls: int = 0

    def record(self, chunks: List[Dict[str, Any]]) -> None:
        self.calls += 1
        seen = {c["node_id"] for c in self.chunks}
        for chunk in chunks:
            if chunk["node_id"] not in seen:
                self.chunks.append(chunk)
                seen.add(chunk["node_id"])

    def best(self, limit: int) -> List[Dict[str, Any]]:
        return sorted(self.chunks, key=lambda c: c.get("score", 0.0), reverse=True)[:limit]


def build_vector_search_tool(collector: SearchCollector, agent_name: str = "Retrieval Agent"):
    """Create a fresh CrewAI tool bound to one request's collector."""
    from crewai.tools import BaseTool

    class DocumentVectorSearchTool(BaseTool):
        name: str = TOOL_NAME
        description: str = (
            "Search the indexed document knowledge base using semantic vector similarity. "
            "Input is a natural-language query. Returns the most similar document chunks "
            "with their filename, page number and similarity score. "
            "This is the only way to read the corpus."
        )
        args_schema: Type[BaseModel] = VectorSearchInput

        def _run(self, query: str, top_k: int = 5) -> str:
            ExecutionPolicy.enforce(agent_name, TOOL_NAME)

            from app.rag.retriever import retrieve_sync

            with span(f"tool.{TOOL_NAME}", sc.SpanKind.TOOL, input_value=query) as tool_span:
                tool_span.set_attribute(sc.TOOL_NAME, TOOL_NAME)
                tool_span.set_attribute("tool.top_k", top_k)
                try:
                    chunks = retrieve_sync(query, top_k=top_k)
                except Exception as exc:
                    logger.exception("Vector search tool failed")
                    tool_span.set_attribute("tool.error", str(exc))
                    return json.dumps({"error": str(exc), "results": []})

                collector.record(chunks)
                set_retrieval_documents(tool_span, chunks)

                if not chunks:
                    return "No matching content was found in the knowledge base for that query."

                payload = [
                    {
                        "filename": c.get("filename"),
                        "page": c.get("page_number"),
                        "section": c.get("section"),
                        "score": round(float(c.get("score") or 0.0), 4),
                        "content": c.get("content", ""),
                    }
                    for c in chunks
                ]
                return json.dumps(payload, indent=2, default=str)

    return DocumentVectorSearchTool()


def format_context(chunks: List[Dict[str, Any]], max_chars: Optional[int] = None) -> str:
    """Render retrieved chunks as the citation-ready context block used in prompts."""
    if not chunks:
        return "(no document evidence retrieved)"
    parts: List[str] = []
    budget = max_chars or 12000
    used = 0
    for chunk in chunks:
        block = (
            f"[{chunk.get('filename', 'unknown document')}, p. {chunk.get('page_number', 1)}"
            f" | section: {chunk.get('section', 'n/a')}]\n{chunk.get('content', '').strip()}"
        )
        if used + len(block) > budget:
            break
        parts.append(block)
        used += len(block)
    return "\n\n---\n\n".join(parts)
