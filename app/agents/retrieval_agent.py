"""Retrieval Agent (deterministic engine): vector search plus reranking."""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from app.config import settings
from app.prompts import get_prompt
from app.rag.query_engine import RAGQueryEngine

logger = logging.getLogger(__name__)

PROMPT_KEY = "retrieval_agent"


class RetrievalAgent:
    def __init__(self) -> None:
        self.query_engine = RAGQueryEngine()

    @property
    def prompt(self):
        return get_prompt(PROMPT_KEY)

    async def fetch_context(
        self, search_query: str, top_k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        chunks = await self.query_engine.query(
            search_query,
            top_k=top_k or settings.SIMILARITY_TOP_K,
            top_n=settings.RERANK_TOP_N,
        )
        logger.info("[%s] retrieved %d chunks.", self.prompt.name, len(chunks))
        return chunks
