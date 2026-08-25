"""Retrieval + reranking, shared by the API, the agents and the MCP tools."""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from app.config import settings
from app.rag.reranker import ContextReranker
from app.rag.retriever import PGVectorRetriever

logger = logging.getLogger(__name__)


class RAGQueryEngine:
    def __init__(self) -> None:
        self.retriever = PGVectorRetriever()
        self.reranker = ContextReranker()

    async def query(
        self,
        query_text: str,
        top_k: Optional[int] = None,
        top_n: Optional[int] = None,
        min_score: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        candidates = await self.retriever.retrieve(
            query_text, top_k=top_k or settings.SIMILARITY_TOP_K, min_score=min_score
        )
        if not candidates:
            return []
        return self.reranker.rerank(
            query_text, candidates, top_n=top_n or settings.RERANK_TOP_N
        )


rag_query_engine = RAGQueryEngine()
