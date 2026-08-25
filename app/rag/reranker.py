"""Score-blending reranker.

This is a lightweight lexical re-scorer, not a cross-encoder: it nudges chunks whose
surface terms match the query above chunks that only match semantically, while
keeping the vector score dominant. Documented plainly so it is not mistaken for a
learned reranking model.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

_TOKEN = re.compile(r"[a-z0-9]{3,}")
_LEXICAL_WEIGHT = 0.25


def _tokens(value: str) -> set[str]:
    return set(_TOKEN.findall(value.lower()))


class ContextReranker:
    """Blends the vector similarity score with lexical overlap."""

    def __init__(self, lexical_weight: float = _LEXICAL_WEIGHT) -> None:
        self.lexical_weight = lexical_weight

    def rerank(
        self, query: str, chunks: List[Dict[str, Any]], top_n: int = 5
    ) -> List[Dict[str, Any]]:
        if not chunks:
            return []

        query_terms = _tokens(query)
        scored: List[tuple[float, Dict[str, Any]]] = []
        for chunk in chunks:
            vector_score = float(chunk.get("score") or 0.0)
            if query_terms:
                overlap = len(query_terms & _tokens(chunk.get("content", ""))) / len(query_terms)
            else:
                overlap = 0.0
            blended = (1 - self.lexical_weight) * vector_score + self.lexical_weight * overlap
            enriched = dict(chunk)
            enriched["rerank_score"] = round(blended, 6)
            scored.append((blended, enriched))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        reranked = [chunk for _, chunk in scored[:top_n]]
        logger.debug("Reranked %d chunks to top %d.", len(chunks), len(reranked))
        return reranked
