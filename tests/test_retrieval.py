"""Reranking and retrieval shaping."""
from __future__ import annotations

from app.rag.reranker import ContextReranker


def test_reranker_blends_vector_score_with_lexical_overlap():
    candidates = [
        {"content": "Database optimisation and indexing strategies.", "node_id": "1", "score": 0.60},
        {"content": "PGVector powers semantic similarity search here.", "node_id": "2", "score": 0.62},
        {"content": "Docling parses PDF layout.", "node_id": "3", "score": 0.58},
    ]
    ranked = ContextReranker().rerank("PGVector semantic similarity", candidates, top_n=2)
    assert len(ranked) == 2
    assert ranked[0]["node_id"] == "2"
    assert "rerank_score" in ranked[0]


def test_reranker_keeps_vector_score_dominant():
    candidates = [
        {"content": "alpha beta gamma", "node_id": "lexical", "score": 0.20},
        {"content": "entirely different wording", "node_id": "semantic", "score": 0.95},
    ]
    ranked = ContextReranker().rerank("alpha beta gamma", candidates, top_n=1)
    assert ranked[0]["node_id"] == "semantic"


def test_reranker_handles_empty_input():
    assert ContextReranker().rerank("q", [], top_n=3) == []


def test_reranker_does_not_mutate_inputs():
    original = [{"content": "text", "node_id": "1", "score": 0.5}]
    ContextReranker().rerank("text", original, top_n=1)
    assert "rerank_score" not in original[0]
