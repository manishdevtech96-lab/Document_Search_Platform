"""Thin client the evaluation scripts use to exercise the live API.

Evaluation runs against the running service, not against reimplemented internals,
so what is measured is what users get.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import httpx

API_BASE_URL = os.getenv("FASTAPI_URL", "http://localhost:8000").rstrip("/")
API_KEY = os.getenv("DOCUMENT_SEARCH_API_KEY", os.getenv("API_KEY", ""))
TIMEOUT = float(os.getenv("EVAL_TIMEOUT", "900"))


@dataclass
class ChatOutcome:
    question: str
    answer: str = ""
    contexts: List[str] = field(default_factory=list)
    sources: List[Dict[str, Any]] = field(default_factory=list)
    status: str = ""
    engine: str = ""
    trace_id: str = ""
    latency_ms: int = 0
    error: Optional[str] = None

    @property
    def refused(self) -> bool:
        return self.status == "INSUFFICIENT_EVIDENCE"


def _headers() -> Dict[str, str]:
    return {"X-API-Key": API_KEY} if API_KEY else {}


def health() -> Dict[str, Any]:
    with httpx.Client(timeout=60) as client:
        return client.get(f"{API_BASE_URL}/api/v1/health").json()


def ask(question: str) -> ChatOutcome:
    started = time.perf_counter()
    try:
        with httpx.Client(timeout=TIMEOUT, headers=_headers()) as client:
            response = client.post(f"{API_BASE_URL}/api/v1/chat", json={"question": question})
            response.raise_for_status()
            data = response.json()
    except Exception as exc:
        return ChatOutcome(
            question=question,
            error=f"{type(exc).__name__}: {exc}",
            latency_ms=int((time.perf_counter() - started) * 1000),
        )

    sources = data.get("sources") or []
    return ChatOutcome(
        question=question,
        answer=data.get("answer", ""),
        contexts=[s.get("content", "") for s in sources],
        sources=sources,
        status=data.get("status", ""),
        engine=data.get("engine", ""),
        trace_id=data.get("trace_id", ""),
        latency_ms=int(data.get("latency_ms") or (time.perf_counter() - started) * 1000),
    )


def search(query: str, top_k: int = 8, min_score: Optional[float] = None) -> List[Dict[str, Any]]:
    payload: Dict[str, Any] = {"query": query, "top_k": top_k}
    if min_score is not None:
        payload["min_score"] = min_score
    with httpx.Client(timeout=TIMEOUT, headers=_headers()) as client:
        response = client.post(f"{API_BASE_URL}/api/v1/search", json=payload)
        response.raise_for_status()
        return response.json().get("results", [])
