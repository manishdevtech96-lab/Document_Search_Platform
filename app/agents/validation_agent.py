"""Validation Agent (deterministic engine).

Gates on retrieval similarity, not keyword overlap. The previous implementation
required a query word to appear literally in the chunk, which discarded correct
semantic matches - "What is the PTO entitlement?" was refused by a corpus that
plainly stated the annual leave entitlement.

The LLM critic that reasons about sufficiency runs in the CrewAI engine; this
engine deliberately stays deterministic and fast.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from app.config import settings
from app.prompts import get_prompt

logger = logging.getLogger(__name__)

PROMPT_KEY = "validation_agent"


@dataclass
class ValidationResult:
    is_valid: bool
    reason: str
    chunks: List[Dict[str, Any]]
    top_score: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "reason": self.reason,
            "chunks": self.chunks,
            "top_score": self.top_score,
        }


class ValidationAgent:
    @property
    def prompt(self):
        return get_prompt(PROMPT_KEY)

    async def validate_evidence(
        self,
        query: str,
        context_chunks: List[Dict[str, Any]],
        min_score: Optional[float] = None,
    ) -> ValidationResult:
        threshold = settings.SIMILARITY_THRESHOLD if min_score is None else min_score

        if not context_chunks:
            return ValidationResult(False, "No candidate chunks were retrieved.", [], 0.0)

        usable = [c for c in context_chunks if (c.get("content") or "").strip()]
        if not usable:
            return ValidationResult(False, "Retrieved chunks contained no text.", [], 0.0)

        top_score = max(float(c.get("score") or 0.0) for c in usable)
        if top_score < threshold:
            return ValidationResult(
                False,
                f"Best match scored {top_score:.3f}, below the {threshold:.2f} evidence threshold.",
                [],
                top_score,
            )

        return ValidationResult(
            True,
            f"{len(usable)} chunks above the evidence threshold (best {top_score:.3f}).",
            usable,
            top_score,
        )
