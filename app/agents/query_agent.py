"""Query Analysis Agent (deterministic engine).

Prompt-driven: the rewrite instruction comes from ``prompts/query_agent.yaml``.
"""
from __future__ import annotations

import logging
import re

from app.config import settings
from app.exceptions import UpstreamUnavailableError
from app.llm.ollama_client import ollama_client
from app.prompts import get_prompt

logger = logging.getLogger(__name__)

PROMPT_KEY = "query_agent"


class QueryAnalysisAgent:
    def __init__(self) -> None:
        self.client = ollama_client

    @property
    def prompt(self):
        return get_prompt(PROMPT_KEY)

    async def analyze_and_rewrite(self, user_query: str, history: str = "") -> str:
        cleaned = (user_query or "").strip()
        if not cleaned:
            return cleaned

        # Normalize common spelling typos in raw input
        typo_map = {"cretification": "certification", "verfication": "verification"}
        for typo, fix in typo_map.items():
            cleaned = re.sub(rf"\b{typo}\b", fix, cleaned, flags=re.IGNORECASE)

        if not settings.ENABLE_QUERY_REWRITE and not history:
            return cleaned

        prompt = self.prompt
        try:
            result = await self.client.generate(
                prompt=prompt.render_task(question=cleaned, history=history or "(none)"),
                system_prompt=prompt.render_system(),
                span_name="agent.query_analysis",
                prompt_meta=prompt,
                prompt_variables={"question": cleaned, "history_chars": len(history or "")},
                options={"temperature": 0.0},
            )
        except UpstreamUnavailableError:
            raise

        rewritten = result.text.strip().strip('"').splitlines()[0].strip()
        # Normalize common spelling typos
        typo_map = {"cretification": "certification", "verfication": "verification"}
        for typo, fix in typo_map.items():
            rewritten = re.sub(rf"\b{typo}\b", fix, rewritten, flags=re.IGNORECASE)

        # A rewrite that collapses or balloons the query is worse than the original.
        if not rewritten or len(rewritten) > 4 * max(len(cleaned), 40):
            logger.info("Discarding implausible query rewrite; using the original question.")
            return cleaned
        logger.info("Query rewritten: %r -> %r", cleaned[:60], rewritten[:60])
        return rewritten
