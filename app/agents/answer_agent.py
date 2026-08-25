"""Answer Agent (deterministic engine).

The grounding rules, citation format and refusal sentence all come from
``prompts/answer_agent.yaml``. Nothing here hardcodes prompt text.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List

from app.agents.tools import format_context
from app.llm.ollama_client import ollama_client
from app.prompts import get_prompt

logger = logging.getLogger(__name__)

PROMPT_KEY = "answer_agent"


class AnswerAgent:
    def __init__(self) -> None:
        self.client = ollama_client

    @property
    def prompt(self):
        return get_prompt(PROMPT_KEY)

    async def generate_answer(self, query: str, validated_chunks: List[Dict[str, Any]]) -> str:
        import re
        clean_query = query or ""
        typo_map = {"cretification": "certification", "verfication": "verification"}
        for typo, fix in typo_map.items():
            clean_query = re.sub(rf"\b{typo}\b", fix, clean_query, flags=re.IGNORECASE)

        prompt = self.prompt
        context = format_context(validated_chunks)
        variables = {"question": clean_query, "context": context}

        result = await self.client.generate(
            prompt=prompt.render_task(**variables),
            system_prompt=prompt.render_system(**variables),
            span_name="agent.answer",
            prompt_meta=prompt,
            prompt_variables={"question": query, "chunks": len(validated_chunks)},
            options={"temperature": 0.1},
        )
        logger.info("AnswerAgent generated: %r", result.text[:100])
        return result.text
