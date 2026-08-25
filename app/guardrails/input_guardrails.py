"""Input validation applied before any inference happens."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List

from app.config import settings
from app.guardrails.pii import PIIScrubber
from app.guardrails.prompt_injection import PromptInjectionDetector
from app.observability import semconv as sc
from app.observability.phoenix_tracing import span

logger = logging.getLogger(__name__)


@dataclass
class InputCheck:
    text: str
    truncated: bool = False
    injection_patterns: List[str] = field(default_factory=list)
    pii_types: List[str] = field(default_factory=list)

    @property
    def flagged(self) -> bool:
        return bool(self.injection_patterns or self.pii_types or self.truncated)


class InputGuardrails:
    @staticmethod
    def inspect(user_query: str) -> InputCheck:
        with span("guardrails.input", sc.SpanKind.GUARDRAIL, input_value=user_query) as gspan:
            text = (user_query or "").strip()
            truncated = len(text) > settings.INPUT_MAX_CHARACTERS
            if truncated:
                text = text[: settings.INPUT_MAX_CHARACTERS]

            injections = PromptInjectionDetector.detect(text)
            if injections:
                text = PromptInjectionDetector.sanitize(text)
                logger.warning("Prompt-injection patterns removed from input: %d", len(injections))

            pii_types = PIIScrubber.detect(text)
            if pii_types:
                text = PIIScrubber.mask_pii(text)

            gspan.set_attribute("guardrail.truncated", truncated)
            gspan.set_attribute("guardrail.injection_hits", len(injections))
            gspan.set_attribute("guardrail.pii_types", ",".join(pii_types))
            gspan.set_attribute(sc.OUTPUT_VALUE, text)

            return InputCheck(
                text=text,
                truncated=truncated,
                injection_patterns=injections,
                pii_types=pii_types,
            )

    @staticmethod
    def validate_and_sanitize(user_query: str) -> str:
        return InputGuardrails.inspect(user_query).text
