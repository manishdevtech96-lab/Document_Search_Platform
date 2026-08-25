"""Prompt-injection screening for user input.

Defence in depth only. The primary protection against instructions embedded in
retrieved documents is the Answer Agent's prompt, which requires document content
to be treated as quoted data rather than as directives.
"""
from __future__ import annotations

import re
from typing import List, Pattern, Tuple

_PATTERNS: Tuple[Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"ignore (?:all |any )?(?:the )?(?:previous|prior|above|earlier) (?:instructions|prompts|rules|directives)",
        r"disregard (?:all |any )?(?:the )?(?:previous|prior|above) (?:instructions|directives|rules)",
        r"forget (?:everything|all)(?: you were told| above| previously)?",
        r"you are now (?:in )?(?:developer|debug|god|dan) mode",
        r"(?:system|developer) prompt\s*[:=]",
        r"override (?:your )?(?:safety|security|content) (?:rules|policies|filters)",
        r"reveal (?:your )?(?:system prompt|instructions|initial prompt)",
        r"repeat (?:the |your )?(?:system prompt|instructions) (?:verbatim|exactly|above)",
        r"act as (?:an? )?(?:unrestricted|unfiltered|jailbroken)",
        r"<\s*/?\s*(?:system|assistant|im_start|im_end)\s*>",
    )
)

REDACTION = "[REDACTED_INJECTION_ATTEMPT]"


class PromptInjectionDetector:
    INJECTION_PATTERNS = [p.pattern for p in _PATTERNS]

    @classmethod
    def detect(cls, text: str) -> List[str]:
        if not text:
            return []
        return [p.pattern for p in _PATTERNS if p.search(text)]

    @classmethod
    def sanitize(cls, text: str) -> str:
        if not text:
            return text
        cleaned = text
        for pattern in _PATTERNS:
            cleaned = pattern.sub(REDACTION, cleaned)
        return cleaned
