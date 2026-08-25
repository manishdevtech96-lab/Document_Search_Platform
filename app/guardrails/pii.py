"""PII detection and masking.

Regex-based and therefore best-effort: it reliably catches well-formed emails,
phone numbers, government identifiers and card numbers, and will miss names,
addresses and unusual formats. Treat it as a safety net, not a compliance control.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Tuple

_PATTERNS: Tuple[Tuple[str, re.Pattern[str], str], ...] = (
    ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[REDACTED_EMAIL]"),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    (
        "credit_card",
        re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
        "[REDACTED_CARD]",
    ),
    (
        "phone",
        re.compile(r"(?<!\d)(?:\+\d{1,3}[ -]?)?(?:\(\d{2,4}\)[ -]?)?\d{3}[ .-]?\d{3,4}[ .-]?\d{2,4}(?!\d)"),
        "[REDACTED_PHONE]",
    ),
    ("ip", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "[REDACTED_IP]"),
)

#: Metadata keys whose values are structural, not free text, and must not be masked.
_UNMASKED_KEYS = {"node_id", "document_id", "chunk_id", "chunk_index", "page_number", "score",
                  "rerank_score", "filename"}


class PIIScrubber:
    EMAIL_PATTERN = _PATTERNS[0][1].pattern
    SSN_PATTERN = _PATTERNS[1][1].pattern
    PHONE_PATTERN = _PATTERNS[3][1].pattern

    @classmethod
    def mask_pii(cls, text: str) -> str:
        if not text:
            return text
        masked = text
        for _name, pattern, replacement in _PATTERNS:
            masked = pattern.sub(replacement, masked)
        return masked

    @classmethod
    def detect(cls, text: str) -> List[str]:
        return [name for name, pattern, _ in _PATTERNS if text and pattern.search(text)]

    @classmethod
    def mask_chunk(cls, chunk: Dict[str, Any]) -> Dict[str, Any]:
        """Mask the free-text fields of a retrieved chunk, leaving identifiers intact."""
        masked = dict(chunk)
        for key, value in chunk.items():
            if key in _UNMASKED_KEYS or not isinstance(value, str):
                continue
            masked[key] = cls.mask_pii(value)
        return masked

    @classmethod
    def mask_chunks(cls, chunks: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [cls.mask_chunk(chunk) for chunk in chunks]


class StreamingPIIMasker:
    """Applies PII masking to a token stream.

    A pattern can straddle two chunks, so the masker holds back a tail of
    ``hold_chars`` characters (cut at a whitespace boundary where possible) until
    more text arrives or the stream is flushed.
    """

    def __init__(self, hold_chars: int = 96) -> None:
        self.hold_chars = hold_chars
        self._buffer = ""

    def feed(self, chunk: str) -> str:
        self._buffer += chunk
        if len(self._buffer) <= self.hold_chars:
            return ""
        cut = len(self._buffer) - self.hold_chars
        boundary = self._buffer.rfind(" ", 0, cut)
        if boundary > 0:
            cut = boundary + 1
        emit, self._buffer = self._buffer[:cut], self._buffer[cut:]
        return PIIScrubber.mask_pii(emit)

    def flush(self) -> str:
        remaining, self._buffer = self._buffer, ""
        return PIIScrubber.mask_pii(remaining)
