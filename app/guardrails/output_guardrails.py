"""Output validation applied to both the answer and the sources returned with it.

The previous implementation masked PII in the answer only, so redacted values were
handed straight back to the client inside ``sources[]``. Masking now happens at the
point of serialisation, which no response path can bypass.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

from app.config import settings
from app.guardrails.pii import PIIScrubber
from app.observability import semconv as sc
from app.observability.phoenix_tracing import span

logger = logging.getLogger(__name__)

INSUFFICIENT_EVIDENCE = "I could not find sufficient document evidence to answer your question."

#: A parenthesised reference containing a page marker, e.g. "(handbook.pdf, p. 4)".
_CITATION = re.compile(r"\(([^)]*?)\bp\.?\s*\d+[^)]*\)", re.IGNORECASE)


def has_citation(text: str) -> bool:
    return bool(_CITATION.search(text or ""))


def build_source_footer(sources: Sequence[Dict[str, Any]]) -> str:
    """Provenance line assembled from the chunks that were actually retrieved."""
    seen: List[str] = []
    for chunk in sources:
        filename = chunk.get("filename") or "unknown document"
        page = chunk.get("page_number")
        ref = f"{filename}, p. {page}" if page else filename
        if ref not in seen:
            seen.append(ref)
    return "Sources: " + "; ".join(seen)


@dataclass
class GuardedOutput:
    answer: str
    sources: List[Dict[str, Any]]
    pii_masked: bool = False
    ungrounded: bool = False
    citation_appended: bool = False


class OutputGuardrails:
    @staticmethod
    def apply(answer: str, sources: Sequence[Dict[str, Any]]) -> GuardedOutput:
        with span("guardrails.output", sc.SpanKind.GUARDRAIL) as gspan:
            text = (answer or "").strip()
            ungrounded = False

            if not sources:
                if text and text != INSUFFICIENT_EVIDENCE:
                    logger.warning("Answer produced without sources; replacing with refusal.")
                    ungrounded = True
                text = INSUFFICIENT_EVIDENCE
            elif text:
                # Remove contradictory trailing disclaimers when an answer was successfully produced from sources
                text = re.sub(
                    r"\s*\([^\)]*could not find sufficient document evidence[^\)]*\)\.?\s*$",
                    "",
                    text,
                    flags=re.IGNORECASE,
                ).strip()

            citation_appended = False
            if (
                sources
                and text
                and text != INSUFFICIENT_EVIDENCE
                and settings.APPEND_SOURCES_IF_UNCITED
                and not has_citation(text)
            ):
                text = f"{text}\n\n{build_source_footer(sources)}"
                citation_appended = True

            detected = PIIScrubber.detect(text)
            safe_answer = PIIScrubber.mask_pii(text)
            safe_sources = (
                PIIScrubber.mask_chunks(sources) if settings.PII_MASK_SOURCES else list(sources)
            )

            gspan.set_attribute("guardrail.pii_types", ",".join(detected))
            gspan.set_attribute("guardrail.sources_masked", settings.PII_MASK_SOURCES)
            gspan.set_attribute("guardrail.ungrounded", ungrounded)
            gspan.set_attribute("guardrail.citation_appended", citation_appended)
            gspan.set_attribute(sc.OUTPUT_VALUE, safe_answer)

            return GuardedOutput(
                answer=safe_answer,
                sources=safe_sources,
                pii_masked=bool(detected),
                ungrounded=ungrounded,
                citation_appended=citation_appended,
            )

    @staticmethod
    def validate_and_format(answer: str, sources: Sequence[Dict[str, Any]]) -> str:
        return OutputGuardrails.apply(answer, sources).answer
