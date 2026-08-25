"""Docling-based document parsing.

Two behaviours differ from the previous implementation:

* Failure is explicit. A PDF that Docling cannot read raises
  :class:`~app.exceptions.DocumentParseError` instead of being re-opened in text
  mode, which used to index binary noise as if it were content.
* Docling's structural labels are normalised, so headings are actually detected.
  ``str(item.label)`` yields values like ``DocItemLabel.SECTION_HEADER``; the old
  code compared those against ``"heading"``, which could never match, leaving every
  chunk in a section called "General".
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Dict, List

from app.exceptions import DocumentParseError, SourceFileNotFoundError

logger = logging.getLogger(__name__)

#: Extensions that are safe to read directly as UTF-8 text.
PLAIN_TEXT_SUFFIXES = {".md", ".markdown", ".txt", ".rst", ".csv", ".json", ".yaml", ".yml"}

#: Normalised Docling labels that start a new section.
HEADING_LABELS = {"section_header", "title", "subtitle", "heading", "chapter", "sectionheader"}

TABLE_LABELS = {"table"}


def normalise_label(raw: Any) -> str:
    """Reduce any Docling label representation to a bare lowercase token.

    Handles ``DocItemLabel.SECTION_HEADER``, ``<DocItemLabel.TITLE: 'title'>`` and a
    plain ``"title"`` alike.
    """
    if raw is None:
        return "text"
    value = getattr(raw, "value", None) or str(raw)
    # "<DocItemLabel.TITLE: 'title'>" carries the real value after the colon.
    match = re.search(r"[:=]\s*['\"]([^'\"]+)['\"]", value)
    if match:
        value = match.group(1)
    elif "." in value:
        value = value.rsplit(".", 1)[-1]
    return value.strip().strip("'\"<> ").lower().replace(" ", "_")


class DoclingParser:
    """Structure-aware parser producing labelled, page-numbered elements."""

    def __init__(self) -> None:
        self._converter = None
        self.docling_available = False
        try:
            from docling.document_converter import DocumentConverter

            self._converter = DocumentConverter()
            self.docling_available = True
        except Exception as exc:  # pragma: no cover - depends on the environment
            logger.warning("Docling unavailable (%s); only plain-text formats can be parsed.", exc)

    # ── public API ─────────────────────────────────────────────────────────
    def parse(self, file_path: str | Path) -> Dict[str, Any]:
        path = Path(file_path)
        if not path.is_file():
            raise SourceFileNotFoundError(f"File not found: {path}")

        suffix = path.suffix.lower()
        if suffix in PLAIN_TEXT_SUFFIXES:
            return self._parse_plain_text(path)
        return self._parse_with_docling(path)

    #: Retained for backwards compatibility with older call sites.
    parse_pdf = parse

    # ── implementations ────────────────────────────────────────────────────
    def _parse_plain_text(self, path: Path) -> Dict[str, Any]:
        try:
            raw = path.read_text(encoding="utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise DocumentParseError(
                f"'{path.name}' has a text extension but is not valid UTF-8 text."
            ) from exc

        elements = self._elements_from_markdown(raw)
        return {
            "filename": path.name,
            "content": raw,
            "elements": elements,
            "total_pages": 1,
            "parser": "plaintext",
        }

    @staticmethod
    def _elements_from_markdown(raw: str) -> List[Dict[str, Any]]:
        """Split markdown on ATX headings so plain-text files still carry sections."""
        elements: List[Dict[str, Any]] = []
        buffer: List[str] = []

        def flush() -> None:
            body = "\n".join(buffer).strip()
            if body:
                elements.append({"text": body, "label": "text", "page": 1})
            buffer.clear()

        for line in raw.splitlines():
            if line.lstrip().startswith("#"):
                flush()
                elements.append(
                    {"text": line.lstrip("#").strip(), "label": "section_header", "page": 1}
                )
            else:
                buffer.append(line)
        flush()
        return elements or [{"text": raw.strip(), "label": "text", "page": 1}]

    def _parse_with_docling(self, path: Path) -> Dict[str, Any]:
        if not (self.docling_available and self._converter):
            raise DocumentParseError(
                f"Cannot parse '{path.name}': Docling is not installed and the file is not "
                f"a plain-text format. Install docling or supply a text document."
            )
        try:
            result = self._converter.convert(str(path))
            document = result.document
        except Exception as exc:
            raise DocumentParseError(f"Docling failed to parse '{path.name}': {exc}") from exc

        elements = self._elements_from_docling(document)
        if not elements:
            raise DocumentParseError(
                f"Docling extracted no readable content from '{path.name}'. "
                f"The file may be a scanned image without OCR."
            )

        try:
            markdown = document.export_to_markdown()
        except Exception:
            markdown = "\n\n".join(e["text"] for e in elements)

        return {
            "filename": path.name,
            "content": markdown,
            "elements": elements,
            "total_pages": len(getattr(document, "pages", None) or {}) or 1,
            "parser": "docling",
        }

    @staticmethod
    def _elements_from_docling(document: Any) -> List[Dict[str, Any]]:
        elements: List[Dict[str, Any]] = []
        for item, _level in document.iterate_items():
            label = normalise_label(getattr(item, "label", None))
            text = DoclingParser._item_text(item, label)
            if not text or not text.strip():
                continue

            page = 1
            provenance = getattr(item, "prov", None)
            if provenance:
                page = getattr(provenance[0], "page_no", 1) or 1

            elements.append({"text": text.strip(), "label": label, "page": int(page)})
        return elements

    @staticmethod
    def _item_text(item: Any, label: str) -> str:
        """Prefer markdown export for tables so cells survive as a readable grid."""
        if label in TABLE_LABELS or hasattr(item, "export_to_markdown"):
            try:
                exported = item.export_to_markdown()
                if exported and "TableCell(" not in exported:
                    return exported
            except Exception:
                pass
        text = getattr(item, "text", "") or ""
        if "TableData(" in text or "TableCell(" in text:
            return ""
        return text


DoclingProcessor = DoclingParser
