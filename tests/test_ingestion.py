"""Ingestion: path safety, chunking, metadata enrichment, parser labels."""
from __future__ import annotations

import pytest

from app.exceptions import UnsafePathError, UnsupportedFileTypeError
from app.ingestion.chunker import DocumentChunker
from app.ingestion.loader import resolve_within_raw_dir, sanitise_filename, validate_extension
from app.ingestion.metadata import MetadataEnricher
from app.ingestion.parser import HEADING_LABELS, normalise_label


# ── path traversal (was an unauthenticated arbitrary file write) ───────────
@pytest.mark.parametrize(
    "hostile",
    [
        "../../../../../../../tmp/pwned.md",
        "..\\..\\..\\windows\\system32\\evil.md",
        "/etc/crontab",
        "subdir/../../escape.md",
        "....//....//escape.md",
    ],
)
def test_sanitise_filename_strips_traversal(hostile):
    safe = sanitise_filename(hostile)
    assert "/" not in safe and "\\" not in safe
    assert not safe.startswith("..")


@pytest.mark.parametrize("bad", ["", "   ", ".", "..", "/", "../"])
def test_sanitise_filename_rejects_empty_results(bad):
    with pytest.raises(UnsafePathError):
        sanitise_filename(bad)


def test_resolve_within_raw_dir_never_escapes(tmp_path, monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "RAW_DATA_DIR", str(tmp_path), raising=False)
    resolved = resolve_within_raw_dir("../../../../../../tmp/pwned.md")
    assert resolved.parent == tmp_path.resolve()
    assert resolved.name == "pwned.md"


def test_validate_extension_rejects_executables():
    with pytest.raises(UnsupportedFileTypeError):
        validate_extension("payload.sh")


# ── Docling label normalisation ────────────────────────────────────────────
@pytest.mark.parametrize(
    "raw,expected",
    [
        ("DocItemLabel.SECTION_HEADER", "section_header"),
        ("<DocItemLabel.TITLE: 'title'>", "title"),
        ("section_header", "section_header"),
        ("TEXT", "text"),
        (None, "text"),
    ],
)
def test_normalise_label(raw, expected):
    assert normalise_label(raw) == expected


def test_docling_heading_labels_are_recognised():
    """The old chunker compared str(item.label) against 'heading', which never matched,
    so every chunk ended up in a section called 'General'."""
    assert normalise_label("DocItemLabel.SECTION_HEADER") in HEADING_LABELS


# ── chunking ───────────────────────────────────────────────────────────────
def test_chunker_assigns_real_sections(parsed_pdf):
    chunks = DocumentChunker(chunk_size=50, chunk_overlap=10).chunk(parsed_pdf)
    sections = {c["section"] for c in chunks}
    assert sections == {"Annual Leave", "Sick Leave"}
    assert all(c["section"] != "General" for c in chunks)


def test_chunker_preserves_page_numbers(parsed_pdf):
    chunks = DocumentChunker(chunk_size=50, chunk_overlap=10).chunk(parsed_pdf)
    by_section = {c["section"]: c["page_number"] for c in chunks}
    assert by_section["Annual Leave"] == 1
    assert by_section["Sick Leave"] == 2


def test_chunker_rejects_overlap_larger_than_size():
    with pytest.raises(ValueError):
        DocumentChunker(chunk_size=10, chunk_overlap=10)


def test_chunk_document_indexes_chunks(parsed_pdf):
    chunks = DocumentChunker(chunk_size=20, chunk_overlap=5).chunk_document(parsed_pdf, "doc-1")
    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))
    assert all(c["document_id"] == "doc-1" for c in chunks)


# ── metadata enrichment (the citation fix) ─────────────────────────────────
def test_metadata_enricher_attaches_filename():
    """Skipping this stage is why every citation used to read 'Doc'."""
    enriched = MetadataEnricher.enrich(
        [{"content": "text", "page_number": 3, "section": "Intro", "chunk_index": 0}],
        document_id="doc-1",
        filename="handbook.pdf",
        file_hash="abc",
    )
    meta = enriched[0]["metadata"]
    assert meta["filename"] == "handbook.pdf"
    assert meta["document_id"] == "doc-1"
    assert meta["page_number"] == 3
    assert meta["section"] == "Intro"
    assert enriched[0]["filename"] == "handbook.pdf"
