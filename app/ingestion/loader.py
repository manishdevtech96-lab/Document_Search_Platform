"""Source file acquisition, validation and hashing.

Also the single place that resolves a caller-supplied name into a path, so path
traversal is rejected before anything touches the filesystem.
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any, Dict

from app.config import settings
from app.exceptions import (
    FileTooLargeError,
    SourceFileNotFoundError,
    UnsafePathError,
    UnsupportedFileTypeError,
)

logger = logging.getLogger(__name__)

_HASH_BLOCK = 1024 * 1024


def sanitise_filename(raw_name: str) -> str:
    """Reduce a client-supplied filename to a safe basename.

    ``../../../../etc/crontab`` -> ``crontab``. Rejects names that resolve to
    nothing usable.
    """
    candidate = Path(str(raw_name or "").strip().replace("\\", "/")).name
    candidate = candidate.lstrip(".").strip()
    if not candidate or candidate in {".", ".."}:
        raise UnsafePathError(f"Unsafe or empty filename: {raw_name!r}")
    if "\x00" in candidate:
        raise UnsafePathError("Filename contains a null byte.")
    return candidate[:255]


def resolve_within_raw_dir(name: str) -> Path:
    """Resolve ``name`` inside the configured raw data directory, refusing escapes."""
    base = settings.raw_data_path
    base.mkdir(parents=True, exist_ok=True)
    candidate = (base / sanitise_filename(Path(name).name)).resolve()
    if base not in candidate.parents and candidate.parent != base:
        raise UnsafePathError(f"Resolved path escapes the data directory: {name!r}")
    return candidate


def validate_extension(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in settings.allowed_extensions:
        raise UnsupportedFileTypeError(
            f"'{suffix or 'no extension'}' is not an accepted document type. "
            f"Accepted: {', '.join(settings.allowed_extensions)}"
        )
    return suffix


def validate_size(size_bytes: int, filename: str) -> None:
    if size_bytes > settings.MAX_UPLOAD_BYTES:
        raise FileTooLargeError(
            f"'{filename}' is {size_bytes / 1_048_576:.1f} MB; the limit is "
            f"{settings.MAX_UPLOAD_BYTES / 1_048_576:.0f} MB."
        )


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(_HASH_BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()


class DocumentLoader:
    """Loads a file from disk and returns its identity metadata."""

    @staticmethod
    def load_document(file_path: str | Path) -> Dict[str, Any]:
        path = Path(file_path)
        if not path.is_file():
            raise SourceFileNotFoundError(f"File not found: {path}")

        validate_extension(path.name)
        size = path.stat().st_size
        validate_size(size, path.name)
        if size == 0:
            raise SourceFileNotFoundError(f"'{path.name}' is empty.")

        return {
            "file_path": str(path),
            "filename": path.name,
            "file_hash": hash_file(path),
            "size_bytes": size,
        }
