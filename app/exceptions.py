"""Domain exceptions.

Each carries an HTTP status and a stable machine-readable code so the API can
return a consistent error envelope without leaking internals.
"""
from typing import Optional


class PlatformError(Exception):
    status_code: int = 500
    code: str = "internal_error"

    def __init__(self, detail: str, *, code: Optional[str] = None, status_code: Optional[int] = None):
        super().__init__(detail)
        self.detail = detail
        if code:
            self.code = code
        if status_code:
            self.status_code = status_code


class DocumentNotFoundError(PlatformError):
    status_code = 404
    code = "document_not_found"


class InvalidDocumentIdError(PlatformError):
    status_code = 422
    code = "invalid_document_id"


class UnsupportedFileTypeError(PlatformError):
    status_code = 415
    code = "unsupported_file_type"


class FileTooLargeError(PlatformError):
    status_code = 413
    code = "file_too_large"


class UnsafePathError(PlatformError):
    status_code = 400
    code = "unsafe_path"


class SourceFileNotFoundError(PlatformError):
    status_code = 404
    code = "source_file_not_found"


class IngestionFailedError(PlatformError):
    status_code = 500
    code = "ingestion_failed"


class UpstreamUnavailableError(PlatformError):
    """A required external dependency (Ollama, the vector store) is unreachable.

    Never swallowed into a fabricated response.
    """

    status_code = 503
    code = "upstream_unavailable"


class DocumentParseError(PlatformError):
    status_code = 422
    code = "document_parse_failed"
