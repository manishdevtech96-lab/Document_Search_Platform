"""Shared FastAPI dependencies: authentication and request correlation."""
import logging
import secrets
from typing import Optional

from fastapi import Depends, Request
from fastapi.security import APIKeyHeader

from app.config import settings
from app.exceptions import PlatformError

logger = logging.getLogger(__name__)

API_KEY_HEADER = "X-API-Key"

_api_key_scheme = APIKeyHeader(
    name=API_KEY_HEADER,
    auto_error=False,
    description="Static API key. Configure accepted values via the API_KEYS environment variable.",
)


class UnauthorizedError(PlatformError):
    status_code = 401
    code = "unauthorized"


async def require_api_key(
    request: Request,
    api_key: Optional[str] = Depends(_api_key_scheme),
) -> Optional[str]:
    """Validate the ``X-API-Key`` or ``Authorization: Bearer`` header using constant-time comparison.

    Disabled entirely when ``AUTH_ENABLED`` is false, which is only permitted
    outside production (enforced at startup by :func:`app.startup.validate_settings`).
    """
    if not settings.AUTH_ENABLED:
        return None

    configured = settings.api_keys
    if not configured:
        raise UnauthorizedError(
            "API authentication is enabled but no API keys are configured on the server."
        )

    token = api_key
    if not token and "authorization" in request.headers:
        auth_header = request.headers["authorization"].strip()
        if auth_header.lower().startswith("bearer "):
            token = auth_header[7:].strip()

    if not token:
        raise UnauthorizedError(f"Missing {API_KEY_HEADER} or Authorization Bearer header.")

    for candidate in configured:
        if secrets.compare_digest(token, candidate):
            return token

    logger.warning(
        "Rejected request with invalid API key",
        extra={"path": request.url.path, "client": request.client.host if request.client else None},
    )
    raise UnauthorizedError("Invalid API key.")
