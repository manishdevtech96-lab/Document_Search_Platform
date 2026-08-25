"""Rate limiting.

Keyed by API key when one is presented, otherwise by client address, so a single
tenant cannot exhaust capacity for everyone.
"""
from __future__ import annotations

import logging

from fastapi import Request
from slowapi import Limiter
from slowapi.util import get_remote_address

from app.api.deps import API_KEY_HEADER
from app.config import settings

logger = logging.getLogger(__name__)


def rate_limit_key(request: Request) -> str:
    api_key = request.headers.get(API_KEY_HEADER)
    if api_key:
        return f"key:{api_key[:16]}"
    return f"ip:{get_remote_address(request)}"


limiter = Limiter(
    key_func=rate_limit_key,
    default_limits=[settings.RATE_LIMIT_DEFAULT] if settings.RATE_LIMIT_ENABLED else [],
    enabled=settings.RATE_LIMIT_ENABLED,
    # Header injection requires every limited route to accept a Response object;
    # the streaming completions route cannot, so limits are enforced without headers.
    headers_enabled=False,
)
