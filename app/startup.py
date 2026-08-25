"""Startup validation.

Misconfiguration surfaces here, at boot, rather than as a wrong answer later.
"""
from __future__ import annotations

import logging
from typing import List

from app.config import settings
from app.exceptions import UpstreamUnavailableError
from app.llm.ollama_client import ollama_client
from app.prompts import prompt_registry

logger = logging.getLogger(__name__)


class StartupValidationError(RuntimeError):
    pass


def validate_settings() -> None:
    problems: List[str] = []

    if settings.is_production:
        if not settings.AUTH_ENABLED:
            problems.append("AUTH_ENABLED must be true in production.")
        elif not settings.api_keys:
            problems.append("AUTH_ENABLED is true but API_KEYS is empty.")
        if "*" in settings.cors_origins:
            problems.append("CORS_ORIGINS must not be '*' in production.")
        if not settings.RATE_LIMIT_ENABLED:
            problems.append("RATE_LIMIT_ENABLED must be true in production.")
    else:
        if settings.AUTH_ENABLED and not settings.api_keys:
            logger.warning(
                "AUTH_ENABLED is true but no API_KEYS are configured: every request "
                "will be rejected with 401. Set API_KEYS or AUTH_ENABLED=false for local work."
            )

    if settings.CORS_ALLOW_CREDENTIALS and "*" in settings.cors_origins:
        problems.append(
            "CORS_ALLOW_CREDENTIALS cannot be combined with a wildcard origin."
        )
    if settings.CHUNK_OVERLAP >= settings.CHUNK_SIZE:
        problems.append("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
    if settings.AGENT_ENGINE not in {"crewai", "deterministic"}:
        problems.append(f"AGENT_ENGINE must be 'crewai' or 'deterministic', got {settings.AGENT_ENGINE!r}.")

    if problems:
        raise StartupValidationError(
            "Invalid configuration:\n  - " + "\n  - ".join(problems)
        )


def validate_prompts() -> None:
    prompts = prompt_registry.validate_all()
    logger.info(
        "Loaded %d prompts from %s: %s",
        len(prompts), prompt_registry.directory, ", ".join(p.label for p in prompts),
    )


async def validate_models() -> None:
    """Refuse to start with a missing model when configured to require them.

    Serving with the embedding model absent is what previously caused meaningless
    vectors to be written into the store while ingestion reported success.
    """
    availability = await ollama_client.check_models()
    if availability.ok:
        logger.info("Ollama models present: %s", ", ".join(availability.available))
        return

    message = (
        f"Ollama at {settings.OLLAMA_BASE_URL} is not usable: "
        + (availability.error or f"missing model(s): {', '.join(availability.missing)}")
        + ". Pull them with: "
        + " && ".join(f"ollama pull {m}" for m in availability.missing)
    )
    if settings.REQUIRE_MODELS_ON_STARTUP:
        raise UpstreamUnavailableError(message)
    logger.warning("%s (REQUIRE_MODELS_ON_STARTUP is false; continuing)", message)
