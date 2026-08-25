"""Ollama client for generation and embeddings.

Design rule: this module never invents output. If Ollama is unreachable, returns an
error, or is missing the configured model, the call raises
:class:`~app.exceptions.UpstreamUnavailableError`. A previous version returned the
prompt back as a fabricated "answer" and a SHA-256 hash as a fake embedding, which
produced confident wrong answers and permanently poisoned the vector store.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import httpx

from app.config import settings
from app.exceptions import UpstreamUnavailableError
from app.harness.retry import RetryController
from app.observability import semconv as sc
from app.observability.phoenix_tracing import (
    set_embedding_attributes,
    set_llm_attributes,
    set_prompt_template,
    span,
)

logger = logging.getLogger(__name__)

_RETRYABLE = (httpx.TransportError, httpx.TimeoutException)


@dataclass
class GenerationResult:
    text: str
    model: str
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_duration_ms: Optional[int] = None

    @property
    def total_tokens(self) -> Optional[int]:
        if self.prompt_tokens is None or self.completion_tokens is None:
            return None
        return self.prompt_tokens + self.completion_tokens


@dataclass
class ModelAvailability:
    available: List[str] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)
    reachable: bool = True
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.reachable and not self.missing


class OllamaClient:
    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        embed_model: Optional[str] = None,
    ) -> None:
        self.base_url = (base_url or settings.OLLAMA_BASE_URL).rstrip("/")
        self.model = model or settings.OLLAMA_LLM_MODEL
        self.embed_model = embed_model or settings.OLLAMA_EMBED_MODEL
        self._retry = RetryController(retry_on=_RETRYABLE)

    # ── internals ──────────────────────────────────────────────────────────
    async def _post(self, path: str, payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"

        async def _call() -> Dict[str, Any]:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(url, json=payload)
                if response.status_code >= 500:
                    raise httpx.TransportError(
                        f"Ollama returned {response.status_code} for {path}"
                    )
                if response.status_code != 200:
                    raise UpstreamUnavailableError(
                        f"Ollama rejected the request to {path} "
                        f"({response.status_code}): {response.text[:300]}"
                    )
                return response.json()

        try:
            return await self._retry.execute_with_retry(_call, label=f"ollama{path}")
        except UpstreamUnavailableError:
            raise
        except Exception as exc:
            raise UpstreamUnavailableError(
                f"Ollama is unreachable at {self.base_url} ({type(exc).__name__}: {exc}). "
                f"No answer can be produced without it."
            ) from exc

    # ── generation ─────────────────────────────────────────────────────────
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        *,
        span_name: str = "ollama.generate",
        prompt_meta: Optional[Any] = None,
        prompt_variables: Optional[Dict[str, Any]] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> GenerationResult:
        payload: Dict[str, Any] = {"model": self.model, "prompt": prompt, "stream": False}
        if system_prompt:
            payload["system"] = system_prompt
        if options:
            payload["options"] = options

        with span(span_name, sc.SpanKind.LLM, input_value=prompt) as llm_span:
            set_prompt_template(llm_span, prompt_meta, prompt_variables)
            data = await self._post("/api/generate", payload, settings.OLLAMA_REQUEST_TIMEOUT)
            text = (data.get("response") or "").strip()
            if not text:
                raise UpstreamUnavailableError(
                    f"Ollama model '{self.model}' returned an empty completion."
                )
            result = GenerationResult(
                text=text,
                model=self.model,
                prompt_tokens=data.get("prompt_eval_count"),
                completion_tokens=data.get("eval_count"),
                total_duration_ms=(data.get("total_duration") or 0) // 1_000_000 or None,
            )
            set_llm_attributes(
                llm_span,
                model=self.model,
                system_prompt=system_prompt,
                user_prompt=prompt,
                completion=result.text,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                invocation_parameters=options or {"stream": False},
            )
            return result

    async def stream_generate(self, prompt: str, system_prompt: Optional[str] = None):
        """Yield completion chunks. Used by the SSE chat route."""
        payload: Dict[str, Any] = {"model": self.model, "prompt": prompt, "stream": True}
        if system_prompt:
            payload["system"] = system_prompt
        url = f"{self.base_url}/api/generate"
        try:
            async with httpx.AsyncClient(timeout=settings.OLLAMA_REQUEST_TIMEOUT) as client:
                async with client.stream("POST", url, json=payload) as response:
                    if response.status_code != 200:
                        body = (await response.aread()).decode(errors="ignore")[:300]
                        raise UpstreamUnavailableError(
                            f"Ollama streaming failed ({response.status_code}): {body}"
                        )
                    import json as _json

                    async for line in response.aiter_lines():
                        if not line.strip():
                            continue
                        try:
                            chunk = _json.loads(line)
                        except ValueError:
                            continue
                        piece = chunk.get("response")
                        if piece:
                            yield piece
                        if chunk.get("done"):
                            break
        except UpstreamUnavailableError:
            raise
        except Exception as exc:
            raise UpstreamUnavailableError(
                f"Ollama streaming is unavailable at {self.base_url}: {exc}"
            ) from exc

    # ── embeddings ─────────────────────────────────────────────────────────
    async def embed(self, text: str) -> List[float]:
        vectors = await self.embed_batch([text])
        return vectors[0]

    async def embed_batch(self, texts: Sequence[str]) -> List[List[float]]:
        """Embed one or more texts. Raises rather than returning placeholder vectors."""
        if not texts:
            return []

        with span("ollama.embed", sc.SpanKind.EMBEDDING) as embed_span:
            set_embedding_attributes(
                embed_span,
                model=self.embed_model,
                texts=list(texts),
                dimensions=settings.EMBED_DIMENSIONS,
            )
            vectors = await self._embed_call(list(texts))

            if len(vectors) != len(texts):
                raise UpstreamUnavailableError(
                    f"Embedding model '{self.embed_model}' returned {len(vectors)} vectors "
                    f"for {len(texts)} inputs."
                )
            for vector in vectors:
                if not vector:
                    raise UpstreamUnavailableError(
                        f"Embedding model '{self.embed_model}' returned an empty vector."
                    )
                if len(vector) != settings.EMBED_DIMENSIONS:
                    raise UpstreamUnavailableError(
                        f"Embedding model '{self.embed_model}' returned {len(vector)} dimensions "
                        f"but the vector column expects {settings.EMBED_DIMENSIONS}. "
                        f"Set OLLAMA_EMBED_MODEL and EMBED_DIMENSIONS consistently."
                    )
            return vectors

    async def _embed_call(self, texts: List[str]) -> List[List[float]]:
        # Prefer the batch endpoint; fall back to the legacy single-input endpoint on
        # older Ollama builds. This is an API-compatibility fallback, not a
        # correctness fallback: both paths raise on failure.
        try:
            data = await self._post(
                "/api/embed",
                {"model": self.embed_model, "input": texts},
                settings.OLLAMA_EMBED_TIMEOUT,
            )
            embeddings = data.get("embeddings")
            if embeddings:
                return [list(map(float, e)) for e in embeddings]
        except UpstreamUnavailableError as exc:
            logger.debug("Batch embed endpoint unavailable (%s); using /api/embeddings.", exc)

        vectors: List[List[float]] = []
        for text in texts:
            data = await self._post(
                "/api/embeddings",
                {"model": self.embed_model, "prompt": text},
                settings.OLLAMA_EMBED_TIMEOUT,
            )
            vectors.append([float(x) for x in (data.get("embedding") or [])])
        return vectors

    # ── health ─────────────────────────────────────────────────────────────
    async def list_models(self) -> List[str]:
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(f"{self.base_url}/api/tags")
                response.raise_for_status()
                return [m.get("name", "") for m in response.json().get("models", [])]
        except Exception as exc:
            raise UpstreamUnavailableError(
                f"Cannot list Ollama models at {self.base_url}: {exc}"
            ) from exc

    async def check_models(self) -> ModelAvailability:
        """Report which configured models are present. Used at startup and by /health."""
        required = [self.model, self.embed_model]
        try:
            installed = await self.list_models()
        except UpstreamUnavailableError as exc:
            return ModelAvailability(reachable=False, missing=required, error=str(exc))

        def present(name: str) -> bool:
            base = name.split(":")[0]
            return any(i == name or i.split(":")[0] == base for i in installed)

        return ModelAvailability(
            available=[m for m in required if present(m)],
            missing=[m for m in required if not present(m)],
            reachable=True,
        )


ollama_client = OllamaClient()
