"""Application configuration.

All settings are environment-overridable. Values that are lists are expressed as
comma-separated strings so they can be supplied from a plain .env file, and are
exposed as parsed tuples through properties.
"""
from functools import lru_cache
from pathlib import Path
from typing import Tuple

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", case_sensitive=True)

    # ── Application ────────────────────────────────────────────────────────
    APP_NAME: str = "Document Search Platform API"
    APP_VERSION: str = "2.0.0"
    ENVIRONMENT: str = "development"
    LOG_LEVEL: str = "info"
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # ── Database ───────────────────────────────────────────────────────────
    POSTGRES_USER: str = "postgres"
    POSTGRES_PASSWORD: str = "postgres"
    POSTGRES_DB: str = "document_search"
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5434
    DATABASE_URL: str = "postgresql+asyncpg://postgres:postgres@localhost:5434/document_search"
    DB_POOL_SIZE: int = 10
    DB_MAX_OVERFLOW: int = 20
    DB_POOL_TIMEOUT: int = 30

    # ── Ollama ─────────────────────────────────────────────────────────────
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_LLM_MODEL: str = "llama3.2"
    OLLAMA_EMBED_MODEL: str = "nomic-embed-text"
    OLLAMA_REQUEST_TIMEOUT: float = 120.0
    OLLAMA_EMBED_TIMEOUT: float = 60.0
    EMBED_DIMENSIONS: int = 768
    #: Fail startup when the configured Ollama models are not present. Prevents the
    #: platform from silently indexing meaningless vectors.
    REQUIRE_MODELS_ON_STARTUP: bool = True

    # ── Observability ──────────────────────────────────────────────────────
    TRACING_ENABLED: bool = True
    PHOENIX_COLLECTOR_ENDPOINT: str = "http://localhost:6006"
    PHOENIX_PROJECT_NAME: str = "document-search-platform"
    OTEL_EXPORTER_OTLP_ENDPOINT: str = "http://localhost:4317"
    #: Use a batching span processor. Only disable for local debugging.
    OTEL_USE_BATCH_PROCESSOR: bool = True

    # ── Security ───────────────────────────────────────────────────────────
    AUTH_ENABLED: bool = True
    #: Comma-separated API keys accepted in the X-API-Key header.
    API_KEYS: str = ""
    #: Comma-separated allowed CORS origins. Never "*" when credentials are allowed.
    CORS_ORIGINS: str = "http://localhost:3005,http://localhost:8080"
    CORS_ALLOW_CREDENTIALS: bool = False

    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_DEFAULT: str = "120/minute"
    RATE_LIMIT_CHAT: str = "20/minute"
    RATE_LIMIT_INGEST: str = "10/minute"
    RATE_LIMIT_SEARCH: str = "60/minute"

    # ── Ingestion ──────────────────────────────────────────────────────────
    RAW_DATA_DIR: str = str(BASE_DIR / "data" / "raw")
    MAX_UPLOAD_BYTES: int = 50 * 1024 * 1024
    ALLOWED_UPLOAD_EXTENSIONS: str = ".pdf,.md,.txt,.docx,.html"
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 64

    # ── Retrieval ──────────────────────────────────────────────────────────
    SIMILARITY_TOP_K: int = 8
    RERANK_TOP_N: int = 5
    #: Minimum cosine similarity (0..1) for a chunk to count as evidence. Replaces
    #: the previous keyword-overlap gate, which discarded correct semantic matches.
    #: The right value depends on the embedding model and corpus: nomic-embed-text
    #: has a high similarity floor, so unrelated text still scores around 0.45 while
    #: genuinely relevant passages score 0.65+. 0.60 was chosen by
    #: evaluation/tune_threshold.py: it is the highest-precision threshold that
    #: still silences unanswerable queries at 0.947 page recall.
    SIMILARITY_THRESHOLD: float = 0.60

    # ── Agents ─────────────────────────────────────────────────────────────
    #: "crewai" runs the real multi-agent crew. "deterministic" runs the
    #: non-agentic fallback chain. The engine actually used is always reported
    #: in the API response and on the trace span.
    AGENT_ENGINE: str = "crewai"
    CREW_MAX_ITER: int = 3
    #: Per-step budgets. A four-agent crew on a local 3B model is slow; these are
    #: sized for that. Lower them when pointing at a hosted model.
    #: CrewAI's native function-calling path builds its own OpenAI-compatible
    #: client and ignores the configured Ollama provider, so with a local model it
    #: stalls trying to reach api.openai.com. Text-based (ReAct) tool prompting is
    #: also far more reliable on small local models. Enable only against a hosted
    #: model with solid native tool support.
    CREW_NATIVE_TOOL_CALLING: bool = False
    STEP_TIMEOUT_LLM: float = 180.0
    STEP_TIMEOUT_RETRIEVAL: float = 120.0
    CREW_TIMEOUT_SECONDS: float = 600.0
    #: When the crew errors or times out, run the deterministic chain instead of
    #: failing the request. The engine actually used is always reported to the
    #: caller and on the span - this is a visible degradation, not a silent one.
    CREW_FALLBACK_TO_DETERMINISTIC: bool = True
    ENABLE_QUERY_REWRITE: bool = True
    PIPELINE_TIMEOUT_SECONDS: float = 700.0
    MAX_RETRIES: int = 2
    PROMPTS_DIR: str = str(BASE_DIR / "prompts")

    # ── Guardrails ─────────────────────────────────────────────────────────
    INPUT_MAX_CHARACTERS: int = 4096
    #: Mask PII in returned source chunks as well as in the answer.
    PII_MASK_SOURCES: bool = True
    #: When the model answers without citing anything, append a provenance footer
    #: built from the chunks that were actually retrieved. Small local models cite
    #: inconsistently, and an uncited answer hides which document it came from.
    APPEND_SOURCES_IF_UNCITED: bool = True

    # ── Derived ────────────────────────────────────────────────────────────
    @property
    def api_keys(self) -> Tuple[str, ...]:
        return tuple(k.strip() for k in self.API_KEYS.split(",") if k.strip())

    @property
    def cors_origins(self) -> Tuple[str, ...]:
        return tuple(o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip())

    @property
    def allowed_extensions(self) -> Tuple[str, ...]:
        return tuple(e.strip().lower() for e in self.ALLOWED_UPLOAD_EXTENSIONS.split(",") if e.strip())

    @property
    def raw_data_path(self) -> Path:
        return Path(self.RAW_DATA_DIR).resolve()

    @property
    def prompts_path(self) -> Path:
        return Path(self.PROMPTS_DIR).resolve()

    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT.lower() in {"production", "prod"}


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
