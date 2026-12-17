"""Typed application settings loaded from environment variables / `.env`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# USD per 1M tokens, paid tier (output includes thinking tokens). Estimates only: taken from
# https://ai.google.dev/gemini-api/docs/pricing on 2026-12-17; re-check before relying on them.
DEFAULT_MODEL_PRICING: dict[str, dict[str, float]] = {
    "gemini-3.5-flash-lite": {"input": 0.30, "output": 2.50},
    "gemini-3.1-flash-lite": {"input": 0.25, "output": 1.50},
    # Legacy: no longer available to new API keys.
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
    "gemini-2.5-flash-lite": {"input": 0.10, "output": 0.40},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00},
    "heuristic-extractive-v1": {"input": 0.0, "output": 0.0},
    "scripted": {"input": 0.0, "output": 0.0},
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- App -----------------------------------------------------------------
    app_env: Literal["dev", "test", "prod"] = "dev"
    log_level: str = "INFO"
    auto_ingest_on_startup: bool = True

    # --- LLM -----------------------------------------------------------------
    # "gemini" = real Google Gemini API; "heuristic" = deterministic offline extractive policy
    # (used for CI eval baselines and running the stack without an API key).
    llm_provider: Literal["gemini", "heuristic"] = "gemini"
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_fallback_model: str | None = "gemini-3.1-flash-lite"
    llm_temperature: float = 0.0
    llm_max_output_tokens: int = 1024
    llm_timeout_s: float = 30.0
    llm_max_retries: int = 2
    llm_retry_base_delay_s: float = 0.5
    # Client-side cap on requests per minute, per model. None = unlimited. Set it just under
    # your quota (e.g. 14 for a free-tier key's 15 RPM) so bursts don't fall back on 429s.
    llm_max_rpm: int | None = Field(default=None, ge=1)
    # None = model default. 0 disables thinking on Flash models (cheaper/faster routing).
    gemini_thinking_budget: int | None = None

    # --- Embeddings ------------------------------------------------------------
    embedding_provider: Literal["gemini", "hashing"] = "gemini"
    gemini_embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768

    # --- Vector store / indexes -------------------------------------------------
    # ":memory:" runs Qdrant in-process (tests/offline); otherwise an http(s) URL.
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = "rag_eval_ops"
    data_dir: Path = Path(".data")
    corpus_dir: Path = Path("data/corpus")

    # --- Chunking ----------------------------------------------------------------
    chunk_max_chars: int = 1200
    chunk_overlap_chars: int = 150
    chunk_min_chars: int = 40

    # --- Retrieval ---------------------------------------------------------------
    retrieval_dense_top_k: int = 20
    retrieval_sparse_top_k: int = 20
    rrf_k: int = 60
    rrf_dense_weight: float = 1.0
    rrf_sparse_weight: float = 1.0
    reranker: Literal["threshold", "cross_encoder", "none"] = "threshold"
    cross_encoder_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    rerank_top_k: int = 5
    rerank_min_score: float = 0.05

    # --- Agent / guardrails -------------------------------------------------------
    agent_max_steps: int = Field(default=4, ge=1, le=8)
    abstain_threshold: float = 0.30
    injection_threshold: float = 0.8
    max_question_chars: int = 2000

    # --- Cache --------------------------------------------------------------------
    cache_backend: Literal["sqlite", "redis", "none"] = "sqlite"
    redis_url: str = "redis://localhost:6379/0"
    cache_ttl_s: int = 3600
    cache_semantic_threshold: float = 0.95
    cache_max_semantic_candidates: int = 500

    # --- Observability ---------------------------------------------------------------
    tracing_enabled: bool = True
    otel_service_name: str = "rag-eval-ops"
    # Phoenix accepts OTLP/HTTP on its UI port at /v1/traces.
    otel_exporter_otlp_endpoint: str = "http://localhost:6006/v1/traces"
    # For auth-enabled Phoenix (self-hosted with PHOENIX_ENABLE_AUTH or Phoenix Cloud).
    phoenix_api_key: SecretStr | None = None
    telemetry_window: int = 1000
    model_pricing: dict[str, dict[str, float]] = Field(
        default_factory=lambda: dict(DEFAULT_MODEL_PRICING)
    )

    @model_validator(mode="after")
    def _check_overlap(self) -> Settings:
        if self.chunk_overlap_chars >= self.chunk_max_chars:
            raise ValueError("chunk_overlap_chars must be smaller than chunk_max_chars")
        return self

    # Derived paths ----------------------------------------------------------------
    @property
    def bm25_index_path(self) -> Path:
        return self.data_dir / "bm25_index.json"

    @property
    def metrics_db_path(self) -> Path:
        return self.data_dir / "ops_metrics.db"

    @property
    def cache_sqlite_path(self) -> Path:
        return self.data_dir / "response_cache.db"

    @property
    def telemetry_db_path(self) -> Path:
        return self.data_dir / "telemetry.db"

    def require_gemini_key(self) -> str:
        if self.gemini_api_key is None or not self.gemini_api_key.get_secret_value().strip():
            raise RuntimeError(
                "GEMINI_API_KEY is required when LLM_PROVIDER=gemini or EMBEDDING_PROVIDER=gemini. "
                "Set it in .env, or use LLM_PROVIDER=heuristic / EMBEDDING_PROVIDER=hashing "
                "for the offline stack."
            )
        return self.gemini_api_key.get_secret_value()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
