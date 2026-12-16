"""Shared fixtures. Everything here runs offline: in-process Qdrant, hashing embedder, and
deterministic (scripted or heuristic) LLM providers. No network, no API keys."""

from __future__ import annotations

from pathlib import Path

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from rag_eval_ops.config import Settings
from rag_eval_ops.container import Container, build_container
from rag_eval_ops.observability.tracing import setup_tracing
from rag_eval_ops.schemas import InlineDocument

REPO_ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = REPO_ROOT / "data" / "corpus"


def make_settings(tmp_path: Path, **overrides: object) -> Settings:
    base: dict[str, object] = {
        "_env_file": None,
        "app_env": "test",
        "qdrant_url": ":memory:",
        "embedding_provider": "hashing",
        "embedding_dim": 256,
        "llm_provider": "heuristic",
        "gemini_api_key": None,
        "data_dir": tmp_path / ".data",
        "corpus_dir": CORPUS_DIR,
        "cache_backend": "sqlite",
        "tracing_enabled": False,
        "auto_ingest_on_startup": True,
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


@pytest.fixture
def offline_settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


MINI_DOCS = [
    InlineDocument(
        source="payments.md",
        content=(
            "# Payments Service\n\n## Retries\n\nThe payments worker retries failed charges three "
            "times with exponential backoff. The zebra-7 reconciliation job runs hourly.\n\n"
            "## Refunds\n\nRefunds are processed within 5 business days and require a ticket.\n"
        ),
    ),
    InlineDocument(
        source="search.md",
        content=(
            "# Search Service\n\n## Indexing\n\nThe search indexer rebuilds the catalog index "
            "nightly. Index rebuilds take about 40 minutes.\n\n## Ranking\n\nRanking uses a "
            "learning-to-rank model retrained weekly on click logs.\n"
        ),
    ),
    InlineDocument(
        source="auth.md",
        content=(
            "# Auth Service\n\n## Sessions\n\nUser sessions expire after 12 hours of inactivity. "
            "Refresh tokens are rotated on every use.\n\n## MFA\n\nMulti-factor authentication is "
            "required for all administrator accounts.\n"
        ),
    ),
]


@pytest.fixture
def mini_container(offline_settings: Settings) -> Container:
    c = build_container(offline_settings)
    c.indexer.ingest_inline(MINI_DOCS)
    yield c
    c.close()


@pytest.fixture(scope="session")
def corpus_container(tmp_path_factory: pytest.TempPathFactory) -> Container:
    """The real sample corpus indexed once per session (read-only use in tests)."""
    settings = make_settings(tmp_path_factory.mktemp("corpus"))
    c = build_container(settings)
    c.ingest_corpus()
    yield c
    c.close()


@pytest.fixture(scope="session")
def span_exporter(tmp_path_factory: pytest.TempPathFactory) -> InMemorySpanExporter:
    """Installs the (process-global, set-once) tracer provider with an in-memory exporter."""
    exporter = InMemorySpanExporter()
    provider = setup_tracing(make_settings(tmp_path_factory.mktemp("otel")), exporter=exporter)
    assert provider is not None
    return exporter
