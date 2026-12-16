"""FastAPI application: /health, /ingest, /query, /metrics."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import PlainTextResponse

from rag_eval_ops import __version__
from rag_eval_ops.agent.llm import LLMError
from rag_eval_ops.config import Settings, get_settings
from rag_eval_ops.container import Container, build_container
from rag_eval_ops.observability.tracing import setup_tracing, shutdown_tracing
from rag_eval_ops.schemas import (
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)

log = logging.getLogger("rag_eval_ops")


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=level.upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _resolve_ingest_paths(root: Path, requested: list[str] | None) -> list[Path]:
    """Restrict server-side ingestion to the corpus directory (prevents path traversal)."""
    if not requested:
        return [root]
    resolved: list[Path] = []
    for raw in requested:
        p = Path(raw)
        p = (p if p.is_absolute() else root / p).resolve()
        if not p.is_relative_to(root):
            raise HTTPException(status_code=400, detail=f"path outside corpus dir: {raw}")
        if not p.exists():
            raise HTTPException(status_code=404, detail=f"path not found: {raw}")
        resolved.append(p)
    return resolved


def create_app(settings: Settings | None = None, container: Container | None = None) -> FastAPI:
    settings = settings or get_settings()
    _configure_logging(settings.log_level)
    corpus_root = Path(settings.corpus_dir).resolve()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        setup_tracing(settings)
        c = container or build_container(settings)
        app.state.container = c
        app.state.ingest_lock = asyncio.Lock()
        if settings.auto_ingest_on_startup and not c.indexer.is_ready():
            log.info("Index empty or out of sync; ingesting %s", settings.corpus_dir)
            await asyncio.to_thread(c.ingest_corpus)
        yield
        c.close()
        shutdown_tracing()

    app = FastAPI(
        title="rag-eval-ops",
        version=__version__,
        description="Hybrid RAG + agentic copilot with evals, guardrails and observability.",
        lifespan=lifespan,
        # Traces target Phoenix, where the root span's input/output drive the trace table, so the
        # CHAIN span `copilot.query` is the root. FastAPI's native HTTP/operation spans would add
        # an UNKNOWN-kind root plus a /health trace every healthcheck interval.
        telemetry={"tracing": False, "operation_spans": False},
    )

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request, response: Response) -> HealthResponse:
        """Readiness: 200 when Qdrant is reachable and both indexes are populated and in sync,
        503 otherwise (so container healthchecks / load balancers see real readiness)."""
        c: Container = request.app.state.container
        components: dict[str, str] = {}
        status = "ok"
        try:
            dense = await asyncio.to_thread(c.indexer.dense_count)
            components["qdrant"] = "ok"
        except Exception as exc:  # health must never raise
            dense, status = 0, "degraded"
            components["qdrant"] = f"error: {type(exc).__name__}"
        sparse = len(c.indexer.bm25) if c.indexer.bm25 else 0
        components["bm25"] = "ok" if sparse else "empty"
        components["index_sync"] = "ok" if dense == sparse and sparse > 0 else "out_of_sync"
        components["embedder"] = c.embedder.name
        components["reranker"] = c.reranker.name
        if sparse == 0 or dense != sparse:
            status = "degraded"
        if status != "ok":
            response.status_code = 503
        return HealthResponse(
            status=status, version=__version__, components=components, indexed_chunks=sparse
        )

    @app.post("/ingest", response_model=IngestResponse)
    async def ingest(req: IngestRequest, request: Request) -> IngestResponse:
        c: Container = request.app.state.container
        async with request.app.state.ingest_lock:
            if req.documents:
                stats = await asyncio.to_thread(
                    c.indexer.ingest_inline, req.documents, req.recreate
                )
            else:
                paths = _resolve_ingest_paths(corpus_root, req.paths)
                stats = await asyncio.to_thread(
                    c.indexer.ingest_paths, paths, corpus_root, req.recreate
                )
        return IngestResponse(**stats.__dict__)

    @app.post("/query", response_model=QueryResponse)
    async def query(req: QueryRequest, request: Request) -> QueryResponse:
        c: Container = request.app.state.container
        try:
            return await c.service.query(req)
        except LLMError as exc:
            log.error("LLM unavailable: %s", exc)
            raise HTTPException(status_code=503, detail="LLM provider unavailable") from exc

    @app.get("/metrics", response_model=None)
    async def metrics(
        request: Request, format: str = Query("json", pattern="^(json|prometheus)$")
    ) -> dict | PlainTextResponse:
        """Rolling-window telemetry: latency P50/P95/P99, tokens, estimated cost, rates."""
        c: Container = request.app.state.container
        if format == "prometheus":
            return PlainTextResponse(c.telemetry.prometheus())
        return {
            **c.telemetry.summary(),
            "cache_backend": c.cache.backend,
            "corpus_version": c.indexer.corpus_version,
        }

    return app


def app_factory() -> FastAPI:
    """Uvicorn entrypoint: `uvicorn rag_eval_ops.main:app_factory --factory`."""
    return create_app()
