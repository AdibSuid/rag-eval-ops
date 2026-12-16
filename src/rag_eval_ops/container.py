"""Composition root: builds every runtime component from `Settings`.

Keeping construction in one place lets the API, the eval runner and the tests share the exact
same wiring, with dependencies (LLM, embedder, Qdrant location) swapped purely through settings.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

from opentelemetry import trace
from qdrant_client import QdrantClient

from rag_eval_ops.agent.guardrails import Guardrails
from rag_eval_ops.agent.llm import LLMProvider, build_llm
from rag_eval_ops.agent.router import AgentRouter
from rag_eval_ops.agent.tools import CalculatorTool, DocLookupTool, MetricsSQLTool, ToolRegistry
from rag_eval_ops.config import Settings
from rag_eval_ops.embeddings import Embedder, build_embedder
from rag_eval_ops.ingestion.chunker import ChunkerConfig
from rag_eval_ops.ingestion.indexer import DualIndexer, IndexStats, build_qdrant_client
from rag_eval_ops.observability.cache import ResponseCache, build_cache
from rag_eval_ops.observability.telemetry import TelemetryRecorder
from rag_eval_ops.retrieval.hybrid import HybridRetriever
from rag_eval_ops.retrieval.reranker import Reranker, build_reranker
from rag_eval_ops.schemas import RetrievedChunk
from rag_eval_ops.service import CopilotService

log = logging.getLogger(__name__)
tracer = trace.get_tracer("rag_eval_ops.retrieval")


def cache_namespace(
    settings: Settings,
    indexer: DualIndexer,
    llm: LLMProvider,
    router: AgentRouter,
    reranker: Reranker,
) -> str:
    """Cache entries are valid only for this corpus + model + prompt + answer-shaping config."""
    fingerprint = "|".join(
        [
            indexer.corpus_version,
            llm.model,
            hashlib.sha256(router.system_prompt.encode()).hexdigest()[:12],
            reranker.name,
            str(settings.rerank_top_k),
            str(settings.abstain_threshold),
            str(settings.agent_max_steps),
        ]
    )
    return hashlib.sha256(fingerprint.encode()).hexdigest()[:16]


@dataclass
class Container:
    settings: Settings
    embedder: Embedder
    qdrant: QdrantClient
    indexer: DualIndexer
    retriever: HybridRetriever
    reranker: Reranker
    llm: LLMProvider
    tools: ToolRegistry
    guardrails: Guardrails
    router: AgentRouter
    service: CopilotService
    cache: ResponseCache
    telemetry: TelemetryRecorder

    def search(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Hybrid retrieve (dense + BM25 -> RRF) then rerank."""
        candidates = self.retriever.retrieve(query)
        return self.reranker.rerank(query, candidates, top_k or self.settings.rerank_top_k)

    def ingest_corpus(self, recreate: bool = True) -> IndexStats:
        corpus = Path(self.settings.corpus_dir)
        return self.indexer.ingest_paths([corpus], root=corpus, recreate=recreate)

    def cache_namespace(self) -> str:
        return cache_namespace(self.settings, self.indexer, self.llm, self.router, self.reranker)

    def close(self) -> None:
        try:
            self.qdrant.close()
        except Exception:  # pragma: no cover - best effort
            log.debug("qdrant close failed", exc_info=True)


def build_container(
    settings: Settings,
    *,
    embedder: Embedder | None = None,
    qdrant: QdrantClient | None = None,
    llm: LLMProvider | None = None,
) -> Container:
    Path(settings.data_dir).mkdir(parents=True, exist_ok=True)
    embedder = embedder or build_embedder(settings)
    qdrant = qdrant or build_qdrant_client(settings)
    indexer = DualIndexer(
        qdrant,
        embedder,
        settings.qdrant_collection,
        settings.bm25_index_path,
        ChunkerConfig(
            max_chars=settings.chunk_max_chars,
            overlap_chars=settings.chunk_overlap_chars,
            min_chars=settings.chunk_min_chars,
        ),
    )
    retriever = HybridRetriever(
        indexer,
        dense_top_k=settings.retrieval_dense_top_k,
        sparse_top_k=settings.retrieval_sparse_top_k,
        rrf_k=settings.rrf_k,
        dense_weight=settings.rrf_dense_weight,
        sparse_weight=settings.rrf_sparse_weight,
    )

    def idf(term: str) -> float:
        return indexer.bm25.idf(term) if indexer.bm25 else 1.0

    reranker = build_reranker(settings, idf, embedder.similarity_floor, embedder.similarity_ceiling)

    def search(query: str) -> list[RetrievedChunk]:
        candidates = retriever.retrieve(query)
        with tracer.start_as_current_span("rerank") as span:
            span.set_attribute("openinference.span.kind", "RERANKER")
            span.set_attribute("reranker.query", query)
            span.set_attribute("reranker.model_name", reranker.name)
            span.set_attribute("reranker.top_k", settings.rerank_top_k)
            ranked = reranker.rerank(query, candidates, settings.rerank_top_k)
            for i, h in enumerate(ranked):
                span.set_attribute(f"reranker.output_documents.{i}.document.id", h.chunk_id)
                span.set_attribute(f"reranker.output_documents.{i}.document.score", h.relevance)
        return ranked

    tools = ToolRegistry(
        [DocLookupTool(search), MetricsSQLTool(settings.metrics_db_path), CalculatorTool()]
    )
    guardrails = Guardrails(
        injection_threshold=settings.injection_threshold,
        abstain_threshold=settings.abstain_threshold,
        max_question_chars=settings.max_question_chars,
    )
    llm = llm or build_llm(settings)
    router = AgentRouter(
        llm,
        tools,
        guardrails,
        max_steps=settings.agent_max_steps,
        temperature=settings.llm_temperature,
        max_output_tokens=settings.llm_max_output_tokens,
    )
    cache = build_cache(settings)
    telemetry = TelemetryRecorder(settings.telemetry_db_path, window=settings.telemetry_window)
    service = CopilotService(
        router,
        settings,
        cache=cache,
        telemetry=telemetry,
        embed=embedder.embed_query,
        namespace=lambda: cache_namespace(settings, indexer, llm, router, reranker),
    )
    return Container(
        settings=settings,
        embedder=embedder,
        qdrant=qdrant,
        indexer=indexer,
        retriever=retriever,
        reranker=reranker,
        llm=llm,
        tools=tools,
        guardrails=guardrails,
        router=router,
        service=service,
        cache=cache,
        telemetry=telemetry,
    )
