"""Composition root: builds every runtime component from `Settings`.

Keeping construction in one place lets the API, the eval runner and the tests share the exact
same wiring, with dependencies (LLM, embedder, Qdrant location) swapped purely through settings.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import QdrantClient

from rag_eval_ops.agent.guardrails import Guardrails
from rag_eval_ops.agent.llm import LLMProvider, build_llm
from rag_eval_ops.agent.router import AgentRouter
from rag_eval_ops.agent.tools import CalculatorTool, DocLookupTool, MetricsSQLTool, ToolRegistry
from rag_eval_ops.config import Settings
from rag_eval_ops.embeddings import Embedder, build_embedder
from rag_eval_ops.ingestion.chunker import ChunkerConfig
from rag_eval_ops.ingestion.indexer import DualIndexer, IndexStats, build_qdrant_client
from rag_eval_ops.retrieval.hybrid import HybridRetriever
from rag_eval_ops.retrieval.reranker import Reranker, build_reranker
from rag_eval_ops.schemas import RetrievedChunk
from rag_eval_ops.service import CopilotService

log = logging.getLogger(__name__)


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

    def search(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Hybrid retrieve (dense + BM25 -> RRF) then rerank."""
        candidates = self.retriever.retrieve(query)
        return self.reranker.rerank(query, candidates, top_k or self.settings.rerank_top_k)

    def ingest_corpus(self, recreate: bool = True) -> IndexStats:
        corpus = Path(self.settings.corpus_dir)
        return self.indexer.ingest_paths([corpus], root=corpus, recreate=recreate)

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
        return reranker.rerank(query, retriever.retrieve(query), settings.rerank_top_k)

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
        service=CopilotService(router, settings),
    )
