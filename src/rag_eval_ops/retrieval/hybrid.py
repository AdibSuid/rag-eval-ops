"""Hybrid retrieval: Qdrant dense search + BM25 sparse search fused with Reciprocal Rank Fusion.

RRF (Cormack et al., 2009):  score(d) = sum_i  w_i / (k + rank_i(d)),  ranks are 1-based.
Documents absent from a list contribute nothing for that list. Ties break on chunk_id so the
output order is fully deterministic.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from opentelemetry import trace
from qdrant_client.http.exceptions import ApiException, ResponseHandlingException

from rag_eval_ops.ingestion.indexer import DualIndexer
from rag_eval_ops.schemas import Chunk, RetrievedChunk

log = logging.getLogger(__name__)
tracer = trace.get_tracer("rag_eval_ops.retrieval")


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[str]],
    *,
    k: int = 60,
    weights: Sequence[float] | None = None,
    top_n: int | None = None,
) -> list[tuple[str, float]]:
    """Fuse ranked id lists. Returns [(id, fused_score)] sorted by score desc, id asc."""
    if k < 0:
        raise ValueError("k must be >= 0")
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    if len(weights) != len(ranked_lists):
        raise ValueError("weights must align with ranked_lists")

    scores: dict[str, float] = {}
    for ranking, weight in zip(ranked_lists, weights, strict=True):
        seen: set[str] = set()
        for rank, doc_id in enumerate(ranking, start=1):
            if doc_id in seen:  # a list should not vote twice for the same doc
                continue
            seen.add(doc_id)
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + rank)

    fused = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return fused[:top_n] if top_n is not None else fused


class HybridRetriever:
    def __init__(
        self,
        indexer: DualIndexer,
        *,
        dense_top_k: int = 20,
        sparse_top_k: int = 20,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
    ) -> None:
        self.indexer = indexer
        self.dense_top_k = dense_top_k
        self.sparse_top_k = sparse_top_k
        self.rrf_k = rrf_k
        self.weights = (dense_weight, sparse_weight)

    def dense_search(self, query: str) -> list[tuple[Chunk, float]]:
        client, collection = self.indexer.client, self.indexer.collection
        try:
            if not client.collection_exists(collection):
                return []
            vector = self.indexer.embedder.embed_query(query)
            points = client.query_points(
                collection, query=vector, limit=self.dense_top_k, with_payload=True
            ).points
        except (ApiException, ResponseHandlingException, OSError, TimeoutError) as exc:
            # Degrade to BM25-only rather than failing the whole lookup; /health reports 503.
            log.error("Qdrant dense search failed, serving sparse results only: %s", exc)
            trace.get_current_span().set_attribute("retrieval.dense_error", type(exc).__name__)
            return []
        return [(Chunk.model_validate(p.payload), float(p.score)) for p in points]

    def sparse_search(self, query: str) -> list[tuple[Chunk, float]]:
        bm25 = self.indexer.bm25
        return bm25.search(query, self.sparse_top_k) if bm25 else []

    def retrieve(self, query: str, top_n: int | None = None) -> list[RetrievedChunk]:
        with tracer.start_as_current_span("retrieval.hybrid") as span:
            span.set_attribute("openinference.span.kind", "RETRIEVER")
            span.set_attribute("input.value", query)
            results = self._retrieve(query, top_n)
            span.set_attribute("retrieval.candidates", len(results))
            for i, h in enumerate(results[:10]):
                prefix = f"retrieval.documents.{i}.document"
                span.set_attribute(f"{prefix}.id", h.chunk_id)
                span.set_attribute(f"{prefix}.score", h.rrf_score)
                span.set_attribute(
                    f"{prefix}.metadata", f"dense_rank={h.dense_rank} sparse_rank={h.sparse_rank}"
                )
            return results

    def _retrieve(self, query: str, top_n: int | None) -> list[RetrievedChunk]:
        dense = self.dense_search(query)
        sparse = self.sparse_search(query)

        by_id: dict[str, RetrievedChunk] = {}
        for rank, (chunk, score) in enumerate(dense, start=1):
            by_id[chunk.chunk_id] = RetrievedChunk(chunk=chunk, dense_score=score, dense_rank=rank)
        for rank, (chunk, score) in enumerate(sparse, start=1):
            hit = by_id.setdefault(chunk.chunk_id, RetrievedChunk(chunk=chunk))
            hit.sparse_score, hit.sparse_rank = score, rank

        fused = reciprocal_rank_fusion(
            [[c.chunk_id for c, _ in dense], [c.chunk_id for c, _ in sparse]],
            k=self.rrf_k,
            weights=self.weights,
            top_n=top_n,
        )
        results = []
        for chunk_id, score in fused:
            hit = by_id[chunk_id]
            hit.rrf_score = score
            results.append(hit)
        return results
