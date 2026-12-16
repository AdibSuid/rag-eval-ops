"""Reranking stage: assigns each fused candidate a calibrated 0..1 relevance and reorders.

The relevance score is what low-score abstention keys off, so it must be *absolute* (comparable
across queries), unlike RRF which is purely rank-based.

* `ScoreThresholdReranker` (default, deterministic, no model download):
      relevance = alpha * idf_weighted_term_coverage + (1 - alpha) * calibrated_dense_cosine
  IDF-weighted coverage asks "how much of the *informative* part of the query does this chunk
  contain?" — query terms unseen in the corpus carry the highest IDF, so questions about things
  the corpus never mentions score low. Dense cosine is mapped through the embedder's
  [similarity_floor, similarity_ceiling] range.
* `CrossEncoderReranker`: ONNX cross-encoder (fastembed, optional `rerank` extra); relevance is
  sigmoid(logit).
* `PassthroughReranker`: keeps RRF order, still annotates relevance (for A/B-ing the rerank stage).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from typing import Protocol

from rag_eval_ops.config import Settings
from rag_eval_ops.ingestion.indexer import bm25_text
from rag_eval_ops.schemas import RetrievedChunk
from rag_eval_ops.text import content_terms

log = logging.getLogger(__name__)

IdfLookup = Callable[[str], float]


class Reranker(Protocol):
    name: str

    def rerank(
        self, query: str, hits: list[RetrievedChunk], top_k: int
    ) -> list[RetrievedChunk]: ...


def idf_weighted_coverage(query: str, text: str, idf: IdfLookup) -> float:
    q_terms = content_terms(query)
    if not q_terms:
        return 0.0
    doc_terms = content_terms(text)
    total = sum(idf(t) for t in q_terms)
    if total <= 0:
        return 0.0
    return sum(idf(t) for t in q_terms if t in doc_terms) / total


def calibrate(value: float | None, floor: float, ceiling: float) -> float:
    if value is None or ceiling <= floor:
        return 0.0
    return min(1.0, max(0.0, (value - floor) / (ceiling - floor)))


class ScoreThresholdReranker:
    name = "threshold"

    def __init__(
        self,
        idf: IdfLookup,
        *,
        alpha: float = 0.7,
        dense_floor: float = 0.05,
        dense_ceiling: float = 0.55,
        min_score: float = 0.05,
    ) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        self.idf = idf
        self.alpha = alpha
        self.dense_floor = dense_floor
        self.dense_ceiling = dense_ceiling
        self.min_score = min_score

    def score(self, query: str, hit: RetrievedChunk) -> float:
        coverage = idf_weighted_coverage(query, bm25_text(hit.chunk), self.idf)
        dense = calibrate(hit.dense_score, self.dense_floor, self.dense_ceiling)
        return round(self.alpha * coverage + (1 - self.alpha) * dense, 6)

    def rerank(self, query: str, hits: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        for hit in hits:
            hit.rerank_score = self.score(query, hit)
        kept = [h for h in hits if h.relevance >= self.min_score]
        kept.sort(key=lambda h: (-h.relevance, -h.rrf_score, h.chunk_id))
        return kept[:top_k]


class PassthroughReranker(ScoreThresholdReranker):
    name = "none"

    def rerank(self, query: str, hits: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        for hit in hits:
            hit.rerank_score = self.score(query, hit)
        return hits[:top_k]


class CrossEncoderReranker:
    name = "cross_encoder"

    def __init__(self, model_name: str, min_score: float = 0.05) -> None:
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "RERANKER=cross_encoder requires the optional extra: "
                "pip install 'rag-eval-ops[rerank]'"
            ) from exc
        self._model = TextCrossEncoder(model_name=model_name)
        self.min_score = min_score

    def rerank(self, query: str, hits: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        if not hits:
            return []
        logits = list(self._model.rerank(query, [h.chunk.embedding_text() for h in hits]))
        for hit, logit in zip(hits, logits, strict=True):
            hit.rerank_score = round(1.0 / (1.0 + math.exp(-float(logit))), 6)
        kept = [h for h in hits if h.relevance >= self.min_score]
        kept.sort(key=lambda h: (-h.relevance, -h.rrf_score, h.chunk_id))
        return kept[:top_k]


def build_reranker(settings: Settings, idf: IdfLookup, floor: float, ceiling: float) -> Reranker:
    if settings.reranker == "cross_encoder":
        return CrossEncoderReranker(settings.cross_encoder_model, settings.rerank_min_score)
    cls = PassthroughReranker if settings.reranker == "none" else ScoreThresholdReranker
    return cls(idf, dense_floor=floor, dense_ceiling=ceiling, min_score=settings.rerank_min_score)
