from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import errors as genai_errors

from rag_eval_ops.container import Container
from rag_eval_ops.embeddings import GeminiEmbedder, HashingEmbedder, cosine, retry_after_s
from rag_eval_ops.ingestion.indexer import BM25Index
from rag_eval_ops.retrieval.hybrid import reciprocal_rank_fusion
from rag_eval_ops.retrieval.reranker import (
    PassthroughReranker,
    ScoreThresholdReranker,
    calibrate,
    idf_weighted_coverage,
)
from rag_eval_ops.schemas import InlineDocument

# ----------------------------------------------------------------------------- RRF math


def test_rrf_exact_scores_and_order() -> None:
    fused = dict(reciprocal_rank_fusion([["a", "b", "c"], ["c", "a", "d"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["c"] == pytest.approx(1 / 63 + 1 / 61)
    assert fused["b"] == pytest.approx(1 / 62)
    assert fused["d"] == pytest.approx(1 / 63)
    order = [d for d, _ in reciprocal_rank_fusion([["a", "b", "c"], ["c", "a", "d"]], k=60)]
    assert order == ["a", "c", "b", "d"]


def test_rrf_weights_shift_the_ranking() -> None:
    lists = [["x", "y"], ["y", "x"]]
    assert reciprocal_rank_fusion(lists, k=1, weights=[1.0, 1.0])[0][1] == pytest.approx(
        1 / 2 + 1 / 3
    )
    assert reciprocal_rank_fusion(lists, k=1, weights=[1.0, 3.0])[0][0] == "y"
    assert reciprocal_rank_fusion(lists, k=1, weights=[3.0, 1.0])[0][0] == "x"


def test_rrf_ties_break_deterministically_by_id() -> None:
    fused = reciprocal_rank_fusion([["b", "a"], ["a", "b"]], k=60)
    assert [d for d, _ in fused] == ["a", "b"]
    assert fused[0][1] == pytest.approx(fused[1][1])


def test_rrf_duplicates_within_a_list_vote_once() -> None:
    fused = dict(reciprocal_rank_fusion([["a", "a", "b"]], k=0))
    assert fused == {"a": pytest.approx(1.0), "b": pytest.approx(1 / 3)}


def test_rrf_edge_cases() -> None:
    assert reciprocal_rank_fusion([[], []]) == []
    assert len(reciprocal_rank_fusion([["a", "b", "c"]], top_n=2)) == 2
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], weights=[1.0, 2.0])
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], k=-1)


# ----------------------------------------------------------------------------- embedder / BM25


def test_hashing_embedder_is_deterministic_and_normalized() -> None:
    emb = HashingEmbedder(dim=256)
    v1 = emb.embed_query("rollback the checkout deploy")
    assert v1 == HashingEmbedder(dim=256).embed_query("rollback the checkout deploy")
    assert math.isclose(sum(x * x for x in v1), 1.0, rel_tol=1e-5)
    related = emb.embed_query("how do I roll back a checkout deployment")
    unrelated = emb.embed_query("sessions expire after twelve hours")
    assert cosine(v1, related) > cosine(v1, unrelated)


def test_bm25_persistence_round_trip(mini_container: Container, tmp_path) -> None:
    bm25 = mini_container.indexer.bm25
    assert bm25 is not None
    path = tmp_path / "bm25.json"
    bm25.save(path)
    loaded = BM25Index.load(path)
    assert loaded is not None
    assert loaded.corpus_version == bm25.corpus_version
    q = "how often is the ranking model retrained"
    assert [(c.chunk_id, s) for c, s in loaded.search(q, 5)] == [
        (c.chunk_id, s) for c, s in bm25.search(q, 5)
    ]
    assert BM25Index.load(tmp_path / "missing.json") is None


def test_bm25_ignores_zero_score_docs(mini_container: Container) -> None:
    bm25 = mini_container.indexer.bm25
    assert bm25.search("zebra-7", 10)[0][0].doc_id == "payments"
    assert bm25.search("quantum entanglement", 10) == []


# ----------------------------------------------------------------------------- hybrid retriever


def test_hybrid_annotates_ranks_and_fuses_with_rrf(mini_container: Container) -> None:
    hits = mini_container.retriever.retrieve("zebra-7 reconciliation job")
    top = hits[0]
    assert top.chunk.doc_id == "payments"
    assert top.sparse_rank == 1 and top.dense_rank is not None
    expected = 0.0
    for rank in (top.dense_rank, top.sparse_rank):
        expected += 1.0 / (mini_container.retriever.rrf_k + rank)
    assert top.rrf_score == pytest.approx(expected)
    assert [h.rrf_score for h in hits] == sorted((h.rrf_score for h in hits), reverse=True)


def test_dense_only_candidates_still_fused(mini_container: Container) -> None:
    # No lexical overlap with any doc -> BM25 empty, dense still returns candidates.
    hits = mini_container.retriever.retrieve("xylophone")
    assert hits and all(h.sparse_rank is None for h in hits)


def test_dense_outage_degrades_to_bm25(mini_container: Container, monkeypatch) -> None:
    from qdrant_client.http.exceptions import ResponseHandlingException

    def down(*args, **kwargs):
        raise ResponseHandlingException(ConnectionError("qdrant unreachable"))

    monkeypatch.setattr(mini_container.qdrant, "query_points", down)
    hits = mini_container.retriever.retrieve("zebra-7 reconciliation job")
    assert hits and hits[0].chunk.doc_id == "payments"
    assert all(h.dense_rank is None and h.sparse_rank is not None for h in hits)


def test_incremental_ingest_replaces_document_chunks(mini_container: Container) -> None:
    indexer = mini_container.indexer
    before = len(indexer.bm25)
    indexer.ingest_inline(
        [InlineDocument(source="auth.md", content="# Auth Service\n\n## Sessions\n\nOne chunk.")],
        recreate=False,
    )
    assert len(indexer.bm25) == before - 1  # auth.md went from 2 chunks to 1
    assert indexer.dense_count() == len(indexer.bm25)
    assert indexer.is_ready()


def test_duplicate_chunk_ids_rejected(mini_container: Container) -> None:
    doc = InlineDocument(source="dup.md", content="# D\n\ntext body here")
    with pytest.raises(ValueError, match="Duplicate"):
        mini_container.indexer.ingest_inline([doc, doc])


# ----------------------------------------------------------------------------- reranker


def test_idf_weighted_coverage_and_calibration() -> None:
    idf = {"rollback": 2.0, "canary": 1.0}.get
    assert idf_weighted_coverage("rollback canary", "the canary failed", lambda t: idf(t, 1.0)) == (
        pytest.approx(1.0 / 3.0)
    )
    assert idf_weighted_coverage("", "anything", lambda t: 1.0) == 0.0
    assert calibrate(0.30, 0.05, 0.55) == pytest.approx(0.5)
    assert calibrate(None, 0.0, 1.0) == 0.0
    assert calibrate(5.0, 0.0, 1.0) == 1.0


def test_threshold_reranker_filters_and_orders(mini_container: Container) -> None:
    idf = mini_container.indexer.bm25.idf
    reranker = ScoreThresholdReranker(idf, min_score=0.3)
    candidates = mini_container.retriever.retrieve("how long until refunds are processed")
    ranked = reranker.rerank("how long until refunds are processed", candidates, top_k=3)
    assert ranked[0].chunk.section.endswith("Refunds")
    assert all(0.0 <= h.relevance <= 1.0 for h in ranked)
    assert all(h.relevance >= 0.3 for h in ranked)
    assert [h.relevance for h in ranked] == sorted((h.relevance for h in ranked), reverse=True)


def test_unknown_terms_lower_relevance(mini_container: Container) -> None:
    search = mini_container.search
    answerable = search("When do user sessions expire?")
    unanswerable = search("What is the parental leave entitlement for contractors?")
    assert answerable and answerable[0].chunk.doc_id == "auth"
    top_unanswerable = unanswerable[0].relevance if unanswerable else 0.0
    assert answerable[0].relevance > top_unanswerable + 0.3


def test_passthrough_reranker_keeps_rrf_order(mini_container: Container) -> None:
    candidates = mini_container.retriever.retrieve("index rebuild")
    order = [h.chunk_id for h in candidates]
    out = PassthroughReranker(mini_container.indexer.bm25.idf).rerank(
        "index rebuild", candidates, 10
    )
    assert [h.chunk_id for h in out] == order[:10]
    assert all(h.rerank_score is not None for h in out)


# ----------------------------------------------------------------------------- real corpus


@pytest.mark.parametrize(
    ("question", "expected_doc"),
    [
        ("What CPU utilization does autoscaling target?", "capacity-planning-guide"),
        ("How quickly must a SEV1 be acknowledged?", "incident-response-runbook"),
        ("How often are database passwords rotated?", "access-control-and-secrets"),
        ("What is the availability SLO for checkout-api?", "slo-and-error-budgets"),
        ("What triggers an automatic canary rollback?", "deployment-and-rollback"),
    ],
)
def test_corpus_top_hit(corpus_container: Container, question: str, expected_doc: str) -> None:
    hits = corpus_container.search(question)
    assert hits[0].chunk.doc_id == expected_doc


# ----------------------------------------------------------------------------- Gemini embedder


def quota_error(retry_delay: str | None) -> genai_errors.ClientError:
    details: list[dict[str, Any]] = [{"@type": "type.googleapis.com/google.rpc.Help"}]
    if retry_delay is not None:
        details.append(
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_delay}
        )
    body = {
        "error": {
            "code": 429,
            "message": "quota",
            "status": "RESOURCE_EXHAUSTED",
            "details": details,
        }
    }
    return genai_errors.ClientError(429, body)


def test_retry_after_parses_retry_info() -> None:
    assert retry_after_s(quota_error("17s")) == 17.0
    assert retry_after_s(quota_error("0.25s")) == 0.25
    assert retry_after_s(quota_error(None)) is None
    assert retry_after_s(ValueError("no details")) is None


class FakeEmbedModels:
    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = outcomes
        self.calls = 0

    def embed_content(self, **kwargs: Any) -> Any:
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_gemini_embedder_waits_as_long_as_the_quota_error_asks() -> None:
    sleeps: list[float] = []
    emb = GeminiEmbedder("test-key-not-real", "gemini-embedding-001", 3, sleep=sleeps.append)
    ok = SimpleNamespace(embeddings=[SimpleNamespace(values=[3.0, 0.0, 4.0])])
    models = FakeEmbedModels([quota_error("17s"), quota_error(None), quota_error("900s"), ok])
    emb._client = SimpleNamespace(models=models)

    [vec] = emb.embed_documents(["chunk"])

    assert vec == pytest.approx([0.6, 0.0, 0.8])  # L2-normalized
    # Hinted wait, plain exponential backoff without a hint, then hint capped at max_wait_s.
    assert sleeps == [17.0, 1.0, 65.0]
    assert models.calls == 4


def test_gemini_embedder_does_not_retry_a_spent_daily_quota() -> None:
    sleeps: list[float] = []
    emb = GeminiEmbedder("test-key-not-real", "gemini-embedding-001", 3, sleep=sleeps.append)
    body = {
        "error": {
            "code": 429,
            "message": "Embed content requests per day limit exceeded on Free Tier.",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [
                        {"quotaId": "EmbedContentRequestsPerDayPerUserPerProjectPerModel"}
                    ],
                },
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "64188s"},
            ],
        }
    }
    emb._client = SimpleNamespace(models=FakeEmbedModels([genai_errors.ClientError(429, body)]))
    with pytest.raises(genai_errors.ClientError):
        emb.embed_query("q")
    assert sleeps == []  # fails fast: dense search degrades to BM25 instead of stalling


def test_gemini_embedder_does_not_retry_client_errors() -> None:
    emb = GeminiEmbedder("test-key-not-real", "gemini-embedding-001", 3, sleep=lambda _: None)
    bad = genai_errors.ClientError(400, {"error": {"code": 400, "message": "bad"}})
    emb._client = SimpleNamespace(models=FakeEmbedModels([bad]))
    with pytest.raises(genai_errors.ClientError):
        emb.embed_query("q")
