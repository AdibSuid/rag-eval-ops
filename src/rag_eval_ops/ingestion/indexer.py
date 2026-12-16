"""Dual indexing: dense vectors in Qdrant + a persisted BM25 (rank_bm25) sparse index.

The BM25 index is persisted as JSON (chunks only, no pickle) and rebuilt deterministically on load.
`corpus_version` is a content hash of the indexed corpus; it namespaces the response cache so a
re-ingest invalidates stale answers.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import time
import uuid
import warnings
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm
from rank_bm25 import BM25Okapi

from rag_eval_ops.config import Settings
from rag_eval_ops.embeddings import Embedder
from rag_eval_ops.ingestion.chunker import (
    ChunkerConfig,
    chunk_document,
    chunk_file,
    discover_files,
)
from rag_eval_ops.schemas import Chunk, InlineDocument
from rag_eval_ops.text import tokenize

log = logging.getLogger(__name__)

BM25_FORMAT_VERSION = 1
_UPSERT_BATCH = 128


def bm25_text(chunk: Chunk) -> str:
    return f"{chunk.title} {chunk.section} {chunk.text}"


def compute_corpus_version(chunks: list[Chunk]) -> str:
    h = hashlib.sha256()
    for c in sorted(chunks, key=lambda c: c.chunk_id):
        h.update(c.chunk_id.encode())
        h.update(hashlib.sha256(c.text.encode()).digest())
    return h.hexdigest()[:16]


class BM25Index:
    """Sparse lexical index over chunks with JSON persistence."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = list(chunks)
        self.corpus_version = compute_corpus_version(self.chunks)
        tokenized = [tokenize(bm25_text(c)) for c in self.chunks]
        self._bm25 = BM25Okapi(tokenized) if any(tokenized) else None
        self._max_idf = max(self._bm25.idf.values(), default=1.0) if self._bm25 else 1.0
        n = len(self.chunks)
        # Unseen query terms get a smoothed idf above any observed term: they are maximally
        # informative and should pull relevance down when the corpus lacks them.
        self._unseen_idf = max(self._max_idf, math.log((n + 1) / 0.5)) if n else 1.0

    def __len__(self) -> int:
        return len(self.chunks)

    def idf(self, term: str) -> float:
        if self._bm25 is None:
            return 1.0
        return float(self._bm25.idf.get(term, self._unseen_idf))

    def search(self, query: str, top_k: int) -> list[tuple[Chunk, float]]:
        if self._bm25 is None or top_k <= 0:
            return []
        q = tokenize(query)
        if not q:
            return []
        scores = self._bm25.get_scores(q)
        ranked = sorted(
            ((float(s), i) for i, s in enumerate(scores) if s > 0),
            key=lambda x: (-x[0], self.chunks[x[1]].chunk_id),
        )
        return [(self.chunks[i], s) for s, i in ranked[:top_k]]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": BM25_FORMAT_VERSION,
            "corpus_version": self.corpus_version,
            "chunks": [c.model_dump() for c in self.chunks],
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(path)  # atomic on POSIX

    @classmethod
    def load(cls, path: Path) -> BM25Index | None:
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("format_version") != BM25_FORMAT_VERSION:
            log.warning("Ignoring BM25 index with unsupported format at %s", path)
            return None
        return cls([Chunk.model_validate(c) for c in data["chunks"]])


@dataclass
class IndexStats:
    documents: int
    chunks: int
    collection: str
    corpus_version: str
    duration_ms: float


def build_qdrant_client(settings: Settings) -> QdrantClient:
    url = settings.qdrant_url
    if url == ":memory:":
        return QdrantClient(location=":memory:")
    if url.startswith("path:"):
        return QdrantClient(path=url.removeprefix("path:"))
    api_key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
    return QdrantClient(url=url, api_key=api_key, timeout=10)


def collection_name(base: str, embedder: Embedder) -> str:
    # Embedder identity is part of the name so switching models never mixes vector spaces.
    return f"{base}__{re.sub(r'[^a-zA-Z0-9]+', '_', embedder.name).strip('_').lower()}"


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"rag-eval-ops/{chunk_id}"))


class DualIndexer:
    def __init__(
        self,
        client: QdrantClient,
        embedder: Embedder,
        collection_base: str,
        bm25_path: Path,
        chunker_cfg: ChunkerConfig | None = None,
    ) -> None:
        self.client = client
        self.embedder = embedder
        self.collection = collection_name(collection_base, embedder)
        self.bm25_path = bm25_path
        self.chunker_cfg = chunker_cfg or ChunkerConfig()
        self.bm25: BM25Index | None = BM25Index.load(bm25_path)

    # ------------------------------------------------------------------ state
    @property
    def corpus_version(self) -> str:
        return self.bm25.corpus_version if self.bm25 else "empty"

    def dense_count(self) -> int:
        if not self.client.collection_exists(self.collection):
            return 0
        return int(self.client.count(self.collection, exact=True).count)

    def is_ready(self) -> bool:
        return bool(self.bm25 and len(self.bm25) > 0 and self.dense_count() == len(self.bm25))

    # ------------------------------------------------------------------ chunking
    def chunk_paths(self, paths: list[Path], root: Path | None = None) -> tuple[int, list[Chunk]]:
        files = discover_files(paths)
        chunks: list[Chunk] = []
        for f in files:
            chunks.extend(chunk_file(f, root=root, cfg=self.chunker_cfg))
        return len(files), chunks

    def chunk_inline(self, docs: list[InlineDocument]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for d in docs:
            chunks.extend(chunk_document(d.source, d.content, self.chunker_cfg))
        return chunks

    # ------------------------------------------------------------------ indexing
    def _ensure_collection(self, recreate: bool) -> None:
        exists = self.client.collection_exists(self.collection)
        if exists and recreate:
            self.client.delete_collection(self.collection)
            exists = False
        if not exists:
            self.client.create_collection(
                self.collection,
                vectors_config=qm.VectorParams(size=self.embedder.dim, distance=qm.Distance.COSINE),
            )
            with warnings.catch_warnings():  # local/in-memory mode warns indexes are no-ops
                warnings.simplefilter("ignore")
                self.client.create_payload_index(
                    self.collection,
                    field_name="doc_id",
                    field_schema=qm.PayloadSchemaType.KEYWORD,
                )

    def index(self, chunks: list[Chunk], *, documents: int, recreate: bool = True) -> IndexStats:
        t0 = time.perf_counter()
        ids = [c.chunk_id for c in chunks]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate chunk_ids in ingestion batch (duplicate document names?)")

        self._ensure_collection(recreate)
        new_doc_ids = sorted({c.doc_id for c in chunks})
        if not recreate and new_doc_ids:
            # Upsert semantics per document: drop previous chunks for re-ingested docs.
            self.client.delete(
                self.collection,
                points_selector=qm.FilterSelector(
                    filter=qm.Filter(
                        must=[qm.FieldCondition(key="doc_id", match=qm.MatchAny(any=new_doc_ids))]
                    )
                ),
            )

        for i in range(0, len(chunks), _UPSERT_BATCH):
            batch = chunks[i : i + _UPSERT_BATCH]
            vectors = self.embedder.embed_documents([c.embedding_text() for c in batch])
            self.client.upsert(
                self.collection,
                points=[
                    qm.PointStruct(id=point_id(c.chunk_id), vector=v, payload=c.model_dump())
                    for c, v in zip(batch, vectors, strict=True)
                ],
                wait=True,
            )

        if recreate or self.bm25 is None:
            all_chunks = chunks
        else:
            keep = [c for c in self.bm25.chunks if c.doc_id not in set(new_doc_ids)]
            all_chunks = keep + chunks
        self.bm25 = BM25Index(all_chunks)
        self.bm25.save(self.bm25_path)

        stats = IndexStats(
            documents=documents,
            chunks=len(chunks),
            collection=self.collection,
            corpus_version=self.bm25.corpus_version,
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
        )
        log.info("Indexed %s", stats)
        return stats

    def ingest_paths(
        self, paths: list[Path], root: Path | None = None, recreate: bool = True
    ) -> IndexStats:
        n_docs, chunks = self.chunk_paths(paths, root=root)
        return self.index(chunks, documents=n_docs, recreate=recreate)

    def ingest_inline(self, docs: list[InlineDocument], recreate: bool = True) -> IndexStats:
        return self.index(self.chunk_inline(docs), documents=len(docs), recreate=recreate)
