"""Exact + semantic response cache (SQLite or Redis).

Lookup order: exact key (normalized question) -> semantic (cosine over recent question
embeddings >= threshold). Entries are namespaced by corpus version + model + prompt/config
fingerprint, so re-ingesting documents or changing the model never serves stale answers.

Semantic-cache safety: near-identical phrasings that differ in a *salient token* — dates,
numbers, versioned/hyphenated identifiers like `checkout-api` or `sev1` — must not share an
answer ("p95 on 2026-12-03" vs "... 2026-12-04" embed almost identically). A semantic hit
therefore also requires an identical salient-token set.

Questions are cached in redacted form only; blocked or failed requests are never cached.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np

from rag_eval_ops.config import Settings
from rag_eval_ops.schemas import QueryResponse

log = logging.getLogger(__name__)

Clock = Callable[[], float]
_SALIENT = re.compile(r"[a-z0-9]*\d[a-z0-9.\-:/%]*|[a-z0-9]+(?:-[a-z0-9]+)+")


def normalize_question(question: str) -> str:
    q = re.sub(r"\s+", " ", question.strip().lower())
    return q.rstrip("?!. ")


def salient_tokens(question: str) -> frozenset[str]:
    return frozenset(_SALIENT.findall(normalize_question(question)))


def exact_key(namespace: str, question: str) -> str:
    return hashlib.sha256(f"{namespace}\x00{normalize_question(question)}".encode()).hexdigest()


def _encode(vec: list[float]) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def _decode(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


@dataclass
class CacheHit:
    response: QueryResponse
    kind: Literal["exact", "semantic"]
    similarity: float


class ResponseCache(Protocol):
    backend: str

    def get(
        self, namespace: str, question: str, embedding: list[float] | None
    ) -> CacheHit | None: ...

    def set(
        self,
        namespace: str,
        question: str,
        embedding: list[float] | None,
        response: QueryResponse,
    ) -> None: ...

    def clear(self) -> None: ...


def _best_semantic(
    question: str,
    embedding: list[float],
    candidates: list[tuple[str, bytes | None, str]],
    threshold: float,
) -> tuple[str, float] | None:
    """candidates: (question, embedding_blob, payload). Returns (payload, similarity)."""
    salient = salient_tokens(question)
    usable = [(q, e, p) for q, e, p in candidates if e and salient_tokens(q) == salient]
    if not usable:
        return None
    query = np.asarray(embedding, dtype=np.float32)
    qn = float(np.linalg.norm(query))
    if qn == 0:
        return None
    matrix = np.stack([_decode(e) for _, e, _ in usable])
    sims = matrix @ query / (np.linalg.norm(matrix, axis=1) * qn + 1e-12)
    best = int(np.argmax(sims))
    if float(sims[best]) >= threshold:
        return usable[best][2], float(sims[best])
    return None


class NullCache:
    backend = "none"

    def get(self, namespace: str, question: str, embedding: list[float] | None) -> None:
        return None

    def set(self, *args: object, **kwargs: object) -> None:
        return None

    def clear(self) -> None:
        return None


class SQLiteCache:
    backend = "sqlite"

    def __init__(
        self,
        path: Path,
        *,
        ttl_s: int = 3600,
        semantic_threshold: float = 0.95,
        max_candidates: int = 500,
        clock: Clock = time.time,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.ttl_s = ttl_s
        self.semantic_threshold = semantic_threshold
        self.max_candidates = max_candidates
        self._clock = clock
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS response_cache (
                key TEXT PRIMARY KEY, namespace TEXT NOT NULL, question TEXT NOT NULL,
                embedding BLOB, response TEXT NOT NULL, created_at REAL NOT NULL,
                expires_at REAL NOT NULL, hits INTEGER NOT NULL DEFAULT 0)"""
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS ix_cache_ns ON response_cache(namespace, created_at)"
        )
        self._conn.commit()

    def get(self, namespace: str, question: str, embedding: list[float] | None) -> CacheHit | None:
        now = self._clock()
        key = exact_key(namespace, question)
        with self._lock:
            row = self._conn.execute(
                "SELECT response FROM response_cache WHERE key=? AND expires_at>?", (key, now)
            ).fetchone()
            if row:
                self._conn.execute("UPDATE response_cache SET hits=hits+1 WHERE key=?", (key,))
                self._conn.commit()
                return CacheHit(QueryResponse.model_validate_json(row[0]), "exact", 1.0)
            if embedding is None:
                return None
            rows = self._conn.execute(
                "SELECT question, embedding, key FROM response_cache "
                "WHERE namespace=? AND expires_at>? ORDER BY created_at DESC LIMIT ?",
                (namespace, now, self.max_candidates),
            ).fetchall()
            best = _best_semantic(question, embedding, rows, self.semantic_threshold)
            if best is None:
                return None
            hit_key, sim = best
            resp = self._conn.execute(
                "SELECT response FROM response_cache WHERE key=?", (hit_key,)
            ).fetchone()
            self._conn.execute("UPDATE response_cache SET hits=hits+1 WHERE key=?", (hit_key,))
            self._conn.commit()
        return CacheHit(QueryResponse.model_validate_json(resp[0]), "semantic", sim)

    def set(
        self,
        namespace: str,
        question: str,
        embedding: list[float] | None,
        response: QueryResponse,
    ) -> None:
        now = self._clock()
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO response_cache "
                "(key, namespace, question, embedding, response, created_at, expires_at, hits) "
                "VALUES (?,?,?,?,?,?,?,0)",
                (
                    exact_key(namespace, question),
                    namespace,
                    normalize_question(question),
                    _encode(embedding) if embedding is not None else None,
                    response.model_dump_json(),
                    now,
                    now + self.ttl_s,
                ),
            )
            self._conn.execute("DELETE FROM response_cache WHERE expires_at<=?", (now,))
            self._conn.commit()

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM response_cache")
            self._conn.commit()

    def size(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM response_cache").fetchone()[0])


class RedisCache:
    """Entries: `{prefix}:{ns}:e:{key}` JSON with TTL; `{prefix}:{ns}:recent` zset of keys for
    semantic candidates (trimmed to max_candidates)."""

    backend = "redis"

    def __init__(
        self,
        client: object,
        *,
        ttl_s: int = 3600,
        semantic_threshold: float = 0.95,
        max_candidates: int = 500,
        prefix: str = "rageval:cache",
        clock: Clock = time.time,
    ) -> None:
        self.r = client
        self.ttl_s = ttl_s
        self.semantic_threshold = semantic_threshold
        self.max_candidates = max_candidates
        self.prefix = prefix
        self._clock = clock

    def _entry_key(self, namespace: str, key: str) -> str:
        return f"{self.prefix}:{namespace}:e:{key}"

    def _recent_key(self, namespace: str) -> str:
        return f"{self.prefix}:{namespace}:recent"

    def get(self, namespace: str, question: str, embedding: list[float] | None) -> CacheHit | None:
        raw = self.r.get(self._entry_key(namespace, exact_key(namespace, question)))
        if raw:
            entry = json.loads(raw)
            return CacheHit(QueryResponse.model_validate_json(entry["response"]), "exact", 1.0)
        if embedding is None:
            return None
        keys = self.r.zrevrange(self._recent_key(namespace), 0, self.max_candidates - 1)
        if not keys:
            return None
        keys = [k.decode() if isinstance(k, bytes) else k for k in keys]
        raws = self.r.mget([self._entry_key(namespace, k) for k in keys])
        candidates = []
        for raw_entry in raws:
            if not raw_entry:
                continue  # expired
            e = json.loads(raw_entry)
            blob = base64.b64decode(e["embedding"]) if e.get("embedding") else None
            candidates.append((e["question"], blob, e["response"]))
        best = _best_semantic(question, embedding, candidates, self.semantic_threshold)
        if best is None:
            return None
        payload, sim = best
        return CacheHit(QueryResponse.model_validate_json(payload), "semantic", sim)

    def set(
        self,
        namespace: str,
        question: str,
        embedding: list[float] | None,
        response: QueryResponse,
    ) -> None:
        key = exact_key(namespace, question)
        entry = {
            "question": normalize_question(question),
            "embedding": base64.b64encode(_encode(embedding)).decode() if embedding else None,
            "response": response.model_dump_json(),
        }
        pipe = self.r.pipeline()
        pipe.set(self._entry_key(namespace, key), json.dumps(entry), ex=self.ttl_s)
        pipe.zadd(self._recent_key(namespace), {key: self._clock()})
        pipe.zremrangebyrank(self._recent_key(namespace), 0, -(self.max_candidates + 1))
        pipe.expire(self._recent_key(namespace), self.ttl_s)
        pipe.execute()

    def clear(self) -> None:
        for k in self.r.scan_iter(match=f"{self.prefix}:*"):
            self.r.delete(k)


def build_cache(settings: Settings) -> ResponseCache:
    kwargs = {
        "ttl_s": settings.cache_ttl_s,
        "semantic_threshold": settings.cache_semantic_threshold,
        "max_candidates": settings.cache_max_semantic_candidates,
    }
    if settings.cache_backend == "none":
        return NullCache()
    if settings.cache_backend == "redis":
        import redis

        client = redis.Redis.from_url(settings.redis_url, socket_timeout=2)
        try:
            client.ping()
        except redis.RedisError as exc:
            log.warning("Redis unavailable (%s); falling back to SQLite cache", exc)
        else:
            return RedisCache(client, **kwargs)
    return SQLiteCache(settings.cache_sqlite_path, **kwargs)
