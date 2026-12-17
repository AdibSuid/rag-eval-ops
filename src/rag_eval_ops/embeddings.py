"""Embedding providers.

* `GeminiEmbedder` — Google `gemini-embedding-001` via the google-genai SDK (production).
* `HashingEmbedder` — deterministic signed feature hashing over word unigrams/bigrams and
  character trigrams. No network, no model download; used for offline CI and as a fallback.
  It is a real (lexical) embedding, not a stub, so retrieval tests exercise real ranking.
"""

from __future__ import annotations

import hashlib
import itertools
import logging
import math
import re
import time
from collections import Counter
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

import numpy as np

from rag_eval_ops.config import Settings
from rag_eval_ops.text import tokenize

log = logging.getLogger(__name__)


@runtime_checkable
class Embedder(Protocol):
    name: str
    dim: int
    # Cosine similarity range mapped linearly onto 0..1 relevance by the reranker.
    similarity_floor: float
    similarity_ceiling: float

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


def cosine(a: list[float], b: list[float]) -> float:
    va, vb = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return float(va @ vb / denom) if denom else 0.0


class HashingEmbedder:
    similarity_floor = 0.05
    similarity_ceiling = 0.55

    def __init__(self, dim: int = 768) -> None:
        if dim < 64:
            raise ValueError("dim must be >= 64")
        self.dim = dim
        self.name = f"hashing-v1-{dim}"

    def _bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        return value % self.dim, (1.0 if (value >> 63) & 1 else -1.0)

    def _features(self, text: str) -> Counter[str]:
        tokens = tokenize(text)
        feats: Counter[str] = Counter()
        for tok in tokens:
            feats[f"w:{tok}"] += 1.0
            padded = f"#{tok}#"
            for i in range(len(padded) - 2):
                feats[f"c:{padded[i : i + 3]}"] += 0.25
        for a, b in itertools.pairwise(tokens):
            feats[f"b:{a}_{b}"] += 0.5
        return feats

    def _embed(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        for feat, weight in self._features(text).items():
            idx, sign = self._bucket(feat)
            vec[idx] += sign * (1.0 + math.log(weight)) if weight >= 1 else sign * weight
        return _l2_normalize(vec).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


_RETRY_DELAY = re.compile(r"^(\d+(?:\.\d+)?)s$")


def retry_after_s(exc: Any) -> float | None:
    """Server-suggested wait from a google.rpc.RetryInfo error detail (e.g. "17s"), if any.

    Quota 429s carry one; honouring it beats blind exponential backoff, which gives up long
    before a per-minute quota window resets.
    """
    details = getattr(exc, "details", None)
    if not isinstance(details, dict):
        return None
    error = details.get("error")
    for item in (error.get("details") if isinstance(error, dict) else None) or []:
        if isinstance(item, dict) and str(item.get("@type", "")).endswith("RetryInfo"):
            match = _RETRY_DELAY.match(str(item.get("retryDelay", "")))
            if match:
                return float(match.group(1))
    return None


class GeminiEmbedder:
    # Measured for gemini-embedding-001 @ 768 dims on data/corpus (2026-12-17) with
    # scripts/calibrate_embeddings.py: a typical unrelated chunk scores ~0.58 (p90 0.62), the
    # best chunk from the right document ~0.77 (p75 0.79). Re-measure for a different corpus.
    similarity_floor = 0.60
    similarity_ceiling = 0.80
    _BATCH = 100
    _RETRYABLE = {408, 429, 500, 502, 503, 504}

    def __init__(
        self,
        api_key: str,
        model: str,
        dim: int,
        max_retries: int = 3,
        *,
        max_wait_s: float = 65.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self.model = model
        self.dim = dim
        self.max_retries = max_retries
        self.max_wait_s = max_wait_s
        self._sleep = sleep
        self.name = f"gemini-{model}-{dim}"

    def _call(self, texts: list[str], task_type: str) -> list[list[float]]:
        from google.genai import errors, types

        config = types.EmbedContentConfig(task_type=task_type, output_dimensionality=self.dim)
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.models.embed_content(
                    model=self.model, contents=texts, config=config
                )
                # Truncated (MRL) gemini embeddings are not unit-norm; normalize for cosine.
                return [
                    _l2_normalize(np.asarray(e.values, dtype=np.float32)).tolist()
                    for e in resp.embeddings or []
                ]
            except errors.APIError as exc:
                if exc.code not in self._RETRYABLE or attempt == self.max_retries:
                    raise
                # Free-tier quotas count each text as a request (100/min), so a corpus-sized
                # batch can exhaust the window: wait as long as the server asks.
                hinted = retry_after_s(exc) or 0.0
                delay = min(self.max_wait_s, max(0.5 * 2**attempt, hinted))
                log.warning("embed_content failed (%s); retrying in %.1fs", exc.code, delay)
                self._sleep(delay)
        raise RuntimeError("unreachable")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self._BATCH):
            out.extend(self._call(texts[i : i + self._BATCH], "RETRIEVAL_DOCUMENT"))
        return out

    def embed_query(self, text: str) -> list[float]:
        return self._call([text], "RETRIEVAL_QUERY")[0]


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "gemini":
        return GeminiEmbedder(
            api_key=settings.require_gemini_key(),
            model=settings.gemini_embedding_model,
            dim=settings.embedding_dim,
        )
    return HashingEmbedder(dim=settings.embedding_dim)
