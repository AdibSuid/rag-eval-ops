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
import time
from collections import Counter
from typing import Protocol, runtime_checkable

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


class GeminiEmbedder:
    # Starting calibration for gemini-embedding-001; tune against live eval results.
    similarity_floor = 0.45
    similarity_ceiling = 0.80
    _BATCH = 100
    _RETRYABLE = {408, 429, 500, 502, 503, 504}

    def __init__(self, api_key: str, model: str, dim: int, max_retries: int = 3) -> None:
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self.model = model
        self.dim = dim
        self.max_retries = max_retries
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
                delay = 0.5 * 2**attempt
                log.warning("embed_content failed (%s); retrying in %.1fs", exc.code, delay)
                time.sleep(delay)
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
