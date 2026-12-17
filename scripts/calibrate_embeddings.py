"""Measure an embedder's cosine-similarity distribution on the corpus and suggest calibration.

The reranker maps raw dense cosine onto 0..1 with `similarity_floor` / `similarity_ceiling`
(see `retrieval/reranker.py`). Those bounds are embedder- and corpus-specific, so measure them
instead of guessing:

* floor   = 90th percentile of each query's *median* chunk similarity (a typical unrelated
            chunk should score ~0 relevance),
* ceiling = 75th percentile of each answerable query's best chunk from an expected source.

Usage (uses EMBEDDING_PROVIDER etc. from .env / the environment; Gemini calls cost quota):

    uv run python scripts/calibrate_embeddings.py [--dataset data/golden_dataset.jsonl]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rag_eval_ops.config import Settings
from rag_eval_ops.embeddings import build_embedder
from rag_eval_ops.evals.metrics import load_dataset
from rag_eval_ops.ingestion.chunker import chunk_file, discover_files


def _pct(values: list[float]) -> str:
    return "  ".join(f"p{p}={np.percentile(values, p):.3f}" for p in (10, 25, 50, 75, 90))


def _round_to(value: float, step: float = 0.05) -> float:
    return round(round(value / step) * step, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=Path("data/golden_dataset.jsonl"))
    parser.add_argument("--corpus", type=Path, default=None)
    args = parser.parse_args()

    settings = Settings()
    embedder = build_embedder(settings)
    corpus = args.corpus or settings.corpus_dir
    chunks = [c for f in discover_files([corpus]) for c in chunk_file(f, root=corpus)]
    cases = [c for c in load_dataset(args.dataset) if not c.should_block]
    print(f"embedder={embedder.name} chunks={len(chunks)} queries={len(cases)}")

    docs = np.asarray(embedder.embed_documents([c.embedding_text() for c in chunks]))
    queries = np.asarray([embedder.embed_query(c.question) for c in cases])
    sims = queries @ docs.T  # embedders return unit vectors
    sources = [c.source for c in chunks]

    medians, best_rel, best_irr, best_unanswerable = [], [], [], []
    for i, case in enumerate(cases):
        row = sims[i]
        medians.append(float(np.median(row)))
        if case.should_abstain:
            best_unanswerable.append(float(row.max()))
            continue
        expected = set(case.expected_sources)
        rel = [row[j] for j, s in enumerate(sources) if s in expected]
        irr = [row[j] for j, s in enumerate(sources) if s not in expected]
        if rel:
            best_rel.append(float(max(rel)))
            best_irr.append(float(max(irr)))

    print(f"typical chunk (per-query median)    {_pct(medians)}")
    print(f"best chunk, expected source         {_pct(best_rel)}")
    print(f"best chunk, other sources           {_pct(best_irr)}")
    if best_unanswerable:
        print(f"best chunk, unanswerable questions  {_pct(best_unanswerable)}")
    floor = _round_to(float(np.percentile(medians, 90)))
    ceiling = _round_to(float(np.percentile(best_rel, 75)))
    print(f"\nsuggested: similarity_floor={floor:.2f} similarity_ceiling={ceiling:.2f}")
    print(
        f"current:   similarity_floor={embedder.similarity_floor:.2f} "
        f"similarity_ceiling={embedder.similarity_ceiling:.2f}"
    )


if __name__ == "__main__":
    main()
