# rag-eval-ops

Hybrid RAG + agentic copilot with automated evals, guardrails, and OpenTelemetry observability.

> Status: Milestone 3 — hybrid retrieval, guarded tool-using agent, OpenTelemetry tracing to
> Phoenix, semantic cache and telemetry. The eval harness lands in Milestone 4.

## Quickstart

```bash
uv sync                                   # Python 3.11+, installs deps + dev tools
uv run pytest                             # offline test suite (no API keys needed)
docker compose up -d --build              # Qdrant, Redis, Phoenix (:6006), API (:8000)
curl localhost:8000/health
curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"question": "How quickly must a SEV1 be acknowledged?"}'
curl localhost:8000/metrics                # P50/P95 latency, tokens, cost, cache-hit rate
open http://localhost:6006                 # Phoenix traces (project: rag-eval-ops)
```

The stack starts in offline mode by default (`hashing` embeddings + the deterministic
`heuristic` extractive policy). For Gemini, copy `.env.example` to `.env`, set
`GEMINI_API_KEY`, `LLM_PROVIDER=gemini` and `EMBEDDING_PROVIDER=gemini`.

## License

MIT — see [LICENSE](LICENSE).
