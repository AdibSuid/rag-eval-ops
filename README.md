# rag-eval-ops

Hybrid RAG + agentic copilot with automated evals, guardrails, and OpenTelemetry observability.

> Status: Milestone 2 — hybrid retrieval + bounded tool-using agent with guardrails.
> Observability and the eval harness land in later milestones.

## Quickstart

```bash
uv sync                                   # Python 3.11+, installs deps + dev tools
uv run pytest                             # offline test suite (no API keys needed)
docker compose up -d --build              # Qdrant + API on :8000
curl localhost:8000/health
curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"question": "How quickly must a SEV1 be acknowledged?"}'
```

The stack starts in offline mode by default (`hashing` embeddings + the deterministic
`heuristic` extractive policy). For Gemini, copy `.env.example` to `.env`, set
`GEMINI_API_KEY`, `LLM_PROVIDER=gemini` and `EMBEDDING_PROVIDER=gemini`.

## License

MIT — see [LICENSE](LICENSE).
