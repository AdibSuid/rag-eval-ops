# rag-eval-ops

Hybrid RAG + agentic copilot with automated evals, guardrails, and OpenTelemetry observability.

> Status: Milestone 1 — ingestion and hybrid retrieval. The agent, observability, and eval
> harness land in later milestones.

## Quickstart

```bash
uv sync                                   # Python 3.11+, installs deps + dev tools
uv run pytest                             # offline test suite (no API keys needed)
docker compose up -d --build              # Qdrant + API on :8000
curl localhost:8000/health
```

The stack starts in offline mode by default (`hashing` embeddings). For Gemini, copy
`.env.example` to `.env`, set `GEMINI_API_KEY`, and set `EMBEDDING_PROVIDER=gemini`.

## License

MIT — see [LICENSE](LICENSE).
