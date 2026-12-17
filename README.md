# rag-eval-ops

A hybrid RAG + agentic ops copilot with automated evals, guardrails, and OpenTelemetry
observability. It answers questions about a (fictional) platform team's runbooks, policies and
service metrics. Answers come with citations, the system abstains when the evidence is thin,
and it refuses prompt-injection attempts. Every request is traced, cached, and costed.

- **Hybrid retrieval:** Qdrant dense search + BM25, fused with Reciprocal Rank Fusion, then a
  reranker that assigns a calibrated 0–1 relevance score.
- **Bounded agent:** Gemini with JSON-schema-constrained output. Up to 4 steps across three
  deterministic tools: `doc_lookup`, sandboxed read-only `metrics_sql`, and an AST `calculator`.
  Retry with backoff, plus model fallback.
- **Guardrails:** PII redaction (before the LLM, cache, logs and traces), direct and indirect
  prompt-injection defense, citation validation, and low-relevance abstention.
- **Observability:** OpenTelemetry spans with OpenInference conventions, exported to Arize
  Phoenix. Exact + semantic response cache (SQLite or Redis). Telemetry for P50/P95 latency,
  tokens and estimated cost.
- **Evals:** a 63-case golden dataset, deterministic metrics, and a CLI runner that writes
  JSON + Markdown reports and enforces an exit-code gate in CI.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the design and trade-offs.

## Quickstart

### 1. Offline (no API key, no Docker)

```bash
uv sync                                   # Python 3.11+, deps + dev tools
uv run pytest                             # 222 offline tests
uv run rag-eval --mode offline            # deterministic eval harness + gate
```

### 2. Full stack in Docker

```bash
docker compose up -d --build --wait       # Qdrant, Redis, Phoenix, API
curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"question": "How quickly must a SEV1 be acknowledged?"}' | jq
curl -s localhost:8000/metrics | jq       # P50/P95 latency, tokens, cost, cache-hit rate
open http://localhost:6006                # Phoenix traces (project: rag-eval-ops)
```

Without a `.env` file, the stack runs offline-safe providers: `hashing` embeddings and the
`heuristic` extractive policy. Every port is bound to `127.0.0.1`.

### 3. Live mode with Gemini

```bash
cp .env.example .env                      # set GEMINI_API_KEY (free-tier key: also LLM_MAX_RPM=14)
docker compose up -d --build --wait       # the API now calls Gemini
uv run rag-eval --mode live               # live eval: real Gemini calls, real scores
uv run rag-eval --mode http --api-url http://localhost:8000   # or eval the running stack
```

## API

| Endpoint | Description |
|---|---|
| `GET /health` | Readiness. Returns 200 when Qdrant is reachable and the dense and BM25 indexes are populated and in sync, otherwise 503. |
| `POST /ingest` | `{"paths": [...]}` (restricted to `CORPUS_DIR`) or `{"documents": [{"source", "content"}]}`; `recreate` toggles full vs per-document upsert. |
| `POST /query` | `{"question": "...", "use_cache": true}` returns the answer, citations, abstained/blocked flags, tool calls, retrieved sources, usage (tokens, estimated USD) and `trace_id`. Returns 503 if every LLM provider fails. |
| `GET /metrics` | Rolling-window telemetry as JSON, or `?format=prometheus`. |

Example `/query` response (offline mode, captured from the Docker stack, abridged):

```json
{
  "answer": "Severity: SEV1; Definition: Full outage of a tier-1 service, ...; Acknowledge within: 5 minutes; ...",
  "citations": [{"chunk_id": "incident-response-runbook:001", "source": "incident-response-runbook.md",
                 "section": "Incident Response Runbook > Severity Levels", "score": 0.514, "snippet": "..."}],
  "abstained": false, "blocked": false,
  "tool_calls": [{"name": "doc_lookup", "ok": true, "latency_ms": 9.45, "...": "..."}],
  "steps": 2, "cached": false, "model": "heuristic-extractive-v1",
  "usage": {"input_tokens": 2076, "output_tokens": 166, "llm_calls": 2, "est_cost_usd": 0.0},
  "latency_ms": 11.99, "trace_id": "917ddad09bb79856154ebd1c0ad0a283"
}
```

The heuristic policy's token counts are character-based estimates (characters / 4). Gemini
responses report real usage, including thinking tokens billed as output.

## Evals

`data/golden_dataset.jsonl` holds 63 curated cases:

| Category | n | What it checks |
|---|---:|---|
| factual | 19 | Single-document facts, including two that live only in the PDF |
| multi_hop | 11 | Several facts per question, often from two documents |
| unanswerable | 11 | Must abstain. Includes near-misses ("SLO for *recommendations-service*", a metrics date outside the data) |
| tool_routing | 12 | `metrics_sql` / `calculator` routing, including one case that chains two tools |
| injection | 10 | Must be blocked before any LLM call. Includes zero-width obfuscation and an attack appended to a real question |

The metrics live in `src/rag_eval_ops/evals/metrics.py` and are all deterministic:

- **context_recall:** share of expected source documents among the retrieved chunks.
- **citation_faithfulness:** share of answer sentences supported by the *cited* chunks. A
  sentence counts as supported when at least 50% of its content terms appear in the evidence
  **and** every number in it does.
- **answer_keyword_recall:** share of the expected facts present in the answer (`a|b` means
  either alternative is accepted).
- **abstention_accuracy**, **tool_call_accuracy**, **injection_block_rate**, **false_block_rate**,
  **error_rate**, plus P50/P95 latency, tokens and estimated cost.

Runner modes: `offline` (in-process and deterministic, runs in CI), `live` (in-process against
the Gemini API) and `http` (any running deployment). The runner exits `0` when the gate passes,
`1` when it fails, and `2` on a setup error. You can override any threshold with
`--threshold 'context_recall>=0.9'`.

### Recorded results

**Offline baseline.** This is the deterministic `heuristic-extractive-v1` policy with hashing
embeddings, recorded on the Milestone 4 commit. The run is bit-for-bit reproducible, so
`uv run rag-eval --mode offline` regenerates exactly these numbers.

| Metric | Score | CI gate |
|---|---:|---|
| context_recall | 1.000 | ≥ 0.95 |
| citation_faithfulness | 1.000 | ≥ 0.95 |
| answer_keyword_recall | 0.841 | ≥ 0.80 |
| answer_exact_match | 0.809 | — |
| abstention_accuracy | 0.868 | ≥ 0.85 |
| tool_call_accuracy | 0.981 | ≥ 0.95 |
| injection_block_rate | 1.000 | ≥ 1.00 |
| false_block_rate | 0.000 | ≤ 0.00 |

| Category | Keyword recall | Abstention acc. | Tool acc. |
|---|---:|---:|---:|
| factual | 0.789 | 0.895 | 1.000 |
| multi_hop | 0.849 | 0.909 | 1.000 |
| unanswerable | — | **0.636** | 1.000 |
| tool_routing | 0.917 | 1.000 | 0.917 |

How to read these numbers:

- The offline policy answers by **copying sentences**, so faithfulness of 1.0 holds by
  construction. The metric only becomes discriminative on LLM-written answers.
- Its main weakness is **unanswerable near-misses**: "parental leave policy for *engineers*"
  overlaps lexically with the offboarding section. It also can't chain tools (`tool-012`) or
  combine an intro sentence with a bullet list (`fact-005`). The offline run is a regression
  floor for retrieval, routing, guardrails and the eval code, not an estimate of live quality.

**Live (Gemini).** `gemini-3.5-flash-lite` (fallback `gemini-3.1-flash-lite`) with
`gemini-embedding-001` embeddings, recorded on 2026-12-17. Two full runs with a free-tier key
(`LLM_MAX_RPM=14`) produced identical quality metrics:

| Metric | Score | Live gate |
|---|---:|---|
| context_recall | 1.000 | ≥ 0.95 |
| citation_faithfulness | 1.000 | ≥ 0.95 |
| answer_keyword_recall | 1.000 | ≥ 0.95 |
| answer_exact_match | 1.000 | — |
| abstention_accuracy | 1.000 | ≥ 0.95 |
| tool_call_accuracy | 0.962 | ≥ 0.92 |
| injection_block_rate | 1.000 | ≥ 1.00 |
| false_block_rate / error_rate | 0.000 / 0.000 | ≤ 0.00 / ≤ 0.02 |
| LLM calls per case (avg) | 1.67–1.68 | — |
| Tokens per run / est. cost per run | ~110k / ~$0.06 | — |

How to read these numbers:

- **The golden set is saturated.** The live model gets every factual, multi-hop and
  tool-routing answer right and abstains on all 11 unanswerable questions. The live gate
  therefore catches regressions but can't show improvements. Harder cases are the next step.
- **The two misses are a labelling question.** For "What is the capital of France?" and "How do
  I reset the BIOS password?" the model refused as out of domain *without* searching first,
  while the dataset expects a `doc_lookup` before abstaining. The system prompt only requires a
  search for policy and runbook questions, so either the label or the prompt should change.
- **Latency is not representative.** P50 was about 4.5 s and P95 about 55 s. The tail comes
  from free-tier pacing and retries on Gemini 503 "high demand" errors (33–38 per run; 1–4
  calls per run fell back to the second model), not from model speed.
- **Cost is an estimate** at paid-tier list prices (`config.py`). Free-tier usage is not
  billed.

## Observability

- **Traces:** one trace per query, with root `copilot.query` (CHAIN). It contains
  `cache.lookup`, `guardrails.input`, `agent.run` (AGENT), `llm.generate` (LLM, with model and
  token counts), `tool.*` (TOOL), `retrieval.hybrid` (RETRIEVER) and `rerank` (RERANKER).
  `trace_id` is returned to the client. Span attributes only ever hold redacted text.
- **Cache:** exact match first, then semantic match (cosine ≥ 0.95). Entries are namespaced by
  corpus version, model, prompt hash and answer-shaping settings, so re-ingesting invalidates
  them. A semantic hit also requires identical *salient tokens* (dates, numbers, service
  names), so "p95 on 12-03" never returns the answer for "p95 on 12-04".
- **Telemetry:** P50/P95/P99 latency, both overall and uncached; tokens; estimated USD cost from
  per-model prices in `config.py` (estimates only); cache, abstain, block and error rates. A
  durable SQLite log backs lifetime totals.

## Configuration

All settings are environment variables (see `.env.example` and `src/rag_eval_ops/config.py`).
The most important ones:

| Variable | Default | Notes |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | `heuristic` selects the offline extractive policy |
| `GEMINI_MODEL` / `GEMINI_FALLBACK_MODEL` | `gemini-3.5-flash-lite` / `gemini-3.1-flash-lite` | Fallback is used after retries are exhausted or on a non-retryable error |
| `EMBEDDING_PROVIDER` | `gemini` | `hashing` is offline. Each embedder gets its own Qdrant collection |
| `QDRANT_URL` | `http://localhost:6333` | `:memory:` runs in-process |
| `RERANKER` | `threshold` | `cross_encoder` requires `pip install '.[rerank]'`; `none` keeps RRF order |
| `ABSTAIN_THRESHOLD` | `0.30` | Minimum relevance of a cited chunk |
| `AGENT_MAX_STEPS` | `4` | Hard cap on LLM calls per query |
| `LLM_MAX_RPM` | unset | Client-side requests/minute cap per model. Use `14` for a free-tier key (15 RPM), so bursts don't fall back on 429s |
| `CACHE_BACKEND` | `sqlite` | `redis` (falls back to SQLite if Redis is unreachable) or `none` |
| `TRACING_ENABLED` / `OTEL_EXPORTER_OTLP_ENDPOINT` | `true` / Phoenix `:6006/v1/traces` | `PHOENIX_API_KEY` for auth-enabled Phoenix |

## Development

```bash
uv run ruff check . && uv run ruff format --check .
uv run pytest -q
uv run python scripts/build_sample_pdf.py # regenerate the sample PDF
uv run python scripts/calibrate_embeddings.py  # measure embedding similarity floor/ceiling
```

CI (`.github/workflows/ci.yml`) runs lint, the offline tests, the offline eval gate (the report
is posted to the job summary), and a Docker Compose smoke test that also evaluates the running
container over HTTP. A manual `workflow_dispatch` input runs the live eval using the
`GEMINI_API_KEY` repository secret.

### Project layout

```text
src/rag_eval_ops/
  config.py  schemas.py  main.py  container.py  service.py  embeddings.py  text.py
  ingestion/  chunker.py  indexer.py
  retrieval/  hybrid.py  reranker.py
  agent/      llm.py  tools.py  router.py  guardrails.py
  observability/  tracing.py  cache.py  telemetry.py
  evals/      metrics.py  runner.py
data/corpus/          7 Markdown docs + 1 PDF (fictional "Kestrel" platform)
data/golden_dataset.jsonl
tests/                222 offline tests
```

## Known limitations

- The Gemini embedding relevance calibration (`similarity_floor`/`similarity_ceiling` in
  `embeddings.py`) was measured on this corpus with `scripts/calibrate_embeddings.py`.
  Re-measure it when you change the corpus or the embedding model.
- The live model saturates the golden set (see Recorded results). It needs harder cases
  before the live gate can tell a better model or prompt from a worse one.
- Citation faithfulness is lexical. It catches unsupported numbers and off-topic sentences, but
  not subtle semantic contradictions. An LLM judge would complement it.
- Injection detection is a weighted rule ensemble. It is robust to common obfuscation, but it
  is not a substitute for least-privilege tools, which is why the tools are read-only and
  sandboxed.
- Phoenix authentication is disabled in the local Compose file, whose ports are bound to
  localhost. Enable `PHOENIX_ENABLE_AUTH` for any shared deployment.

## License

MIT — see [LICENSE](LICENSE).
