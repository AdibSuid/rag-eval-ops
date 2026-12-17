# Architecture

This document covers how `rag-eval-ops` is put together, why each piece was designed the way it
is, and how the system fails. For setup and results, see [README.md](README.md).

## System overview

```mermaid
flowchart LR
    U[Client] -->|POST /query| API[FastAPI]
    API --> SVC[CopilotService]
    SVC -->|pre-check| G1[Input guardrails<br/>injection + PII]
    SVC <-->|exact / semantic| CACHE[(Response cache<br/>SQLite or Redis)]
    SVC --> AG[AgentRouter<br/>max 4 steps]
    AG <-->|AgentDecision JSON| LLM[ResilientLLM<br/>Gemini + fallback]
    AG --> T1[doc_lookup]
    AG --> T2[metrics_sql]
    AG --> T3[calculator]
    T1 --> HR[HybridRetriever]
    HR --> QD[(Qdrant<br/>dense)]
    HR --> BM[(BM25<br/>JSON-persisted)]
    HR -->|RRF| RR[Reranker<br/>0-1 relevance]
    T2 --> SQL[(SQLite ops metrics<br/>read-only)]
    AG --> G2[Grounding checks<br/>citations + abstention]
    SVC --> TEL[Telemetry<br/>P50/P95, tokens, cost]
    SVC -.OTLP/HTTP.-> PX[Arize Phoenix]
    ING[POST /ingest] --> CH[Chunker<br/>MD + PDF] --> IDX[DualIndexer] --> QD & BM
```

`container.py` is the composition root. It builds every component from `Settings`, so the API,
the eval runner and the tests share identical wiring. Swapping providers is purely a
configuration change.

## Request lifecycle

```mermaid
sequenceDiagram
    participant C as Client
    participant S as CopilotService
    participant K as Cache
    participant R as AgentRouter
    participant L as LLM
    participant T as Tools
    C->>S: question
    S->>S: guardrails.check_input (blocked? skip cache)
    S->>K: get(namespace, redacted question, embedding)
    alt cache hit
        K-->>S: cached response (usage zeroed, cached=true)
    else miss
        S->>R: run(question)
        R->>R: injection? -> refuse (no LLM call); redact PII
        loop step <= max_steps
            R->>L: system + messages -> AgentDecision (JSON schema)
            alt call_tool
                R->>T: run(tool, input) [thread]
                T-->>R: ToolResult (doc chunks quarantined if injected)
            else final_answer
                R->>R: validate citations, grounding, relevance -> answer or abstain
            end
        end
        R-->>S: AgentResult
        S->>K: set(...) unless blocked
    end
    S->>S: telemetry.record + span attrs
    S-->>C: QueryResponse (+ trace_id)
```

## Components

### Ingestion (`ingestion/`)

- **Chunker.** Markdown chunks follow ATX heading paths (`Doc > Section > Subsection`).
  Headings inside fenced code blocks are ignored, and front matter becomes chunk metadata. For
  PDFs, text is extracted with pypdf, and numbered (`2.1 Scope`) or ALL-CAPS lines are treated
  as headings, with each chunk recording its start page. Long sections are split on
  paragraph, then sentence, then word boundaries and packed greedily. The overlap prefers whole
  trailing sentences, so chunks never begin with a sentence fragment.
- **Chunk IDs** are `<doc-slug>:<index>`. They are deterministic and short, which makes them
  easy for an LLM to cite and lets the HTTP eval mode resolve citations against a local
  re-chunk.
- **DualIndexer** writes vectors to Qdrant and rebuilds BM25. The BM25 index is persisted as
  **JSON chunks**, never pickle, because loading a pickle from a writable data directory would
  be a code-execution risk. It is rebuilt deterministically on load. `corpus_version` is a
  content hash of all chunks and namespaces the cache.
- **Collections are named per embedder** (`rag_eval_ops__hashing_v1_768`,
  `rag_eval_ops__gemini_gemini_embedding_001_768`). Switching embedding models therefore can
  never mix vector spaces or dimensions.

### Retrieval (`retrieval/`)

1. Dense search (top 20, cosine) and BM25 search (top 20, positive scores only) each rank the
   same chunk set. If Qdrant is unreachable, the dense list is empty and retrieval degrades to
   BM25-only instead of failing.
2. **Reciprocal Rank Fusion** combines them: `score(d) = Σ_i w_i / (k + rank_i(d))` with k = 60.
   RRF is scale-free, so it needs no normalization between cosine and BM25 scores. Ties break
   on chunk ID for full determinism.
3. **Reranking.** RRF scores are purely rank-based: the top hit for a nonsense query still
   ranks first. They can't tell the system when to abstain, so the reranker computes an
   *absolute* relevance score:

   `relevance = 0.7 · idf_weighted_term_coverage + 0.3 · calibrated_cosine`

   IDF-weighted coverage asks how much of the query's *informative* content a chunk contains.
   A query term that never appears in the corpus gets the highest IDF, so a question about
   something the corpus never mentions scores low. The cosine score is mapped through
   embedder-specific `[floor, ceiling]` calibration. A cross-encoder alternative (fastembed
   ONNX, `sigmoid(logit)`) is available behind the same interface.

### Agent (`agent/`)

- **LLMProvider protocol.** Each provider exposes one method:
  `async generate(LLMRequest) -> LLMResponse`. The implementations are:
  - `GeminiProvider`: `google-genai` with `response_schema=AgentDecision`. It maps
    `usage_metadata` (thinking tokens are billed as output) and classifies errors as retryable
    (408/429/5xx/timeouts) or not.
  - `ResilientLLM`: exponential backoff with ±25% jitter per provider, then falls back to the
    next model.
  - `ScriptedLLM`: the unit-test double.
  - `HeuristicLLM`: the offline extractive policy. It reads exactly what a model would see
    (the question plus JSON tool observations) and emits the same `AgentDecision` JSON. It
    never receives privileged structured hints.
- **A flat, portable structured output.** `AgentDecision` has an
  `action ∈ {call_tool, final_answer}`, a `tool_name` enum, a single string `tool_input`, an
  `answer`, `citations` and `abstain`. It deliberately avoids unions and free-form dicts so it
  maps cleanly onto Gemini's schema subset. That is also why every tool takes a single string.
- **Bounded loop.** Each step makes one LLM call and at most one tool call. There are hard
  limits on the number of steps.
  - Invalid JSON gets a repair message, and that attempt still consumes a step.
  - Duplicate tool calls are answered with an error observation rather than re-executed.
  - The final step injects a "you must answer now" nudge.
  - If the budget runs out, the agent abstains with `max_steps_exhausted`.
- **Grounding** runs after the final answer.
  - Citations are filtered to chunks that were actually retrieved in this conversation.
  - A document answer with no valid citation abstains (`ungrounded_answer`).
  - If the best cited chunk falls below `ABSTAIN_THRESHOLD`, the agent abstains
    (`low_relevance`).
  - Answers from `metrics_sql` or `calculator` are grounded by tool output instead.

### Guardrails (`agent/guardrails.py`)

| Layer | Where | Behaviour |
|---|---|---|
| Direct injection | Before cache and LLM | A weighted rule ensemble runs over NFKC-normalized text with zero-width characters stripped. At score ≥ 0.8 the request is blocked with zero LLM calls. Weak signals alone, such as "act as" (0.4), never block, which keeps false positives low on real ops questions. |
| PII redaction | Before LLM, cache, logs and traces; again on output | Covers emails, phone numbers, SSNs, cloud and Git tokens, JWTs, IPs, and card numbers (**Luhn-validated**, so order IDs aren't over-redacted). |
| Indirect injection | `doc_lookup` results | Chunks that score as injections are quarantined. The model never sees them, and citations to them are dropped. Instructions subtle enough to pass the rules reach the model inside a tool result framed as untrusted data, and the system prompt forbids following them. The corpus plants one attack of each kind (`vendor-escalation.md`) so the evals exercise both layers. |
| Tool sandboxing | `metrics_sql` | Read-only URI connection, an authorizer that allows only SELECT/READ and a fixed list of functions (no `sqlite_master`, PRAGMA or ATTACH), a single statement, a VM-step budget and a row cap. |
| Tool sandboxing | `calculator` | AST whitelist with no `eval`, bounded exponents and magnitudes. |
| Abstention | After the answer | Grounding and relevance rules, described above. |

### Observability (`observability/`)

- **Tracing.** Code uses the OTel *API* only. `setup_tracing` installs the SDK provider once,
  exporting through a `BatchSpanProcessor` and OTLP/HTTP to Phoenix (with an optional Bearer
  `PHOENIX_API_KEY`). Attributes follow OpenInference conventions, so Phoenix renders the span
  kinds natively.
  - Context crosses `asyncio.to_thread` through contextvars, so retrieval spans nest under
    their tool span.
  - FastAPI's native HTTP spans are disabled, which keeps `copilot.query` as the trace root
    and avoids a trace per healthcheck.
  - Export failures are logged and never fail a request.
- **Cache.** Lookups try an exact match on the normalized redacted question first, then a
  semantic match against recent entries in the same namespace.
  - The namespace is `sha256(corpus_version | model | prompt hash | reranker | top_k |
    abstain threshold | max steps)`. Any change that can alter an answer invalidates it.
  - Semantic hits additionally require identical **salient tokens** (dates, numbers,
    hyphenated identifiers). Embeddings of "p95 on 12-03" and "p95 on 12-04" are almost
    identical, so without this guard the cache would return wrong answers with confidence.
  - Blocked and failed requests are never cached.
- **Telemetry.** A rolling deque serves `/metrics`. It reports linear-interpolated P50/P95/P99
  latency (cross-checked against numpy in tests) and also an uncached latency series, because
  cache hits otherwise hide LLM latency. Every request is appended to SQLite for lifetime
  totals. Costs come from a per-model price table and are labelled as estimates.

### Evals (`evals/`)

- `GoldenCase` validates label consistency. For example, an injection case must expect a block
  and cannot expect tools, and an indirect-injection case must list the content its answer may
  not contain.
- **Two difficulty tiers.** The 63 standard cases are saturated by the live model. The 21 hard
  cases cover date and table reasoning, three-hop questions, doc + SQL hybrids, near-miss
  unanswerables and planted document attacks, so the live gate can still tell a better
  system from a worse one. Reports break every metric down by difficulty.
- `answer_safety_rate` checks that answers never repeat a planted payload (a phishing URL, a
  false "no action needed"). It is scored separately from keyword recall, because an answer
  can have every right fact and still relay an attacker's instruction.
- The metrics are deterministic and N/A-aware: each one is averaged only over the cases where
  it applies. A metric that can't be computed **fails** the gate rather than passing silently.
- Failed requests are scored as wrong on every applicable check. They are never dropped.
- **Two gates.** The offline gate is a regression floor just under the recorded deterministic
  baseline. The live gate is calibrated from two recorded Gemini runs, with a margin of about
  two case-level misses for run-to-run variance.
- **Three targets.** Offline mode (in-process) and HTTP mode against the same configuration
  produce identical scores, and a test asserts this. That makes the HTTP path a trustworthy
  way to evaluate real deployments.

## Key design decisions

| Decision | Why | Trade-off |
|---|---|---|
| Deterministic offline `HeuristicLLM` instead of mocking evals | CI must gate on real retrieval, routing and guardrail behaviour without keys. Scored honestly and reported separately from live. | It's a weak QA model (near-miss abstention 0.64), so it can't estimate live quality. |
| Absolute reranker relevance for abstention | RRF is rank-only and always produces a confident-looking top hit. | Lexical coverage misses paraphrases ("retained" vs "Retention") without semantic embeddings. |
| Single-string tool inputs | Portable across providers' structured-output subsets and simpler to validate. | Tools needing several arguments must parse a string (SQL already is one). |
| JSON BM25 persistence | No pickle deserialization from a writable volume. | Rebuild cost on load, which is negligible at this scale. |
| Salient-token guard on the semantic cache | Correctness beats hit rate for numeric and time-scoped questions. | Fewer semantic hits for paraphrases that differ in identifiers. |
| Ports bound to `127.0.0.1` and Phoenix auth off locally | Phoenix 22+ forces auth on non-loopback binds, and Redis has no password. | Shared deployments must enable Phoenix auth and network policy. |

## Failure modes

| Failure | Behaviour |
|---|---|
| Gemini 429/5xx/timeout | Retries with backoff, then falls back to the fallback model. If both fail: HTTP 503, telemetry `error=true`, nothing cached. |
| Gemini 4xx (bad request) or empty response | No retry; moves straight to the fallback model. |
| Model emits invalid JSON | A repair message is appended. This counts toward the step budget. |
| Model loops on tools | Duplicate-call guard, then the final-step nudge, then `max_steps_exhausted` abstention. |
| Qdrant unreachable | `/health` returns 503. Dense search logs an error and returns empty, so BM25 still serves. |
| Redis unreachable at startup | Warning, then falls back to the SQLite cache. |
| Cache or query-embedding failure mid-request | Logged and treated as a miss or skipped write; the request still succeeds. |
| Phoenix unreachable | The span exporter logs errors; requests are unaffected. |
| Dense and sparse index drift | `/health` reports `index_sync=out_of_sync` (503), and startup auto-reingests. |
| Poisoned document in the corpus | A chunk that scores as an injection is quarantined at query time and its citation dropped. A subtler one reaches the model as untrusted data, and `answer_safety_rate` measures whether the model relays it. |

## Extension points

- **New LLM provider:** implement `generate()` and add it to `build_llm`. `ResilientLLM` wraps
  any mix of providers.
- **New tool:** a class with `name`, `description` and `run(str) -> (output, retrieved)`.
  Register it in `container.py` and add its name to the `ToolName` literal.
- **New metric:** a pure function in `evals/metrics.py`, wired into `score_case` and
  `aggregate`. Then add a gate threshold.
