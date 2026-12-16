"""Copilot service: request-level orchestration shared by the HTTP API and the eval runner.

root span (CHAIN) -> input guardrail pre-check -> cache lookup (exact, then semantic)
  -> miss: agent router -> cache store -> telemetry record
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from rag_eval_ops.agent.llm import LLMError, estimate_cost_usd
from rag_eval_ops.agent.router import AgentResult, AgentRouter
from rag_eval_ops.config import Settings
from rag_eval_ops.observability.cache import CacheHit, NullCache, ResponseCache
from rag_eval_ops.observability.telemetry import RequestRecord, TelemetryRecorder
from rag_eval_ops.observability.tracing import current_trace_id
from rag_eval_ops.schemas import QueryRequest, QueryResponse, Redaction, ToolCallRecord, Usage

log = logging.getLogger(__name__)
tracer = trace.get_tracer("rag_eval_ops.service")


def _preview(output: object, n: int = 300) -> str:
    text = json.dumps(output, default=str) if output is not None else ""
    return text if len(text) <= n else text[:n] + "…"


def to_response(result: AgentResult, settings: Settings, latency_ms: float) -> QueryResponse:
    sources = list(dict.fromkeys(h.chunk.source for h in result.retrieved))
    return QueryResponse(
        answer=result.answer,
        citations=result.citations,
        abstained=result.abstained,
        blocked=result.blocked,
        block_reason=result.block_reason,
        tool_calls=[
            ToolCallRecord(
                name=r.name,
                input=r.input,
                ok=r.ok,
                output_preview=_preview(r.output),
                error=r.error,
                latency_ms=r.latency_ms,
            )
            for r in result.tool_results
        ],
        retrieved_chunk_ids=[h.chunk_id for h in result.retrieved],
        retrieved_sources=sources,
        max_relevance=result.max_relevance,
        steps=result.steps,
        redactions=[Redaction(kind=k, count=v) for k, v in sorted(result.redactions.items())],
        model=result.model,
        usage=Usage(
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            llm_calls=result.llm_calls,
            est_cost_usd=estimate_cost_usd(
                result.model, result.input_tokens, result.output_tokens, settings.model_pricing
            ),
        ),
        latency_ms=round(latency_ms, 2),
    )


class CopilotService:
    def __init__(
        self,
        router: AgentRouter,
        settings: Settings,
        *,
        cache: ResponseCache | None = None,
        telemetry: TelemetryRecorder | None = None,
        embed: Callable[[str], list[float]] | None = None,
        namespace: Callable[[], str] = lambda: "default",
    ) -> None:
        self.router = router
        self.settings = settings
        self.cache = cache or NullCache()
        self.telemetry = telemetry or TelemetryRecorder()
        self.embed = embed
        self.namespace = namespace

    async def query(self, req: QueryRequest) -> QueryResponse:
        t0 = time.perf_counter()
        with tracer.start_as_current_span("copilot.query") as span:
            span.set_attribute("openinference.span.kind", "CHAIN")
            trace_id = current_trace_id()
            check = self.router.guardrails.check_input(req.question)
            span.set_attribute("input.value", check.text)  # redacted

            use_cache = req.use_cache and not check.blocked and self.cache.backend != "none"
            namespace = self.namespace()
            embedding: list[float] | None = None
            if use_cache:
                with tracer.start_as_current_span("cache.lookup") as cspan:
                    cspan.set_attribute("cache.backend", self.cache.backend)
                    embedding = await self._embed(check.text)
                    hit = await self._cache_get(namespace, check.text, embedding)
                    cspan.set_attribute("cache.hit", hit is not None)
                    if hit:
                        cspan.set_attribute("cache.kind", hit.kind)
                        cspan.set_attribute("cache.similarity", round(hit.similarity, 4))
                if hit:
                    latency = (time.perf_counter() - t0) * 1000
                    resp = hit.response.model_copy(
                        update={
                            "cached": True,
                            "latency_ms": round(latency, 2),
                            "trace_id": trace_id,
                            "usage": Usage(),  # this request spent no tokens
                        }
                    )
                    span.set_attribute("output.value", resp.answer)
                    self._record(resp, latency, trace_id, cache_hit=True)
                    return resp

            try:
                result = await self.router.run(req.question)
            except LLMError as exc:
                latency = (time.perf_counter() - t0) * 1000
                span.set_status(Status(StatusCode.ERROR, str(exc)))
                self.telemetry.record(
                    RequestRecord(latency_ms=latency, error=True, trace_id=trace_id)
                )
                raise

            latency = (time.perf_counter() - t0) * 1000
            resp = to_response(result, self.settings, latency)
            resp.trace_id = trace_id
            if use_cache and not resp.blocked:
                await self._cache_set(namespace, check.text, embedding, resp)
            span.set_attribute("output.value", resp.answer)
            span.set_attribute(
                "llm.token_count.total", resp.usage.input_tokens + resp.usage.output_tokens
            )
            self._record(resp, latency, trace_id, cache_hit=False)
            return resp

    # The cache is an optimisation: its failures (Redis restart, disk full, embedder outage)
    # are logged and treated as a miss / skipped write, never surfaced to the caller.
    async def _cache_get(
        self, namespace: str, question: str, embedding: list[float] | None
    ) -> CacheHit | None:
        try:
            return await asyncio.to_thread(self.cache.get, namespace, question, embedding)
        except Exception as exc:
            log.warning("cache get failed (%s); treating as miss", type(exc).__name__)
            trace.get_current_span().set_attribute("cache.error", type(exc).__name__)
            return None

    async def _cache_set(
        self, namespace: str, question: str, embedding: list[float] | None, resp: QueryResponse
    ) -> None:
        try:
            await asyncio.to_thread(self.cache.set, namespace, question, embedding, resp)
        except Exception as exc:
            log.warning("cache set failed (%s); response not cached", type(exc).__name__)

    async def _embed(self, text: str) -> list[float] | None:
        if self.embed is None:
            return None
        try:
            return await asyncio.to_thread(self.embed, text)
        except Exception as exc:  # semantic lookup is optional; exact match still works
            log.warning("query embedding failed (%s); exact-match cache only", type(exc).__name__)
            return None

    def _record(
        self, resp: QueryResponse, latency_ms: float, trace_id: str | None, *, cache_hit: bool
    ) -> None:
        self.telemetry.record(
            RequestRecord(
                latency_ms=latency_ms,
                model=resp.model,
                input_tokens=resp.usage.input_tokens,
                output_tokens=resp.usage.output_tokens,
                cost_usd=resp.usage.est_cost_usd,
                llm_calls=resp.usage.llm_calls,
                tool_calls=len(resp.tool_calls),
                cache_hit=cache_hit,
                abstained=resp.abstained,
                blocked=resp.blocked,
                trace_id=trace_id,
            )
        )
