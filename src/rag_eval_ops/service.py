"""Copilot service: the request-level orchestration shared by the HTTP API and the eval runner."""

from __future__ import annotations

import json
import logging
import time

from rag_eval_ops.agent.llm import estimate_cost_usd
from rag_eval_ops.agent.router import AgentResult, AgentRouter
from rag_eval_ops.config import Settings
from rag_eval_ops.schemas import QueryRequest, QueryResponse, Redaction, ToolCallRecord, Usage

log = logging.getLogger(__name__)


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
    def __init__(self, router: AgentRouter, settings: Settings) -> None:
        self.router = router
        self.settings = settings

    async def query(self, req: QueryRequest) -> QueryResponse:
        t0 = time.perf_counter()
        result = await self.router.run(req.question)
        return to_response(result, self.settings, (time.perf_counter() - t0) * 1000)
