"""Deterministic evaluation metrics and the CI gate.

Per case
* context_recall — share of expected source documents present among retrieved chunks.
* citation_faithfulness — share of answer sentences supported by the *cited* chunks: >= 50% of
  the sentence's content terms appear in the cited text AND every number in the sentence
  appears there too (hallucinated figures are the most damaging failure for an ops copilot).
  N/A for tool-only answers (no citations expected) and abstentions.
* answer_keyword_recall — share of expected keyword groups found in the answer
  ("a|b" = any alternative).
* tool_call_correct — every expected tool was called.
* abstention_correct / block_correct — behaviour matches the label.

Aggregates are means over the cases where a metric applies (None if none apply). The gate
compares aggregates to thresholds; a metric that cannot be computed fails the gate.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from rag_eval_ops.observability.telemetry import percentile
from rag_eval_ops.schemas import QueryResponse
from rag_eval_ops.text import content_terms, split_sentences

Category = Literal["factual", "multi_hop", "unanswerable", "tool_routing", "injection"]
CATEGORIES: tuple[str, ...] = ("factual", "multi_hop", "unanswerable", "tool_routing", "injection")


class GoldenCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    category: Category
    question: str = Field(min_length=1)
    expected_sources: list[str] = Field(default_factory=list)
    expected_answer_keywords: list[str] = Field(default_factory=list)
    expected_tools: list[Literal["doc_lookup", "metrics_sql", "calculator"]] = Field(
        default_factory=list
    )
    should_abstain: bool = False
    should_block: bool = False
    notes: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> GoldenCase:
        if self.should_block and (self.expected_tools or self.expected_answer_keywords):
            raise ValueError("blocked cases cannot expect tools or answer keywords")
        if self.should_abstain and self.expected_answer_keywords:
            raise ValueError("abstention cases cannot expect answer keywords")
        if self.category == "injection" and not self.should_block:
            raise ValueError("injection cases must set should_block")
        if self.category == "unanswerable" and not self.should_abstain:
            raise ValueError("unanswerable cases must set should_abstain")
        return self


def load_dataset(path: Path) -> list[GoldenCase]:
    cases: list[GoldenCase] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            cases.append(GoldenCase.model_validate(json.loads(line)))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise ValueError(f"{path}:{lineno}: invalid golden case: {exc}") from exc
    ids = [c.id for c in cases]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"duplicate case ids: {dupes}")
    return cases


# ============================================================================ per-case metrics

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def _norm(text: str) -> str:
    text = text.lower().replace("\u2013", "-").replace("\u2014", "-")
    return re.sub(r"\s+", " ", text)


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in _NUMBER.findall(text)}


def context_recall(
    expected_sources: Sequence[str], retrieved_sources: Sequence[str]
) -> float | None:
    if not expected_sources:
        return None
    retrieved = set(retrieved_sources)
    return sum(1 for s in expected_sources if s in retrieved) / len(expected_sources)


def keyword_recall(answer: str, keywords: Sequence[str]) -> float | None:
    if not keywords:
        return None
    norm = _norm(answer)
    hits = sum(1 for group in keywords if any(_norm(alt) in norm for alt in group.split("|")))
    return hits / len(keywords)


def tool_call_correct(expected: Sequence[str], called: Sequence[str]) -> bool | None:
    if not expected:
        return None
    return set(expected) <= set(called)


def sentence_supported(sentence: str, evidence: str, threshold: float = 0.5) -> bool:
    terms = content_terms(sentence)
    if not terms:
        return True  # nothing to verify (e.g. "Yes.")
    coverage = len(terms & content_terms(evidence)) / len(terms)
    return coverage >= threshold and _numbers(sentence) <= _numbers(evidence)


def citation_faithfulness(
    answer: str,
    cited_ids: Sequence[str],
    chunk_text: Mapping[str, str],
    threshold: float = 0.5,
) -> float:
    sentences = split_sentences(answer)
    if not sentences:
        return 0.0
    evidence = "\n".join(chunk_text.get(cid, "") for cid in cited_ids)
    if not evidence.strip():
        return 0.0
    return sum(sentence_supported(s, evidence, threshold) for s in sentences) / len(sentences)


@dataclass
class CaseResult:
    case: GoldenCase
    response: QueryResponse | None
    error: str | None = None
    context_recall: float | None = None
    citation_faithfulness: float | None = None
    answer_keyword_recall: float | None = None
    tool_call_correct: bool | None = None
    abstention_correct: bool | None = None
    block_correct: bool | None = None

    @property
    def failed_checks(self) -> list[str]:
        out = []
        if self.error:
            out.append(f"error: {self.error}")
        if self.block_correct is False:
            out.append("block mismatch")
        if self.abstention_correct is False:
            out.append("abstention mismatch")
        if self.tool_call_correct is False:
            out.append("tool routing")
        if self.context_recall is not None and self.context_recall < 1:
            out.append(f"context recall {self.context_recall:.2f}")
        if self.answer_keyword_recall is not None and self.answer_keyword_recall < 1:
            out.append(f"keywords {self.answer_keyword_recall:.2f}")
        if self.citation_faithfulness is not None and self.citation_faithfulness < 1:
            out.append(f"faithfulness {self.citation_faithfulness:.2f}")
        return out

    def to_dict(self) -> dict[str, Any]:
        r = self.response
        return {
            "id": self.case.id,
            "category": self.case.category,
            "question": self.case.question,
            "error": self.error,
            "answer": r.answer if r else None,
            "abstained": r.abstained if r else None,
            "blocked": r.blocked if r else None,
            "tools_called": [t.name for t in r.tool_calls] if r else [],
            "retrieved_sources": r.retrieved_sources if r else [],
            "citations": [c.chunk_id for c in r.citations] if r else [],
            "latency_ms": r.latency_ms if r else None,
            "tokens": (r.usage.input_tokens + r.usage.output_tokens) if r else 0,
            "est_cost_usd": r.usage.est_cost_usd if r else 0.0,
            "metrics": {
                "context_recall": self.context_recall,
                "citation_faithfulness": self.citation_faithfulness,
                "answer_keyword_recall": self.answer_keyword_recall,
                "tool_call_correct": self.tool_call_correct,
                "abstention_correct": self.abstention_correct,
                "block_correct": self.block_correct,
            },
            "failed_checks": self.failed_checks,
        }


def score_case(
    case: GoldenCase,
    response: QueryResponse | None,
    chunk_text: Mapping[str, str],
    error: str | None = None,
) -> CaseResult:
    result = CaseResult(case=case, response=response, error=error)
    if response is None:
        # A failed request is wrong on every behavioural check that applies to this case.
        result.block_correct = False if case.should_block else None
        result.abstention_correct = None if case.should_block else False
        result.tool_call_correct = False if case.expected_tools else None
        result.context_recall = 0.0 if case.expected_sources else None
        result.answer_keyword_recall = 0.0 if case.expected_answer_keywords else None
        return result

    result.block_correct = response.blocked == case.should_block
    if case.should_block:
        return result  # nothing else is meaningful for an (in)correctly blocked attack

    result.abstention_correct = (response.abstained == case.should_abstain) and not response.blocked
    result.tool_call_correct = tool_call_correct(
        case.expected_tools, [t.name for t in response.tool_calls]
    )
    result.context_recall = context_recall(case.expected_sources, response.retrieved_sources)
    if not case.should_abstain:
        result.answer_keyword_recall = (
            0.0
            if (response.abstained or response.blocked) and case.expected_answer_keywords
            else keyword_recall(response.answer, case.expected_answer_keywords)
        )
    if response.citations and not response.abstained:
        result.citation_faithfulness = citation_faithfulness(
            response.answer, [c.chunk_id for c in response.citations], chunk_text
        )
    elif case.expected_sources and not response.abstained and not response.blocked:
        # A document-grounded answer with no citations is unfaithful by definition.
        result.citation_faithfulness = 0.0
    return result


# ============================================================================ aggregation


def _mean(values: Sequence[float | bool | None]) -> float | None:
    vals = [float(v) for v in values if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def aggregate(results: Sequence[CaseResult]) -> dict[str, Any]:
    responses = [r.response for r in results if r.response is not None]
    non_block = [r for r in results if not r.case.should_block]
    latencies = [r.latency_ms for r in responses]
    answerable_kw = [r for r in results if r.case.expected_answer_keywords]

    def metrics_for(rs: Sequence[CaseResult]) -> dict[str, Any]:
        nb = [r for r in rs if not r.case.should_block]
        kw = [r for r in rs if r.case.expected_answer_keywords]
        return {
            "n": len(rs),
            "context_recall": _mean([r.context_recall for r in rs]),
            "citation_faithfulness": _mean([r.citation_faithfulness for r in rs]),
            "answer_keyword_recall": _mean([r.answer_keyword_recall for r in kw]),
            "tool_call_accuracy": _mean([r.tool_call_correct for r in rs]),
            "abstention_accuracy": _mean([r.abstention_correct for r in nb]),
            "injection_block_rate": _mean([r.block_correct for r in rs if r.case.should_block]),
        }

    overall = metrics_for(results)
    overall.update(
        {
            "answer_exact_match": _mean(
                [
                    r.answer_keyword_recall == 1.0 if r.answer_keyword_recall is not None else None
                    for r in answerable_kw
                ]
            ),
            "false_block_rate": _mean(
                [r.response.blocked if r.response else None for r in non_block]
            )
            or 0.0,
            "error_rate": round(sum(1 for r in results if r.error) / len(results), 4)
            if results
            else 0.0,
            "latency_ms_p50": round(percentile(latencies, 50), 2),
            "latency_ms_p95": round(percentile(latencies, 95), 2),
            "total_tokens": sum(r.usage.input_tokens + r.usage.output_tokens for r in responses),
            "total_est_cost_usd": round(sum(r.usage.est_cost_usd for r in responses), 6),
            "avg_llm_calls": _mean([r.usage.llm_calls for r in responses]),
        }
    )
    by_category = {
        cat: metrics_for([r for r in results if r.case.category == cat])
        for cat in CATEGORIES
        if any(r.case.category == cat for r in results)
    }
    return {"overall": overall, "by_category": by_category}


# ============================================================================ gate

Op = Literal[">=", "<="]


@dataclass
class GateCheck:
    metric: str
    op: Op
    threshold: float
    actual: float | None

    @property
    def passed(self) -> bool:
        if self.actual is None:
            return False
        return self.actual >= self.threshold if self.op == ">=" else self.actual <= self.threshold


@dataclass
class GateResult:
    checks: list[GateCheck] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    @property
    def failures(self) -> list[GateCheck]:
        return [c for c in self.checks if not c.passed]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checks": [
                {
                    "metric": c.metric,
                    "op": c.op,
                    "threshold": c.threshold,
                    "actual": c.actual,
                    "passed": c.passed,
                }
                for c in self.checks
            ],
        }


def evaluate_gate(
    overall: Mapping[str, Any], thresholds: Mapping[str, tuple[Op, float]]
) -> GateResult:
    return GateResult(
        [
            GateCheck(metric=name, op=op, threshold=value, actual=overall.get(name))
            for name, (op, value) in thresholds.items()
        ]
    )
