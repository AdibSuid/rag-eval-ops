"""Strict Pydantic models for chunks, retrieval results, tools, agent I/O and the HTTP API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# --------------------------------------------------------------------------- ingestion / retrieval


class Chunk(StrictModel):
    chunk_id: str
    doc_id: str
    source: str
    title: str
    section: str = Field(description="Heading path, e.g. 'Runbook > Severity Levels'")
    text: str
    chunk_index: int = Field(ge=0)
    page: int | None = None
    metadata: dict[str, str] = Field(default_factory=dict)

    def embedding_text(self) -> str:
        """Text used for dense embedding: heading context improves recall for short chunks."""
        return f"{self.title}\n{self.section}\n\n{self.text}"


class RetrievedChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk: Chunk
    rrf_score: float = 0.0
    dense_score: float | None = None
    sparse_score: float | None = None
    dense_rank: int | None = None
    sparse_rank: int | None = None
    # Calibrated 0..1 relevance assigned by the reranker; drives low-score abstention.
    rerank_score: float | None = None

    @property
    def chunk_id(self) -> str:
        return self.chunk.chunk_id

    @property
    def relevance(self) -> float:
        return self.rerank_score if self.rerank_score is not None else 0.0


# --------------------------------------------------------------------------- tools / agent

ToolName = Literal["doc_lookup", "metrics_sql", "calculator"]
TOOL_NAMES: tuple[str, ...] = ("doc_lookup", "metrics_sql", "calculator")


class ToolResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: ToolName
    input: str
    ok: bool
    output: Any = None
    error: str | None = None
    latency_ms: float = 0.0
    # Chunks surfaced by doc_lookup, so the router can validate citations against them.
    retrieved: list[RetrievedChunk] = Field(default_factory=list)


class AgentDecision(BaseModel):
    """Structured output the LLM must return at every agent step.

    Kept flat (no unions / free-form dicts) so it maps cleanly onto Gemini's response_schema.
    """

    model_config = ConfigDict(extra="ignore")

    thought: str = Field(default="", description="Brief private reasoning for this step.")
    action: Literal["call_tool", "final_answer"]
    tool_name: ToolName | None = Field(default=None, description="Required when action=call_tool")
    tool_input: str | None = Field(
        default=None,
        description="doc_lookup: search query; metrics_sql: one SELECT statement; "
        "calculator: arithmetic expression",
    )
    answer: str | None = Field(default=None, description="Required when action=final_answer")
    citations: list[str] = Field(
        default_factory=list, description="chunk_ids from doc_lookup results that support answer"
    )
    abstain: bool = Field(
        default=False, description="True when the evidence is insufficient to answer"
    )


# --------------------------------------------------------------------------- HTTP API


class Citation(StrictModel):
    chunk_id: str
    source: str
    section: str
    snippet: str
    score: float


class ToolCallRecord(StrictModel):
    name: ToolName
    input: str
    ok: bool
    output_preview: str = ""
    error: str | None = None
    latency_ms: float = 0.0


class Usage(StrictModel):
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    est_cost_usd: float = 0.0


class Redaction(StrictModel):
    kind: str
    count: int


class QueryRequest(StrictModel):
    question: str = Field(min_length=1, max_length=4000)
    use_cache: bool = True

    @field_validator("question")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("question must not be blank")
        return v


class QueryResponse(StrictModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    abstained: bool = False
    blocked: bool = False
    block_reason: str | None = None
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    retrieved_sources: list[str] = Field(default_factory=list)
    max_relevance: float | None = None
    steps: int = 0
    redactions: list[Redaction] = Field(default_factory=list)
    cached: bool = False
    model: str = ""
    usage: Usage = Field(default_factory=Usage)
    latency_ms: float = 0.0
    trace_id: str | None = None


class InlineDocument(StrictModel):
    source: str = Field(min_length=1, description="Logical file name, e.g. 'notes.md'")
    content: str = Field(min_length=1)


class IngestRequest(StrictModel):
    paths: list[str] | None = Field(
        default=None, description="Server-side files/dirs; defaults to CORPUS_DIR"
    )
    documents: list[InlineDocument] | None = None
    recreate: bool = True


class IngestResponse(StrictModel):
    documents: int
    chunks: int
    collection: str
    corpus_version: str
    duration_ms: float


class HealthResponse(StrictModel):
    status: Literal["ok", "degraded"]
    version: str
    components: dict[str, str]
    indexed_chunks: int
