"""Request telemetry: tokens, estimated cost, latency percentiles, cache/abstain/block rates.

A rolling in-memory window feeds `/metrics` (cheap, O(window)); every request is also appended
to a SQLite log for lifetime totals and offline analysis.
"""

from __future__ import annotations

import math
import sqlite3
import threading
import time
from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile (same as numpy's default 'linear' method)."""
    if not 0 <= p <= 100:
        raise ValueError("p must be in [0, 100]")
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * p / 100
    lo, hi = math.floor(rank), math.ceil(rank)
    if lo == hi:
        return float(ordered[lo])
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo))


@dataclass
class RequestRecord:
    latency_ms: float
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    llm_calls: int = 0
    tool_calls: int = 0
    cache_hit: bool = False
    abstained: bool = False
    blocked: bool = False
    error: bool = False
    trace_id: str | None = None
    ts: float = field(default_factory=time.time)


class TelemetryRecorder:
    def __init__(self, db_path: Path | None = None, window: int = 1000) -> None:
        self._window: deque[RequestRecord] = deque(maxlen=window)
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        if db_path is not None:
            db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(db_path, check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute(
                """CREATE TABLE IF NOT EXISTS requests (
                    ts REAL, latency_ms REAL, model TEXT, input_tokens INTEGER,
                    output_tokens INTEGER, cost_usd REAL, llm_calls INTEGER, tool_calls INTEGER,
                    cache_hit INTEGER, abstained INTEGER, blocked INTEGER, error INTEGER,
                    trace_id TEXT)"""
            )
            self._conn.commit()

    def record(self, rec: RequestRecord) -> None:
        with self._lock:
            self._window.append(rec)
            if self._conn is not None:
                row = asdict(rec)
                self._conn.execute(
                    "INSERT INTO requests VALUES (:ts, :latency_ms, :model, :input_tokens, "
                    ":output_tokens, :cost_usd, :llm_calls, :tool_calls, :cache_hit, "
                    ":abstained, :blocked, :error, :trace_id)",
                    row,
                )
                self._conn.commit()

    def lifetime(self) -> dict[str, Any]:
        if self._conn is None:
            return {}
        with self._lock:
            count, cost, tokens = self._conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(cost_usd), 0), "
                "COALESCE(SUM(input_tokens + output_tokens), 0) FROM requests"
            ).fetchone()
        return {"requests": count, "cost_usd": round(cost, 6), "tokens": tokens}

    def summary(self) -> dict[str, Any]:
        with self._lock:
            records = list(self._window)
        n = len(records)

        def rate(pred: Any) -> float:
            return round(sum(1 for r in records if pred(r)) / n, 4) if n else 0.0

        def latency_stats(values: list[float]) -> dict[str, float]:
            return {
                "p50": round(percentile(values, 50), 2),
                "p95": round(percentile(values, 95), 2),
                "p99": round(percentile(values, 99), 2),
                "mean": round(sum(values) / len(values), 2) if values else 0.0,
                "max": round(max(values), 2) if values else 0.0,
            }

        input_tokens = sum(r.input_tokens for r in records)
        output_tokens = sum(r.output_tokens for r in records)
        cost = sum(r.cost_usd for r in records)
        return {
            "window_size": n,
            "requests_by_model": dict(Counter(r.model for r in records if r.model)),
            "latency_ms": latency_stats([r.latency_ms for r in records]),
            "latency_ms_uncached": latency_stats(
                [r.latency_ms for r in records if not r.cache_hit and not r.blocked]
            ),
            "tokens": {
                "input": input_tokens,
                "output": output_tokens,
                "total": input_tokens + output_tokens,
                "avg_per_request": round((input_tokens + output_tokens) / n, 1) if n else 0.0,
            },
            "cost_usd": {
                "total": round(cost, 6),
                "avg_per_request": round(cost / n, 8) if n else 0.0,
            },
            "rates": {
                "cache_hit": rate(lambda r: r.cache_hit),
                "abstain": rate(lambda r: r.abstained),
                "block": rate(lambda r: r.blocked),
                "error": rate(lambda r: r.error),
            },
            "avg_llm_calls": round(sum(r.llm_calls for r in records) / n, 2) if n else 0.0,
            "lifetime": self.lifetime(),
        }

    def prometheus(self) -> str:
        s = self.summary()
        lines = [
            "# HELP rag_requests_window Requests in the rolling telemetry window.",
            "# TYPE rag_requests_window gauge",
            f"rag_requests_window {s['window_size']}",
            "# HELP rag_latency_ms Request latency percentiles over the window.",
            "# TYPE rag_latency_ms gauge",
        ]
        for q in ("p50", "p95", "p99"):
            lines.append(f'rag_latency_ms{{quantile="0.{q[1:]}"}} {s["latency_ms"][q]}')
        lines += [
            "# TYPE rag_tokens_total gauge",
            f'rag_tokens_total{{kind="input"}} {s["tokens"]["input"]}',
            f'rag_tokens_total{{kind="output"}} {s["tokens"]["output"]}',
            "# TYPE rag_cost_usd_total gauge",
            f"rag_cost_usd_total {s['cost_usd']['total']}",
        ]
        for name, value in s["rates"].items():
            lines.append(f'rag_rate{{kind="{name}"}} {value}')
        return "\n".join(lines) + "\n"
