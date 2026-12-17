"""Deterministic agent tools: doc_lookup, metrics_sql, calculator.

Every tool takes a single string input (keeps the LLM's structured output flat and portable)
and returns a `ToolResult`. Tools never raise to the router; failures become `ok=False`.

Safety:
* metrics_sql — read-only URI connection + SQLite authorizer allow-list (SELECT/READ and a fixed
  set of functions only) + single-statement enforcement + VM-step budget + row cap.
* calculator — AST whitelist evaluation (no eval/exec), bounded exponents and magnitudes.
"""

from __future__ import annotations

import ast
import logging
import math
import operator
import re
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from rag_eval_ops.schemas import RetrievedChunk, ToolResult

log = logging.getLogger(__name__)


class ToolError(Exception):
    """Invalid tool input (reported back to the model, not logged as a server error)."""


class Tool(Protocol):
    name: str
    description: str

    def run(self, tool_input: str) -> tuple[Any, list[RetrievedChunk]]: ...


# ============================================================================ doc_lookup


class DocLookupTool:
    name = "doc_lookup"
    description = (
        "Hybrid (dense + BM25, RRF-fused, reranked) search over the ops knowledge base: "
        "runbooks, policies and standards. Input: a focused natural-language search query. "
        "Returns chunks with chunk_id, source, section, relevance (0-1) and text."
    )

    def __init__(self, search: Callable[[str], list[RetrievedChunk]], max_chars: int = 1500):
        self._search = search
        self.max_chars = max_chars

    def run(self, tool_input: str) -> tuple[Any, list[RetrievedChunk]]:
        query = tool_input.strip()
        if not query:
            raise ToolError("doc_lookup requires a non-empty query")
        hits = self._search(query)
        results = [
            {
                "chunk_id": h.chunk_id,
                "source": h.chunk.source,
                "section": h.chunk.section,
                "relevance": round(h.relevance, 3),
                "text": h.chunk.text[: self.max_chars],
            }
            for h in hits
        ]
        return {"results": results, "count": len(results)}, hits


# ============================================================================ metrics_sql

METRICS_SCHEMA = """\
TABLE service_metrics -- one row per service per day (UTC)
  day TEXT            -- 'YYYY-MM-DD', data available 2026-12-01 .. 2026-12-07
  service TEXT        -- checkout-api | search-api | auth-service |
                      -- payments-worker | inventory-service
  requests INTEGER    -- total requests that day
  error_rate_pct REAL -- percent of requests that failed (e.g. 0.25 means 0.25%)
  p50_latency_ms REAL
  p95_latency_ms REAL
  cost_usd REAL       -- infrastructure cost that day
TABLE deployments
  id INTEGER, day TEXT, service TEXT, release TEXT,
  status TEXT         -- 'succeeded' | 'rolled_back'"""

SEED_VERSION = "2026-12-v2"
_SEED_DAYS = [f"2026-12-{d:02d}" for d in range(1, 8)]
# service: (requests/day, error_rate_pct, p50_ms, p95_ms, cost_usd/day)
_SEED_BASE: dict[str, tuple[int, float, float, float, float]] = {
    "checkout-api": (1_200_000, 0.18, 82, 240, 410.0),
    "search-api": (3_400_000, 0.09, 45, 180, 690.0),
    "auth-service": (2_100_000, 0.02, 18, 95, 220.0),
    "payments-worker": (310_000, 0.30, 640, 1500, 150.0),
    "inventory-service": (900_000, 0.40, 60, 310, 120.0),
}
# Incident days: (service, day) -> overrides
_SEED_INCIDENTS: dict[tuple[str, str], dict[str, float]] = {
    ("checkout-api", "2026-12-04"): {
        "error_rate_pct": 2.4,
        "p50_latency_ms": 140,
        "p95_latency_ms": 612,
    },
    ("search-api", "2026-12-06"): {"error_rate_pct": 1.1, "p95_latency_ms": 420},
    ("payments-worker", "2026-12-02"): {"p95_latency_ms": 2350},
}
_SEED_DEPLOYS = [
    (1, "2026-12-01", "checkout-api", "r2026.12.01-1", "succeeded"),
    (2, "2026-12-02", "search-api", "r2026.12.02-1", "succeeded"),
    (3, "2026-12-03", "auth-service", "r2026.12.03-1", "succeeded"),
    (4, "2026-12-04", "checkout-api", "r2026.12.04-1", "rolled_back"),
    (5, "2026-12-04", "checkout-api", "r2026.12.04-2", "succeeded"),
    (6, "2026-12-05", "inventory-service", "r2026.12.05-1", "succeeded"),
    (7, "2026-12-06", "search-api", "r2026.12.06-1", "rolled_back"),
    (8, "2026-12-07", "payments-worker", "r2026.12.07-1", "succeeded"),
]


def seed_rows() -> list[tuple[Any, ...]]:
    """Deterministic metrics rows (no randomness: golden eval answers depend on them)."""
    rows = []
    for d_idx, day in enumerate(_SEED_DAYS):
        for s_idx, (service, (req, err, p50, p95, cost)) in enumerate(_SEED_BASE.items()):
            v = ((d_idx * 7 + s_idx * 3) % 5) - 2  # -2..2
            row = {
                "requests": round(req * (1 + 0.03 * v)),
                # Clamped: low-error services would otherwise dip below zero.
                "error_rate_pct": round(max(0.0, err + 0.02 * v), 2),
                "p50_latency_ms": float(p50 + 2 * v),
                "p95_latency_ms": float(p95 + 9 * v),
                "cost_usd": round(cost * (1 + 0.03 * v), 2),
            }
            row.update(_SEED_INCIDENTS.get((service, day), {}))
            rows.append(
                (
                    day,
                    service,
                    row["requests"],
                    row["error_rate_pct"],
                    row["p50_latency_ms"],
                    row["p95_latency_ms"],
                    row["cost_usd"],
                )
            )
    return rows


def seed_metrics_db(path: Path) -> None:
    """Create (or refresh if the seed version changed) the ops metrics database."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS _meta (key TEXT PRIMARY KEY, value TEXT)")
        current = conn.execute("SELECT value FROM _meta WHERE key='seed_version'").fetchone()
        if current and current[0] == SEED_VERSION:
            return
        conn.executescript(
            """
            DROP TABLE IF EXISTS service_metrics;
            DROP TABLE IF EXISTS deployments;
            CREATE TABLE service_metrics (
                day TEXT NOT NULL, service TEXT NOT NULL, requests INTEGER NOT NULL,
                error_rate_pct REAL NOT NULL, p50_latency_ms REAL NOT NULL,
                p95_latency_ms REAL NOT NULL, cost_usd REAL NOT NULL,
                PRIMARY KEY (day, service)
            );
            CREATE TABLE deployments (
                id INTEGER PRIMARY KEY, day TEXT NOT NULL, service TEXT NOT NULL,
                release TEXT NOT NULL, status TEXT NOT NULL
            );
            """
        )
        conn.executemany("INSERT INTO service_metrics VALUES (?,?,?,?,?,?,?)", seed_rows())
        conn.executemany("INSERT INTO deployments VALUES (?,?,?,?,?)", _SEED_DEPLOYS)
        conn.execute("INSERT OR REPLACE INTO _meta VALUES ('seed_version', ?)", (SEED_VERSION,))


_ALLOWED_SQL_FUNCTIONS = frozenset(
    "avg sum total count min max round abs lower upper length substr coalesce ifnull nullif "
    "date strftime julianday printf cast instr trim replace".split()
)


def _authorizer(action: int, arg1: str | None, arg2: str | None, *_: Any) -> int:
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ):
        if action == sqlite3.SQLITE_READ and arg1 and arg1.startswith(("_meta", "sqlite_")):
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and arg2 and arg2.lower() in _ALLOWED_SQL_FUNCTIONS:
        return sqlite3.SQLITE_OK
    if action == getattr(sqlite3, "SQLITE_RECURSIVE", -1):
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


class MetricsSQLTool:
    name = "metrics_sql"
    description = (
        "Read-only SQLite over operational metrics. Input: exactly ONE SELECT statement.\n"
        + METRICS_SCHEMA
    )

    def __init__(self, db_path: Path, max_rows: int = 50, max_vm_steps: int = 5_000_000):
        self.db_path = db_path
        self.max_rows = max_rows
        self.max_vm_steps = max_vm_steps
        seed_metrics_db(db_path)

    def run(self, tool_input: str) -> tuple[Any, list[RetrievedChunk]]:
        sql = tool_input.strip().rstrip(";").strip()
        if not sql:
            raise ToolError("metrics_sql requires a SELECT statement")
        if not sql.lower().startswith(("select", "with")):
            raise ToolError("only SELECT queries are allowed")

        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, timeout=2)
        try:
            conn.set_authorizer(_authorizer)
            budget = {"steps": 0}

            def progress() -> int:
                budget["steps"] += 1000
                return 1 if budget["steps"] > self.max_vm_steps else 0

            conn.set_progress_handler(progress, 1000)
            try:
                cur = conn.execute(sql)
                rows = cur.fetchmany(self.max_rows + 1)
            except sqlite3.ProgrammingError as exc:  # e.g. multiple statements
                raise ToolError(f"invalid query: {exc}") from exc
            except sqlite3.DatabaseError as exc:  # syntax, not authorized, interrupted
                raise ToolError(f"query failed: {exc}") from exc
            columns = [d[0] for d in cur.description or []]
        finally:
            conn.close()
        truncated = len(rows) > self.max_rows
        return (
            {
                "columns": columns,
                "rows": [list(r) for r in rows[: self.max_rows]],
                "row_count": min(len(rows), self.max_rows),
                "truncated": truncated,
            },
            [],
        )


# ============================================================================ calculator

_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_FUNCS: dict[str, Callable[..., Any]] = {
    "round": round,
    "min": min,
    "max": max,
    "abs": abs,
    "sqrt": math.sqrt,
}
_MAX_MAGNITUDE = 1e15
_THOUSANDS_SEP = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")


class CalculatorTool:
    name = "calculator"
    description = (
        "Evaluates an arithmetic expression. Input: numbers, + - * / // % ** and parentheses; "
        "functions round, min, max, abs, sqrt. Note: % is modulo — write percentages as "
        "'15 / 100 * 2400'."
    )

    def __init__(self, max_len: int = 200):
        self.max_len = max_len

    def _eval(self, node: ast.AST) -> float | int:
        if isinstance(node, ast.Expression):
            return self._eval(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left, right = self._eval(node.left), self._eval(node.right)
            if isinstance(node.op, ast.Pow) and (abs(right) > 64 or abs(left) > 1e6):
                raise ToolError("exponent too large")
            try:
                value = _BIN_OPS[type(node.op)](left, right)
            except ZeroDivisionError as exc:
                raise ToolError("division by zero") from exc
        elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            value = _UNARY_OPS[type(node.op)](self._eval(node.operand))
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCS
            and not node.keywords
        ):
            args = [self._eval(a) for a in node.args]
            try:
                value = _FUNCS[node.func.id](*args)
            except (TypeError, ValueError) as exc:
                raise ToolError(f"bad arguments to {node.func.id}: {exc}") from exc
        else:
            raise ToolError(f"unsupported syntax: {type(node).__name__}")
        if isinstance(value, complex) or abs(value) > _MAX_MAGNITUDE:
            raise ToolError("result out of range")
        return value

    def run(self, tool_input: str) -> tuple[Any, list[RetrievedChunk]]:
        expr = tool_input.strip()
        if not expr or len(expr) > self.max_len:
            raise ToolError(f"expression must be 1..{self.max_len} characters")
        # Allow thousands separators ("1,200,000"); any other comma stays (function args).
        normalized = _THOUSANDS_SEP.sub("", expr)
        try:
            tree = ast.parse(normalized, mode="eval")
        except SyntaxError as exc:
            raise ToolError(f"syntax error: {exc.msg}") from exc
        value = self._eval(tree)
        if isinstance(value, float):
            value = int(value) if value.is_integer() else round(value, 6)
        return {"expression": expr, "value": value}, []


# ============================================================================ registry


class ToolRegistry:
    def __init__(self, tools: list[Any]):
        self.tools: dict[str, Any] = {t.name: t for t in tools}

    def describe(self) -> str:
        return "\n\n".join(f"- {name}: {tool.description}" for name, tool in self.tools.items())

    def run(self, name: str, tool_input: str) -> ToolResult:
        t0 = time.perf_counter()
        tool = self.tools.get(name)
        if tool is None:  # the router validates names against the schema before dispatch
            raise KeyError(f"unknown tool '{name}'")
        try:
            output, retrieved = tool.run(tool_input)
            ok, error = True, None
        except ToolError as exc:
            output, retrieved, ok, error = None, [], False, str(exc)
        except Exception as exc:  # tool bugs must not crash the agent loop
            log.exception("tool %s crashed", name)
            output, retrieved, ok, error = (
                None,
                [],
                False,
                f"internal tool error: {type(exc).__name__}",
            )
        return ToolResult(
            name=name,
            input=tool_input,
            ok=ok,
            output=output,
            error=error,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            retrieved=retrieved,
        )
