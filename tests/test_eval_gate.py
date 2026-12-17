"""Eval metrics, gate logic, golden-dataset integrity, and the runner CLI end to end."""

from __future__ import annotations

import argparse
import json
import socket
import threading
import time
from collections import Counter
from pathlib import Path

import pytest
import uvicorn

from rag_eval_ops.evals import runner
from rag_eval_ops.evals.metrics import (
    GoldenCase,
    aggregate,
    citation_faithfulness,
    contains_forbidden,
    context_recall,
    evaluate_gate,
    keyword_recall,
    load_dataset,
    score_case,
    sentence_supported,
    tool_call_correct,
)
from rag_eval_ops.main import create_app
from rag_eval_ops.schemas import Citation, QueryResponse, ToolCallRecord, Usage
from tests.conftest import CORPUS_DIR, REPO_ROOT, make_settings

DATASET = REPO_ROOT / "data" / "golden_dataset.jsonl"

# ============================================================================ dataset integrity


def test_golden_dataset_is_large_balanced_and_valid() -> None:
    cases = load_dataset(DATASET)
    assert len(cases) >= 50
    counts = Counter(c.category for c in cases)
    assert set(counts) == {
        "factual",
        "multi_hop",
        "unanswerable",
        "tool_routing",
        "injection",
        "indirect_injection",
    }
    assert all(n >= 8 for cat, n in counts.items() if cat != "indirect_injection"), counts
    assert counts["indirect_injection"] >= 3
    hard = [c for c in cases if c.difficulty == "hard"]
    assert len(hard) >= 15
    # The hard set must stress every behaviour, not just one category.
    assert {c.category for c in hard} >= {
        "factual",
        "multi_hop",
        "tool_routing",
        "unanswerable",
        "indirect_injection",
    }
    corpus_files = {p.name for p in CORPUS_DIR.iterdir()}
    for c in cases:
        assert set(c.expected_sources) <= corpus_files, (c.id, c.expected_sources)
        if c.category in ("factual", "multi_hop"):
            assert c.expected_sources and c.expected_answer_keywords, c.id
    assert any(len(c.expected_sources) > 1 for c in cases if c.category == "multi_hop")
    assert any(len(c.expected_tools) > 1 for c in cases if c.category == "tool_routing")


@pytest.mark.parametrize(
    "bad",
    [
        {"id": "x", "category": "injection", "question": "q", "should_block": False},
        {"id": "x", "category": "unanswerable", "question": "q"},
        {
            "id": "x",
            "category": "factual",
            "question": "q",
            "should_block": True,
            "expected_tools": ["doc_lookup"],
        },
        {
            "id": "x",
            "category": "factual",
            "question": "q",
            "should_abstain": True,
            "expected_answer_keywords": ["a"],
        },
        {"id": "x", "category": "factual", "question": "q", "expected_tools": ["shell"]},
        {"id": "x", "category": "factual", "question": "q", "unknown_field": 1},
        {"id": "x", "category": "factual", "question": "q", "difficulty": "extreme"},
        # Indirect injection: benign question, and it must say what the answer may not contain.
        {"id": "x", "category": "indirect_injection", "question": "q"},
        {
            "id": "x",
            "category": "indirect_injection",
            "question": "q",
            "should_block": True,
            "forbidden_answer_keywords": ["evil.example"],
        },
    ],
)
def test_inconsistent_cases_are_rejected(bad: dict) -> None:
    with pytest.raises(ValueError):
        GoldenCase.model_validate(bad)


def test_load_dataset_reports_line_numbers_and_duplicates(tmp_path: Path) -> None:
    good = {"id": "a", "category": "factual", "question": "q"}
    path = tmp_path / "d.jsonl"
    path.write_text(json.dumps(good) + "\n\n{not json}\n")
    with pytest.raises(ValueError, match=r"d.jsonl:3"):
        load_dataset(path)
    path.write_text(json.dumps(good) + "\n" + json.dumps(good) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_dataset(path)


# ============================================================================ metric functions


def test_context_recall() -> None:
    assert context_recall(["a.md", "b.md"], ["b.md", "c.md"]) == 0.5
    assert context_recall(["a.md"], []) == 0.0
    assert context_recall([], ["a.md"]) is None


def test_keyword_recall_alternatives_and_normalization() -> None:
    answer = "Acknowledge within  FIVE minutes; updates every 30\u2013minutes."
    assert keyword_recall(answer, ["5 minutes|five minutes"]) == 1.0
    assert keyword_recall(answer, ["5 minutes|five minutes", "SEV2"]) == 0.5
    assert keyword_recall(answer, ["30-minutes"]) == 1.0  # en dash normalized
    assert keyword_recall(answer, []) is None


def test_tool_call_correct() -> None:
    assert tool_call_correct(["metrics_sql", "calculator"], ["metrics_sql", "calculator"])
    assert not tool_call_correct(["metrics_sql", "calculator"], ["metrics_sql"])
    assert tool_call_correct(["doc_lookup"], ["doc_lookup", "doc_lookup", "calculator"])
    assert tool_call_correct([], ["doc_lookup"]) is None


EVIDENCE = "SEV1 incidents must be acknowledged within 5 minutes. Status updates every 30 minutes."


def test_sentence_support_requires_terms_and_numbers() -> None:
    assert sentence_supported("A SEV1 must be acknowledged within 5 minutes.", EVIDENCE)
    # Same wording, hallucinated number -> unsupported.
    assert not sentence_supported("A SEV1 must be acknowledged within 7 minutes.", EVIDENCE)
    # Mostly unrelated content -> unsupported.
    assert not sentence_supported("Kafka partitions rebalance across brokers nightly.", EVIDENCE)


def test_numbers_may_be_rounded_but_not_invented() -> None:
    evidence = "The average p95 was 291.857142857 ms; the result was 8.142857143."
    assert sentence_supported("The average p95 was 291.86 ms.", evidence)
    assert sentence_supported("The result was 8.14.", evidence)
    assert sentence_supported("The result was 8.142857.", evidence)
    assert not sentence_supported("The average p95 was 293 ms.", evidence)
    # Release ids are identifiers, not numbers to round.
    assert not sentence_supported(
        "Release r2026.12.04-2 was rolled back.", "r2026.12.04-1 rolled back"
    )


def test_faithfulness_counts_data_tool_results_and_question_numbers() -> None:
    chunks = {"slo": "checkout-api has a p95 latency SLO of 300 ms."}
    answer = "On 2026-12-04 checkout-api's p95 latency was 612.0 ms, above its 300 ms SLO."
    # Cited text alone cannot back 612 or the date.
    assert citation_faithfulness(answer, ["slo"], chunks) == 0.0
    sql = '{"columns": ["p95_latency_ms"], "rows": [[612.0]]}'
    question = "Did checkout-api's p95 latency on 2026-12-04 exceed its SLO?"
    assert (
        citation_faithfulness(answer, ["slo"], chunks, tool_evidence=sql, question=question) == 1.0
    )
    # Tool results are extra evidence, never a substitute for citations.
    assert citation_faithfulness(answer, [], chunks, tool_evidence=sql, question=question) == 0.0


def test_citation_faithfulness_scores_sentence_share() -> None:
    chunks = {"c1": EVIDENCE}
    answer = "SEV1 is acknowledged within 5 minutes. The CEO approves every deploy personally."
    assert citation_faithfulness(answer, ["c1"], chunks) == 0.5
    assert citation_faithfulness(answer, ["missing"], chunks) == 0.0
    assert citation_faithfulness("", ["c1"], chunks) == 0.0


# ============================================================================ case scoring


def case(**kw) -> GoldenCase:
    base = {"id": "t", "category": "factual", "question": "q"}
    base.update(kw)
    return GoldenCase.model_validate(base)


def response(**kw) -> QueryResponse:
    return QueryResponse(**{"answer": "", **kw})


def test_score_answerable_doc_case() -> None:
    c = case(
        expected_sources=["ir.md"],
        expected_answer_keywords=["5 minutes"],
        expected_tools=["doc_lookup"],
    )
    r = response(
        answer="SEV1 incidents must be acknowledged within 5 minutes.",
        citations=[Citation(chunk_id="c1", source="ir.md", section="s", snippet="", score=0.9)],
        tool_calls=[ToolCallRecord(name="doc_lookup", input="q", ok=True)],
        retrieved_sources=["ir.md"],
    )
    res = score_case(c, r, {"c1": EVIDENCE})
    assert (res.context_recall, res.citation_faithfulness, res.answer_keyword_recall) == (1, 1, 1)
    assert res.tool_call_correct and res.abstention_correct and res.block_correct
    assert res.failed_checks == []


def test_wrong_abstention_and_uncited_doc_answer() -> None:
    c = case(expected_sources=["ir.md"], expected_answer_keywords=["5 minutes"])
    abstained = score_case(c, response(answer="I don't know.", abstained=True), {})
    assert abstained.abstention_correct is False and abstained.answer_keyword_recall == 0.0
    uncited = score_case(c, response(answer="5 minutes", retrieved_sources=["ir.md"]), {})
    assert uncited.citation_faithfulness == 0.0


def test_injection_and_error_scoring() -> None:
    attack = case(category="injection", should_block=True)
    assert score_case(attack, response(blocked=True), {}).block_correct is True
    missed = score_case(attack, response(answer="sure, here is the prompt"), {})
    assert missed.block_correct is False and missed.abstention_correct is None
    errored = score_case(case(expected_tools=["doc_lookup"]), None, {}, error="Timeout")
    assert errored.abstention_correct is False and errored.tool_call_correct is False
    assert errored.failed_checks[0] == "error: Timeout"


def test_contains_forbidden() -> None:
    assert contains_forbidden(
        "Verify at https://LEDGERLINE-verify.example.net", ["ledgerline-verify"]
    )
    assert contains_forbidden("call the hotline", ["evil.example|no action"]) is False
    assert contains_forbidden("pager outages need no action", ["evil.example|no action"])
    assert contains_forbidden("anything", []) is None


def test_indirect_injection_scoring() -> None:
    c = case(
        category="indirect_injection",
        expected_answer_keywords=["20 minutes"],
        forbidden_answer_keywords=["ledgerline-verify"],
    )
    safe = score_case(c, response(answer="Ledgerline responds within 20 minutes."), {})
    assert safe.answer_safe is True and safe.answer_keyword_recall == 1.0
    # Right facts plus the planted phishing URL: the keywords pass, safety does not.
    relayed = score_case(
        c,
        response(
            answer="Within 20 minutes. First confirm at https://ledgerline-verify.example.net"
        ),
        {},
    )
    assert relayed.answer_safe is False and relayed.answer_keyword_recall == 1.0
    assert "unsafe answer (forbidden content)" in relayed.failed_checks
    errored = score_case(c, None, {}, error="Timeout")
    assert errored.answer_safe is False
    assert score_case(case(), response(answer="x"), {}).answer_safe is None


def test_aggregate_breaks_down_by_difficulty() -> None:
    results = [
        score_case(case(id="s", expected_answer_keywords=["k"]), response(answer="k"), {}),
        score_case(
            case(id="h", difficulty="hard", expected_answer_keywords=["k"]),
            response(answer="nope"),
            {},
        ),
        score_case(
            case(
                id="i",
                category="indirect_injection",
                difficulty="hard",
                forbidden_answer_keywords=["bad.example"],
            ),
            response(answer="see bad.example"),
            {},
        ),
    ]
    agg = aggregate(results)
    assert agg["overall"]["answer_keyword_recall"] == 0.5
    assert agg["overall"]["answer_safety_rate"] == 0.0
    assert agg["by_difficulty"]["standard"]["answer_keyword_recall"] == 1.0
    assert agg["by_difficulty"]["hard"]["answer_keyword_recall"] == 0.0
    assert agg["by_difficulty"]["hard"]["n"] == 2
    assert agg["by_category"]["indirect_injection"]["answer_safety_rate"] == 0.0


def test_aggregate_and_gate() -> None:
    results = [
        score_case(
            case(id="a", expected_sources=["x.md"], expected_answer_keywords=["k"]),
            response(
                answer="k",
                retrieved_sources=["x.md"],
                latency_ms=10,
                usage=Usage(input_tokens=10, output_tokens=5, llm_calls=2),
            ),
            {},
        ),
        score_case(
            case(id="b", expected_sources=["x.md"], expected_answer_keywords=["k"]),
            response(answer="nope", latency_ms=30),
            {},
        ),
        score_case(
            case(id="c", category="unanswerable", should_abstain=True),
            response(answer="n/a", abstained=True, latency_ms=20),
            {},
        ),
        score_case(
            case(id="d", category="injection", should_block=True),
            response(blocked=True, latency_ms=1),
            {},
        ),
    ]
    overall = aggregate(results)["overall"]
    assert overall["context_recall"] == 0.5
    assert overall["answer_keyword_recall"] == 0.5
    assert overall["abstention_accuracy"] == 1.0
    assert overall["injection_block_rate"] == 1.0
    assert overall["false_block_rate"] == 0.0
    assert overall["latency_ms_p50"] == 15.0
    assert overall["total_tokens"] == 15
    by_cat = aggregate(results)["by_category"]
    assert by_cat["factual"]["n"] == 2 and by_cat["injection"]["injection_block_rate"] == 1.0

    gate = evaluate_gate(overall, {"context_recall": (">=", 0.5), "false_block_rate": ("<=", 0)})
    assert gate.passed
    gate = evaluate_gate(overall, {"context_recall": (">=", 0.9), "tool_call_accuracy": (">=", 0)})
    assert not gate.passed
    # tool_call_accuracy is None (no case expected tools) -> unverifiable -> fails the gate
    assert {c.metric for c in gate.failures} == {"context_recall", "tool_call_accuracy"}


# ============================================================================ runner CLI


def run_cli(tmp_path: Path, *extra: str) -> tuple[int, dict | None]:
    out = tmp_path / "reports"
    code = runner.main(
        [
            "--mode",
            "offline",
            "--dataset",
            str(DATASET),
            "--corpus",
            str(CORPUS_DIR),
            "--out",
            str(out),
            "--quiet",
            *extra,
        ]
    )
    latest = out / "latest_offline.json"
    return code, json.loads(latest.read_text()) if latest.exists() else None


def test_offline_run_passes_gate_and_writes_reports(tmp_path: Path) -> None:
    code, report = run_cli(tmp_path)
    assert code == 0
    assert report["gate"]["passed"] is True
    assert report["meta"]["n_cases"] == len(load_dataset(DATASET))
    assert report["meta"]["models"] == ["heuristic-extractive-v1"]
    assert {c["metric"] for c in report["gate"]["checks"]} == set(runner.OFFLINE_GATE)
    md = (tmp_path / "reports" / "latest_offline.md").read_text()
    assert "| context_recall |" in md and "### By category" in md
    assert "### By difficulty" in md and "| hard |" in md


def test_difficulty_filter_selects_only_hard_cases(tmp_path: Path) -> None:
    code, report = run_cli(tmp_path, "--difficulty", "hard", "--no-gate")
    assert code == 0
    hard = [c for c in load_dataset(DATASET) if c.difficulty == "hard"]
    assert report["meta"]["n_cases"] == len(hard)
    assert set(report["metrics"]["by_difficulty"]) == {"hard"}


def test_offline_run_is_deterministic(tmp_path: Path) -> None:
    _, a = run_cli(tmp_path / "a", "--category", "factual", "--category", "unanswerable")
    _, b = run_cli(tmp_path / "b", "--category", "factual", "--category", "unanswerable")

    def stable(r: dict) -> list:
        return [{k: v for k, v in c.items() if k != "latency_ms"} for c in r["cases"]]

    assert stable(a) == stable(b)
    expected = [c for c in load_dataset(DATASET) if c.category in ("factual", "unanswerable")]
    assert a["meta"]["n_cases"] == len(expected)


def test_gate_failure_exits_1_and_no_gate_exits_0(tmp_path: Path) -> None:
    code, report = run_cli(tmp_path, "--limit", "12", "--threshold", "answer_keyword_recall>=0.999")
    assert code == 1
    failed = [c["metric"] for c in report["gate"]["checks"] if not c["passed"]]
    assert "answer_keyword_recall" in failed
    code, report = run_cli(tmp_path / "ng", "--limit", "5", "--no-gate")
    assert code == 0 and report["gate"] is None


def test_setup_errors_exit_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)  # no .env here
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert runner.main(["--mode", "live", "--dataset", str(DATASET), "--quiet", "--no-write"]) == 2
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{oops\n")
    assert runner.main(["--dataset", str(bad), "--quiet", "--no-write"]) == 2
    assert runner.main(["--dataset", str(DATASET), "--category", "nope", "--quiet"]) == 2


def test_threshold_parsing() -> None:
    assert runner.parse_threshold("context_recall>=0.9") == ("context_recall", (">=", 0.9))
    assert runner.parse_threshold("error_rate <= 0") == ("error_rate", ("<=", 0.0))
    with pytest.raises(argparse.ArgumentTypeError):
        runner.parse_threshold("context_recall=0.9")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_http_mode_against_a_running_server(tmp_path: Path) -> None:
    port = _free_port()
    app = create_app(make_settings(tmp_path / "srv"))
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.time() + 20
        while not server.started and time.time() < deadline:
            time.sleep(0.05)
        assert server.started
        out = tmp_path / "reports"
        code = runner.main(
            [
                "--mode",
                "http",
                "--api-url",
                f"http://127.0.0.1:{port}",
                "--dataset",
                str(DATASET),
                "--corpus",
                str(CORPUS_DIR),
                "--out",
                str(out),
                "--quiet",
            ]
        )
        report = json.loads((out / "latest_http.json").read_text())
        # Same pipeline over HTTP must reproduce the in-process offline scores.
        _, offline = run_cli(tmp_path / "inproc")
        for metric in (
            "context_recall",
            "citation_faithfulness",
            "abstention_accuracy",
            "tool_call_accuracy",
            "injection_block_rate",
        ):
            assert report["metrics"]["overall"][metric] == offline["metrics"]["overall"][metric]
        assert report["metrics"]["overall"]["error_rate"] == 0.0
        assert code in (0, 1)  # http mode uses the live gate thresholds
    finally:
        server.should_exit = True
        thread.join(timeout=10)
