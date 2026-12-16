from __future__ import annotations

import itertools
from pathlib import Path

import pytest

from rag_eval_ops.ingestion.chunker import (
    ChunkerConfig,
    chunk_file,
    chunk_markdown,
    chunk_pdf_pages,
    discover_files,
    parse_front_matter,
    split_text,
)
from rag_eval_ops.text import linearize_markdown_tables, text_units, tokenize
from tests.conftest import CORPUS_DIR

DOC = """---
title: Payments Runbook
owner: payments-team
---

Intro paragraph before any heading.

# Payments

## Retries

Charges are retried three times.

### Backoff

Backoff doubles each attempt.

## Refunds

Refunds take 5 business days.

## Empty Section

## Code Example

```bash
# this is a shell comment, not a heading
deployctl rollback payments --to r123
```
"""


def test_front_matter_parsed_into_metadata_and_title() -> None:
    meta, body = parse_front_matter(DOC)
    assert meta == {"title": "Payments Runbook", "owner": "payments-team"}
    assert body.lstrip().startswith("Intro paragraph")

    chunks = chunk_markdown(DOC, "runbooks/payments.md")
    assert {c.title for c in chunks} == {"Payments Runbook"}
    assert all(c.metadata["owner"] == "payments-team" for c in chunks)
    assert all(c.metadata["format"] == "markdown" for c in chunks)


def test_unterminated_front_matter_is_plain_content() -> None:
    meta, body = parse_front_matter("---\nkey: value\n# Heading\ntext")
    assert meta == {}
    assert body.startswith("---")


def test_heading_paths_track_nesting_and_reset_on_siblings() -> None:
    sections = [c.section for c in chunk_markdown(DOC, "payments.md")]
    assert sections == [
        "Payments Runbook",  # content before the first heading falls back to the title
        "Payments > Retries",
        "Payments > Retries > Backoff",
        "Payments > Refunds",
        "Payments > Code Example",
    ]


def test_empty_sections_are_skipped() -> None:
    assert not any("Empty Section" in c.section for c in chunk_markdown(DOC, "payments.md"))


def test_headings_inside_code_fences_are_not_headings() -> None:
    chunks = chunk_markdown(DOC, "payments.md")
    code = next(c for c in chunks if c.section.endswith("Code Example"))
    assert "# this is a shell comment, not a heading" in code.text
    assert "deployctl rollback" in code.text
    assert not any("shell comment" in c.section for c in chunks)


def test_chunk_ids_are_deterministic_and_sequential() -> None:
    a = chunk_markdown(DOC, "docs/Payments Runbook.md")
    b = chunk_markdown(DOC, "docs/Payments Runbook.md")
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
    assert [c.chunk_id for c in a] == [f"payments-runbook:{i:03d}" for i in range(len(a))]
    assert [c.chunk_index for c in a] == list(range(len(a)))


def test_long_sections_split_within_limit_with_overlap() -> None:
    sentences = [f"Sentence number {i} talks about rollback policy detail {i}." for i in range(80)]
    body = "# Big\n\n" + " ".join(sentences[:40]) + "\n\n" + " ".join(sentences[40:])
    cfg = ChunkerConfig(max_chars=300, overlap_chars=60)
    chunks = chunk_markdown(body, "big.md", cfg)

    assert len(chunks) > 5
    assert all(len(c.text) <= cfg.max_chars for c in chunks)
    # Overlap: each chunk starts with a whole trailing sentence (>= 20 chars) of the previous one.
    for prev, nxt in itertools.pairwise(chunks):
        assert any(prev.text.endswith(nxt.text[:k]) for k in range(20, len(nxt.text))), (
            prev.text[-80:],
            nxt.text[:80],
        )
        assert nxt.text.startswith("Sentence number"), nxt.text[:40]
    # Nothing lost: every sentence appears in at least one chunk.
    joined = "\n".join(c.text for c in chunks)
    assert all(s in joined for s in sentences)


def test_split_text_hard_splits_unbroken_tokens() -> None:
    pieces = split_text("x" * 1000, max_chars=200, overlap_chars=20)
    assert all(len(p) <= 200 for p in pieces)
    assert "".join(p.replace("\n\n", "") for p in pieces).count("x") >= 1000


def test_split_text_short_input_is_single_piece() -> None:
    assert split_text("  short text  ", max_chars=100, overlap_chars=10) == ["short text"]
    assert split_text("   ", max_chars=100) == []


def test_chunker_config_validation() -> None:
    with pytest.raises(ValueError):
        ChunkerConfig(max_chars=100, overlap_chars=60)
    with pytest.raises(ValueError):
        ChunkerConfig(max_chars=0)


def test_pdf_pages_numbered_and_caps_headings_with_page_numbers() -> None:
    pages = [
        "OPERATIONS MANUAL\nIntro text for the manual.\n1. Scope\nThis manual covers production.",
        "2. Procedures\n2.1 Rollback\nRoll back within 10 minutes.\n2.2 Failover\n"
        "Failover needs approval.",
    ]
    chunks = chunk_pdf_pages(pages, "ops-manual.pdf")
    by_section = {c.section: c for c in chunks}

    assert chunks[0].title == "Operations Manual"
    assert "1. Scope" in by_section and by_section["1. Scope"].page == 1
    rollback = by_section["2. Procedures > 2.1 Rollback"]
    assert rollback.page == 2 and "10 minutes" in rollback.text
    assert by_section["2. Procedures > 2.2 Failover"].metadata["format"] == "pdf"


def test_sentences_with_periods_are_not_pdf_headings() -> None:
    chunks = chunk_pdf_pages(["GUIDE\n1. This line ends with a period.\nMore text."], "g.pdf")
    assert all("period" not in c.section for c in chunks)


def test_real_pdf_file_extracts_sections() -> None:
    chunks = chunk_file(CORPUS_DIR / "capacity-planning-guide.pdf", root=CORPUS_DIR)
    autoscaling = next(c for c in chunks if c.section == "3. Autoscaling Policy")
    assert "65% average CPU utilization" in autoscaling.text
    assert autoscaling.source == "capacity-planning-guide.pdf"
    assert autoscaling.page == 1


def test_discover_files_filters_unsupported(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("# A\n\ntext")
    (tmp_path / "b.png").write_bytes(b"\x89PNG")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "c.txt").write_text("plain text")
    found = [p.name for p in discover_files([tmp_path])]
    assert found == ["a.md", "c.txt"]
    with pytest.raises(FileNotFoundError):
        discover_files([tmp_path / "missing"])


def test_whole_corpus_chunks_have_required_metadata() -> None:
    chunks = []
    for f in discover_files([CORPUS_DIR]):
        chunks.extend(chunk_file(f, root=CORPUS_DIR))
    assert len({c.doc_id for c in chunks}) >= 5
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert all(c.text.strip() and c.section and c.source for c in chunks)


# ----------------------------------------------------------------------------- text utilities


def test_text_units_join_wrapped_prose_and_split_lists_and_tables() -> None:
    text = (
        "Manual failover requires approval from\nthe Incident Commander.\n\n"
        "- First item.\n- Second item.\n\n"
        "| Severity | Ack |\n|---|---|\n| SEV1 | 5 minutes |\n| SEV2 | 15 minutes |"
    )
    units = text_units(linearize_markdown_tables(text))
    assert units[0] == "Manual failover requires approval from the Incident Commander."
    assert units[1:3] == ["First item.", "Second item."]
    assert "Severity: SEV1; Ack: 5 minutes." in units[3]
    assert "Severity: SEV2; Ack: 15 minutes." in units[3]


def test_tokenize_stems_and_keeps_identifiers() -> None:
    assert tokenize("Acknowledged SEV1 pages") == ["acknowledg", "sev1", "page"]
    assert tokenize("checkout-api p95") == ["checkout-api", "checkout", "api", "p95"]
    assert tokenize("Email [REDACTED_EMAIL] the team") == ["email", "team"]


def test_text_units_treat_wrapped_numbers_as_continuations() -> None:
    text = "Complete load tests no later than\n15. Results are reviewed.\n1. Real item.\n2. Next."
    assert text_units(text) == [
        "Complete load tests no later than 15. Results are reviewed.",
        "Real item.",
        "Next.",
    ]
