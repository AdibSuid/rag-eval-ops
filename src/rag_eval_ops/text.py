"""Deterministic text utilities shared by BM25, the reranker, guardrails and eval metrics."""

from __future__ import annotations

import re
from functools import lru_cache

import snowballstemmer

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")

STOPWORDS: frozenset[str] = frozenset(
    """
    a about above after again against all am an and any are as at be because been before being
    below between both but by can could did do does doing down during each few for from further
    had has have having he her here hers herself him himself his how i if in into is it its itself
    just me more most my myself no nor not now of off on once only or other our ours ourselves out
    over own same she should so some such than that the their theirs them themselves then there
    these they this those through to too under until up very was we were what when where which
    while who whom why will with would you your yours yourself yourselves what's whats tell please
    does do us i'm im also get got via per
    """.split()
)


_STEMMER = snowballstemmer.stemmer("english")


@lru_cache(maxsize=65536)
def _normalize_token(tok: str) -> str:
    # Snowball (Porter2) stemming: "acknowledged"/"acknowledge" -> "acknowledg",
    # "rotated"/"rotation" -> "rotat". Tokens containing digits (p95, sev1, 5xx) are kept as-is.
    if any(ch.isdigit() for ch in tok) or len(tok) <= 3:
        return tok
    return _STEMMER.stemWord(tok)


def tokenize(text: str, *, remove_stopwords: bool = True) -> list[str]:
    """Lowercase, split into alphanumeric tokens (keeping `p95`, `checkout-api`, `v1.2`)."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        if raw.startswith("redacted_"):  # PII placeholders carry no retrieval signal
            continue
        # Index compound tokens both whole and by parts so "checkout-api" matches "checkout".
        parts = [raw]
        if any(sep in raw for sep in "._-"):
            parts.extend(p for p in re.split(r"[._-]", raw) if p)
        for tok in parts:
            if remove_stopwords and tok in STOPWORDS:
                continue
            tokens.append(_normalize_token(tok))
    return tokens


def content_terms(text: str) -> set[str]:
    return set(tokenize(text))


def term_coverage(query: str, text: str) -> float:
    """Fraction of distinct query content terms present in `text` (0..1)."""
    q = content_terms(query)
    if not q:
        return 0.0
    t = content_terms(text)
    return len(q & t) / len(q)


def linearize_markdown_tables(text: str) -> str:
    """Rewrite Markdown table rows as 'Header: value; ...' sentences (one per line)."""
    out: list[str] = []
    header: list[str] | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                continue  # separator row
            if header is None:
                header = cells
                continue
            pairs = [f"{h}: {v}" for h, v in zip(header, cells, strict=False) if v]
            out.append("; ".join(pairs) + ".")
        else:
            header = None
            out.append(line)
    return "\n".join(out)


_LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")


def text_units(text: str) -> list[str]:
    """Group lines into logical units: hard-wrapped prose lines are joined, while blank lines,
    list items, table rows and headings each start a new unit."""
    units: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            units.append(" ".join(buf))
            buf.clear()

    prev = ""
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            flush()
            prev = ""
            continue
        # A marker only starts a list item at a unit boundary; "15. Results ..." right after a
        # line ending mid-sentence ("... no later than October") is a hard-wrap continuation.
        at_boundary = not buf or prev.endswith((".", ":", "!", "?", ";"))
        if (at_boundary and _LIST_ITEM.match(stripped)) or stripped.startswith(("|", "#")):
            flush()
            units.append(_LIST_ITEM.sub("", stripped, count=1).lstrip("# "))
        else:
            buf.append(stripped)
        prev = stripped
    flush()
    return [u for u in units if u]


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    return [s.strip() for s in _SENTENCE_RE.split(text) if s.strip()]
