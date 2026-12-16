"""Header-aware chunking for Markdown and PDF documents.

Markdown: ATX headings (`#`..`######`) define a heading path; headings inside fenced code blocks
are ignored; optional YAML-style front matter (`key: value` lines) becomes chunk metadata.

PDF: text is extracted per page with pypdf; numbered (`2.1 Scope`) and ALL-CAPS lines are treated
as headings. Each chunk records the page its section starts on.

Sections longer than `max_chars` are split on paragraph -> sentence -> word boundaries and packed
greedily, with `overlap_chars` of trailing context carried into the next chunk.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from rag_eval_ops.schemas import Chunk
from rag_eval_ops.text import split_sentences

_ATX_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_PDF_NUMBERED_HEADING = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+([A-Z][^.!?]{2,80})$")
_PDF_CAPS_HEADING = re.compile(r"^[A-Z][A-Z0-9 &/\-:()]{3,80}$")

SUPPORTED_SUFFIXES = (".md", ".markdown", ".pdf", ".txt")


@dataclass
class Section:
    path: list[str]
    body: str
    page: int | None = None


@dataclass
class ChunkerConfig:
    max_chars: int = 1200
    overlap_chars: int = 150
    min_chars: int = 40
    extra_metadata: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.max_chars <= 0:
            raise ValueError("max_chars must be positive")
        if not 0 <= self.overlap_chars < self.max_chars // 2:
            raise ValueError("overlap_chars must be in [0, max_chars/2)")


# --------------------------------------------------------------------------- helpers


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug or "doc"


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    """Parse a leading `---` block of `key: value` lines. Returns (metadata, remaining text)."""
    if not text.startswith("---"):
        return {}, text
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    meta: dict[str, str] = {}
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            return meta, "\n".join(lines[i + 1 :])
        if ":" in line:
            key, _, value = line.partition(":")
            meta[key.strip().lower()] = value.strip().strip("\"'")
    return {}, text  # unterminated block: treat as plain content


_UNIT_BOUNDARY = re.compile(r"\n\n|(?<=[.!?])\s+")


def _overlap_tail(text: str, n: int) -> str:
    """Last <= n chars of `text`, preferring to start on a paragraph/sentence boundary (so the
    overlap carries whole units), else on a word boundary."""
    if n <= 0 or not text:
        return ""
    if len(text) <= n:
        return text
    tail = text[-n:]
    m = _UNIT_BOUNDARY.search(tail)
    if m and m.end() < len(tail):
        return tail[m.end() :]
    space = tail.find(" ")
    return tail[space + 1 :] if 0 <= space < len(tail) - 1 else tail


def _hard_split(text: str, limit: int) -> list[str]:
    words, pieces, current = text.split(), [], ""
    for word in words:
        while len(word) > limit:  # pathological unbroken token
            if current:
                pieces.append(current)
                current = ""
            pieces.append(word[:limit])
            word = word[limit:]
        candidate = f"{current} {word}" if current else word
        if len(candidate) <= limit:
            current = candidate
        else:
            pieces.append(current)
            current = word
    if current:
        pieces.append(current)
    return pieces


def _split_blocks(text: str) -> list[str]:
    """Split on blank lines, keeping fenced code blocks intact."""
    blocks, buf, in_fence = [], [], False
    for line in text.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
        if not line.strip() and not in_fence:
            if buf:
                blocks.append("\n".join(buf).strip())
                buf = []
            continue
        buf.append(line)
    if buf:
        blocks.append("\n".join(buf).strip())
    return [b for b in blocks if b]


def split_text(text: str, max_chars: int, overlap_chars: int = 0) -> list[str]:
    """Split text into pieces of at most `max_chars`, with word-aligned overlap between pieces."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    unit_limit = max_chars - overlap_chars - 2  # room for overlap prefix + separator
    units: list[str] = []
    for block in _split_blocks(text):
        if len(block) <= unit_limit:
            units.append(block)
            continue
        for sentence in split_sentences(block):
            units.extend(
                [sentence] if len(sentence) <= unit_limit else _hard_split(sentence, unit_limit)
            )

    pieces: list[str] = []
    current = ""
    for unit in units:
        if not current:
            current = unit
        elif len(current) + 2 + len(unit) <= max_chars:
            current = f"{current}\n\n{unit}"
        else:
            pieces.append(current)
            tail = _overlap_tail(current, overlap_chars)
            current = f"{tail}\n\n{unit}" if tail else unit
    if current:
        pieces.append(current)
    return pieces


# --------------------------------------------------------------------------- section parsing


def split_markdown_sections(body: str, title: str) -> list[Section]:
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    buf: list[str] = []
    in_fence = False

    def flush() -> None:
        text = "\n".join(buf).strip()
        if text:
            path = [h for _, h in stack] or [title]
            sections.append(Section(path=path, body=text))
        buf.clear()

    for line in body.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
            buf.append(line)
            continue
        match = None if in_fence else _ATX_HEADING.match(line)
        if match:
            flush()
            level, heading = len(match.group(1)), match.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
        else:
            buf.append(line)
    flush()
    return sections


def _pdf_heading(line: str) -> tuple[int, str] | None:
    line = line.strip()
    if not line or len(line) > 90:
        return None
    m = _PDF_NUMBERED_HEADING.match(line)
    if m:
        return m.group(1).count(".") + 1, line
    if _PDF_CAPS_HEADING.match(line) and sum(c.isalpha() for c in line) >= 4:
        return 1, line.title()
    return None


def split_pdf_sections(pages: list[str], title: str) -> list[Section]:
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    buf: list[str] = []
    section_page: int | None = 1

    def flush() -> None:
        text = "\n".join(buf).strip()
        if text:
            path = [h for _, h in stack] or [title]
            sections.append(Section(path=path, body=text, page=section_page))
        buf.clear()

    for page_no, page_text in enumerate(pages, start=1):
        for line in page_text.splitlines():
            heading = _pdf_heading(line)
            if heading:
                flush()
                level, text = heading
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, text))
                section_page = page_no
            else:
                if not buf:
                    section_page = page_no
                buf.append(line)
    flush()
    return sections


# --------------------------------------------------------------------------- chunk assembly


def _sections_to_chunks(
    sections: list[Section],
    *,
    doc_id: str,
    source: str,
    title: str,
    cfg: ChunkerConfig,
    metadata: dict[str, str],
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section in sections:
        for piece in split_text(section.body, cfg.max_chars, cfg.overlap_chars):
            if (
                len(piece) < cfg.min_chars
                and chunks
                and chunks[-1].section == " > ".join(section.path)
            ):
                continue  # drop tiny trailing fragments already covered by overlap
            idx = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}:{idx:03d}",
                    doc_id=doc_id,
                    source=source,
                    title=title,
                    section=" > ".join(section.path),
                    text=piece,
                    chunk_index=idx,
                    page=section.page,
                    metadata={**metadata, **cfg.extra_metadata},
                )
            )
    return chunks


def chunk_markdown(content: str, source: str, cfg: ChunkerConfig | None = None) -> list[Chunk]:
    cfg = cfg or ChunkerConfig()
    meta, body = parse_front_matter(content)
    doc_id = slugify(Path(source).stem)
    h1 = next(
        (
            m.group(2).strip()
            for line in body.splitlines()
            if (m := _ATX_HEADING.match(line)) and len(m.group(1)) == 1
        ),
        None,
    )
    title = meta.get("title") or h1 or Path(source).stem.replace("-", " ").title()
    sections = split_markdown_sections(body, title)
    return _sections_to_chunks(
        sections,
        doc_id=doc_id,
        source=source,
        title=title,
        cfg=cfg,
        metadata={**meta, "format": "markdown"},
    )


def chunk_pdf_pages(pages: list[str], source: str, cfg: ChunkerConfig | None = None) -> list[Chunk]:
    cfg = cfg or ChunkerConfig()
    doc_id = slugify(Path(source).stem)
    first_line = next((ln.strip() for p in pages for ln in p.splitlines() if ln.strip()), "")
    title = first_line.title() if first_line else Path(source).stem.replace("-", " ").title()
    sections = split_pdf_sections(pages, title)
    return _sections_to_chunks(
        sections,
        doc_id=doc_id,
        source=source,
        title=title,
        cfg=cfg,
        metadata={"format": "pdf", "pages": str(len(pages))},
    )


def load_pdf_pages(path: Path) -> list[str]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return [(page.extract_text() or "") for page in reader.pages]


def chunk_document(source: str, content: str, cfg: ChunkerConfig | None = None) -> list[Chunk]:
    """Chunk an in-memory text document (Markdown or plain text)."""
    return chunk_markdown(content, source, cfg)


def chunk_file(
    path: Path, root: Path | None = None, cfg: ChunkerConfig | None = None
) -> list[Chunk]:
    source = str(path.relative_to(root)) if root and path.is_relative_to(root) else path.name
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return chunk_pdf_pages(load_pdf_pages(path), source, cfg)
    if suffix in (".md", ".markdown", ".txt"):
        return chunk_markdown(path.read_text(encoding="utf-8"), source, cfg)
    raise ValueError(f"Unsupported file type: {path.suffix}")


def discover_files(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            files.extend(
                sorted(
                    f
                    for f in p.rglob("*")
                    if f.is_file() and f.suffix.lower() in SUPPORTED_SUFFIXES
                )
            )
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(p)
    return files
