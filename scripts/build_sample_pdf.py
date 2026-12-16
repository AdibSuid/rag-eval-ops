"""Generate data/corpus/capacity-planning-guide.pdf with a tiny dependency-free PDF writer.

Run:  uv run python scripts/build_sample_pdf.py
"""

from __future__ import annotations

import textwrap
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "corpus" / "capacity-planning-guide.pdf"

CONTENT: list[tuple[str, str]] = [
    ("h", "CAPACITY PLANNING GUIDE"),
    ("p", "Kestrel Platform Engineering. Owner: platform-team. Last reviewed: 2026-06-30."),
    ("h", "1. Purpose"),
    (
        "p",
        "This guide describes how Kestrel teams forecast demand, size infrastructure, and keep "
        "enough headroom to absorb traffic spikes without violating their SLOs.",
    ),
    ("h", "2. Headroom Targets"),
    ("h", "2.1 Compute Headroom"),
    (
        "p",
        "Tier-1 services must maintain at least 30% compute headroom at the forecast peak. "
        "Tier-2 services must maintain at least 20% compute headroom at the forecast peak.",
    ),
    ("h", "2.2 Storage Headroom"),
    (
        "p",
        "Database volumes are provisioned so that projected disk usage stays below 70% for the "
        "next 6 months of forecast growth.",
    ),
    ("h", "3. Autoscaling Policy"),
    (
        "p",
        "Horizontal autoscaling targets 65% average CPU utilization. Tier-1 services run a "
        "minimum of 3 replicas spread across at least 3 availability zones. Scale-down is "
        "delayed by a 10 minute stabilization window to avoid flapping.",
    ),
    ("h", "4. Forecasting and Reviews"),
    (
        "p",
        "Each team updates its demand forecast quarterly using the previous 13 months of "
        "metrics. The capacity review board meets in the first week of every quarter to "
        "approve forecasts and infrastructure budget.",
    ),
    ("h", "5. Peak Season Readiness"),
    (
        "p",
        "Peak season runs from November 20 through January 5. Before peak season, every tier-1 "
        "service completes a load test at 2x the projected peak traffic, no later than "
        "October 15. Results are reviewed by the capacity review board. Services that fail the "
        "load test cannot ship new features until they pass a retest.",
    ),
    ("h", "6. Cost Guardrails"),
    (
        "p",
        "Reserved capacity covers 60% of baseline compute. Any change expected to increase "
        "monthly infrastructure cost by more than 10% requires approval from the platform "
        "finance partner.",
    ),
]


def _escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_pdf(blocks: list[tuple[str, str]], lines_per_page: int = 44) -> bytes:
    lines: list[tuple[str, str]] = []
    for kind, text in blocks:
        if kind == "h":
            lines.append(("", ""))
            lines.append(("F2", text))
        else:
            lines.extend(("F1", ln) for ln in textwrap.wrap(text, 85))
    pages = [lines[i : i + lines_per_page] for i in range(0, len(lines), lines_per_page)]

    objects: list[bytes] = []

    def add(obj: bytes) -> int:
        objects.append(obj)
        return len(objects)

    catalog = add(b"")  # placeholder, patched below
    pages_obj = add(b"")
    f1 = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    f2 = add(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
    )
    page_ids = []
    for page in pages:
        ops = ["BT", "14 TL", "72 740 Td"]
        for font, text in page:
            if font:
                ops.append(f"/{font} {12 if font == 'F2' else 11} Tf ({_escape(text)}) Tj")
            ops.append("T*")
        ops.append("ET")
        stream = "\n".join(ops).encode("latin-1")
        content = add(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
        page_ids.append(
            add(
                (
                    f"<< /Type /Page /Parent {pages_obj} 0 R /MediaBox [0 0 612 792] "
                    f"/Resources << /Font << /F1 {f1} 0 R /F2 {f2} 0 R >> >> "
                    f"/Contents {content} 0 R >>"
                ).encode()
            )
        )
    objects[catalog - 1] = f"<< /Type /Catalog /Pages {pages_obj} 0 R >>".encode()
    kids = " ".join(f"{p} 0 R" for p in page_ids)
    objects[pages_obj - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode()

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root {catalog} 0 R >>\n".encode()
    out += f"startxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


if __name__ == "__main__":
    OUT.write_bytes(build_pdf(CONTENT))
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
