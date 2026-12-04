"""Office/spreadsheet/slide extraction for the RAG ingestion pipeline.

Formats:
  * CSV  (.csv, .tsv)  — stdlib csv module, delimiter sniffing
  * XLSX (.xlsx)       — openpyxl (all sheets, data_only values)
  * PPTX (.pptx)       — python-pptx (slide text + tables + notes)

Design mirrors the rest of app.rag:
  * Each extractor returns a normalized list of blocks:
      ("text", str)        — prose / cell-row text
      ("table", rows)      — rows is list[list[str]]
  * Blocks preserve document order where the format allows it
    (PPTX: per-slide; XLSX: per-sheet; CSV: single table).
  * Graceful degradation: if the optional library is missing, the
    extractor returns ([], error_message) and the caller decides.
  * Tables are serialized with a stable, human- and LLM-readable
    format (pipe-delimited rows with a header separator).
"""
from __future__ import annotations

import csv
import io
import logging
from pathlib import Path
from typing import Any

log = logging.getLogger("beshie.rag.office")

Block = tuple[str, Any]  # ("text", str) | ("table", list[list[str]])


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------

def serialize_table(rows: list[list[str]], caption: str = "") -> str:
    """Serialize a table as pipe-delimited text (stable, LLM-friendly)."""
    lines: list[str] = []
    if caption:
        lines.append(caption)
    if not rows:
        return "\n".join(lines)
    norm = [[("" if v is None else str(v).strip()) for v in row] for row in rows]
    n_cols = max(len(r) for r in norm)
    widths = [max(len(r[c]) if c < len(r) else 0 for r in norm)
              for c in range(n_cols)]
    for i, row in enumerate(norm):
        cells = list(row)
        # pad short rows
        while len(cells) < len(widths):
            cells.append("")
        lines.append(" | ".join(c.ljust(w) for c, w in zip(cells, widths)).rstrip())
        if i == 0:
            lines.append("-+-".join("-" * w for w in widths))
    return "\n".join(lines)


def blocks_to_text(blocks: list[Block]) -> str:
    """Flatten blocks into a single text blob for chunking."""
    parts: list[str] = []
    for kind, payload in blocks:
        if kind == "text" and str(payload).strip():
            parts.append(str(payload).strip())
        elif kind == "table":
            parts.append(serialize_table(payload))
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# CSV / TSV
# ---------------------------------------------------------------------------

def extract_csv(content: bytes, filename: str = "") -> tuple[list[Block], str]:
    """Extract a delimited-text file as a single table block.

    Returns (blocks, error). Delimiter is sniffed from the first line.
    """
    text = content.decode("utf-8-sig", errors="replace")
    try:
        sample = text[:4096]
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delim = dialect.delimiter
    except csv.Error:
        delim = "," if filename.lower().endswith(".csv") else "\t"

    reader = csv.reader(io.StringIO(text), delimiter=delim)
    rows = [[(c or "").strip() for c in row] for row in reader if row]
    rows = [r for r in rows if any(c for c in r)]  # drop fully-empty rows
    if not rows:
        return [], "CSV file is empty"
    return [("table", rows)], ""


# ---------------------------------------------------------------------------
# XLSX
# ---------------------------------------------------------------------------

def extract_xlsx(content: bytes) -> tuple[list[Block], str]:
    """Extract all sheets of an XLSX workbook as table blocks."""
    try:
        import openpyxl
    except ImportError:
        return [], "openpyxl not installed"

    try:
        wb = openpyxl.load_workbook(io.BytesIO(content), data_only=True,
                                    read_only=True)
    except Exception as e:
        return [], f"XLSX parse failed: {e}"

    blocks: list[Block] = []
    try:
        for ws in wb.worksheets:
            rows: list[list[str]] = []
            for raw in ws.iter_rows(values_only=True):
                cells = ["" if v is None else str(v).strip() for v in raw]
                if any(cells):
                    rows.append(cells)
            if not rows:
                continue
            caption = f"[Sheet: {ws.title}]"
            blocks.append(("text", caption))
            blocks.append(("table", rows))
    finally:
        wb.close()

    if not blocks:
        return [], "XLSX workbook contains no data"
    return blocks, ""


# ---------------------------------------------------------------------------
# PPTX
# ---------------------------------------------------------------------------

def _shape_text(shape: Any) -> str:
    """Recursively collect text from a shape (incl. grouped shapes)."""
    out: list[str] = []
    if getattr(shape, "has_text_frame", False):
        t = shape.text_frame.text.strip()
        if t:
            out.append(t)
    if getattr(shape, "has_table", False):
        tbl = shape.table
        rows = [[c.text.strip() for c in row.cells] for row in tbl.rows]
        if any(any(r) for r in rows):
            out.append(serialize_table(rows))
    if getattr(shape, "shapes", None) is not None:  # group
        for sub in shape.shapes:
            out.extend(_iter_shape(sub))
    return "\n".join(out)


def _iter_shape(shape: Any) -> list[str]:
    return [_shape_text(shape)] if _shape_text(shape) else []


def extract_pptx(content: bytes) -> tuple[list[Block], str]:
    """Extract slide text, tables, and speaker notes from a PPTX deck."""
    try:
        from pptx import Presentation
    except ImportError:
        return [], "python-pptx not installed"

    try:
        prs = Presentation(io.BytesIO(content))
    except Exception as e:
        return [], f"PPTX parse failed: {e}"

    blocks: list[Block] = []
    for i, slide in enumerate(prs.slides, 1):
        parts: list[str] = [f"[Slide {i}]"]
        for shape in slide.shapes:
            t = _shape_text(shape)
            if t:
                parts.append(t)
        if slide.has_notes_slide:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(f"(Speaker notes: {notes})")
        body = "\n".join(p for p in parts if p).strip()
        if body:
            blocks.append(("text", body))

    if not blocks:
        return [], "PPTX deck contains no text"
    return blocks, ""


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

OFFICE_EXTRACTORS: dict[str, Any] = {
    "csv": extract_csv,
    "tsv": extract_csv,
    "xlsx": extract_xlsx,
    "pptx": extract_pptx,
}


def extract_office(fmt: str, content: bytes, filename: str = "") -> tuple[list[Block], str]:
    """Dispatch to the right office extractor. Returns (blocks, error)."""
    fn = OFFICE_EXTRACTORS.get(fmt)
    if fn is None:
        return [], f"No office extractor for format '{fmt}'"
    return fn(content, filename) if fmt in ("csv", "tsv") else fn(content)
