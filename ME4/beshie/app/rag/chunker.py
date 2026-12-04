"""Structure-aware document chunker.

Splits documents into retrieval-sized chunks while preserving
document structure (headers, paragraphs, tables, list items).

Design:
  * Max chunk size configurable (default 1200 chars).
  * Overlap between consecutive chunks (default 200 chars).
  * Tables are treated as atomic units (never split a row).
  * Headers become section metadata for citation.
  * Each chunk carries: text, source, page, section, char_offset.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Chunk:
    """A single retrieval unit."""
    text: str
    source: str = ""           # filename or URL
    page: int = 0              # 1-based page number (0 = unknown)
    section: str = ""          # nearest preceding header
    char_offset: int = 0       # offset in original document
    chunk_id: str = ""         # unique ID (assigned at creation)
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Structure detection
# ---------------------------------------------------------------------------

_HEADER_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
# Non-markdown heading styles (DOCX/PDF/HTML export plain text, so headings
# arrive as ordinary lines). Two conservative patterns, checked in order:
#   1. Explicit "Section: <title>" markers (common in exported PDFs/docs).
#   2. Short Title-Case lines with no trailing period (bare headings).
_SECTION_LABEL_RE = re.compile(r"^Section\s*:\s*(.+?)\s*$", re.MULTILINE)
_BARE_HEADING_RE = re.compile(
    r"^([A-Z][A-Za-z0-9&/\-]{1,40})$"  # short line, starts uppercase
    , re.MULTILINE)
_TABLE_ROW_RE = re.compile(r"^\|(.+)\|$")
_LIST_ITEM_RE = re.compile(r"^(\s*[-*+]\s+|\s*\d+[.)]\s+)")


def _is_bare_heading(line: str) -> bool:
    """True if a plain-text line looks like a heading (not prose).

    Conservative: short, starts uppercase, no trailing sentence period,
    no leading list marker or table pipe, not a pure number. Requires a
    phrase (>=2 words) — single capitalized words are too common in prose
    to treat as headings from text alone. Formats with a real heading
    signal (DOCX heading styles, HTML <hN>) are handled at extraction time
    by emitting markdown headers, so this heuristic only covers plain
    exports (PDF, TXT) where multi-word headings are the safe case.
    """
    s = line.strip()
    if not s or len(s) > 45:
        return False
    if s[0] in "|-+*# ":
        return False
    if not s[0].isupper() and not s[0].isdigit():
        return False
    if s.endswith("."):
        return False
    words = s.split()
    if len(words) < 2 or len(words) > 8:
        return False
    # Require at least one alphabetic word (reject pure numbers/labels like "Q1").
    if not any(any(ch.isalpha() for ch in w) for w in words):
        return False
    return True


def _heading_spans(text: str) -> list[tuple[int, int, str]]:
    """Locate all heading lines in text.

    Returns (start, end, title) spans covering markdown ``#`` headers,
    explicit ``Section:`` labels, and bare short-caps heading lines.
    Markdown headers win; a line already consumed as a markdown header is
    not re-detected as a bare heading.
    """
    spans: list[tuple[int, int, str]] = []
    for m in _HEADER_RE.finditer(text):
        spans.append((m.start(), m.end(), m.group(2).strip()))

    def _inside_span(pos: int) -> bool:
        return any(s <= pos < e for s, e, _ in spans)

    for m in _SECTION_LABEL_RE.finditer(text):
        if _inside_span(m.start()):
            continue
        spans.append((m.start(), m.end(), m.group(1).strip()))

    for m in _BARE_HEADING_RE.finditer(text):
        if _inside_span(m.start()):
            continue
        line = m.group(1)
        if _is_bare_heading(line):
            spans.append((m.start(), m.end(), line.strip()))

    spans.sort(key=lambda t: t[0])
    return spans


def _split_by_headers(text: str) -> list[tuple[str, str]]:
    """Split text into (section_title, section_body) pairs.

    Returns a list where the first element is ("", preamble_before_first_header).
    Detects markdown ``#`` headers, explicit ``Section:`` labels, and bare
    short-caps heading lines (DOCX/PDF/HTML export plain text).
    """
    parts: list[tuple[str, str]] = []
    last_end = 0
    last_header = ""

    for start, end, title in _heading_spans(text):
        # Body from last position to this header
        body = text[last_end:start].strip()
        if body:
            parts.append((last_header, body))
        last_header = title
        last_end = end

    # Remainder after last header
    body = text[last_end:].strip()
    if body:
        parts.append((last_header, body))

    if not parts:
        parts.append(("", text.strip()))

    return parts


def _split_table(table_text: str, max_size: int) -> list[str]:
    """Split a markdown table into row-groups that fit max_size.

    The header row is repeated in each group.
    """
    lines = table_text.strip().split("\n")
    if len(lines) <= 2:
        return [table_text]

    header = lines[0]
    separator = lines[1] if len(lines) > 1 else ""
    rows = lines[2:]

    groups: list[str] = []
    current: list[str] = [header, separator]
    current_len = len(header) + len(separator) + 2

    for row in rows:
        row_len = len(row) + 1
        if current_len + row_len > max_size and len(current) > 2:
            groups.append("\n".join(current))
            current = [header, separator, row]
            current_len = len(header) + len(separator) + len(row) + 3
        else:
            current.append(row)
            current_len += row_len

    if len(current) > 2:
        groups.append("\n".join(current))
    elif len(current) == 2 and header:
        groups.append("\n".join(current))

    return groups if groups else [table_text]


def _split_paragraphs(text: str, max_size: int) -> list[str]:
    """Split prose into paragraph-level chunks.

    Paragraphs are separated by blank lines. If a single paragraph
    exceeds max_size, it is split at sentence boundaries.
    """
    paragraphs = re.split(r"\n\s*\n", text)
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        # Check if this is a table
        if _TABLE_ROW_RE.match(para):
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_table(para, max_size))
            continue

        # Try to fit paragraph into current chunk
        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= max_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            # Single paragraph too large — split at sentences
            if len(para) > max_size:
                chunks.extend(_split_long_paragraph(para, max_size))
            else:
                current = para

    if current:
        chunks.append(current)

    return chunks


def _split_long_paragraph(text: str, max_size: int) -> list[str]:
    """Split a long paragraph at sentence boundaries."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    current = ""

    for sent in sentences:
        candidate = f"{current} {sent}".strip() if current else sent
        if len(candidate) <= max_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            # Sentence itself too long — hard split
            if len(sent) > max_size:
                for i in range(0, len(sent), max_size):
                    chunks.append(sent[i:i + max_size])
                current = ""
            else:
                current = sent

    if current:
        chunks.append(current)

    return chunks


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _recover_dropped_header_lines(text: str) -> list[tuple[str, str]]:
    """Return header lines that _split_by_headers would silently drop.

    A header line is dropped when nothing but whitespace follows it
    before the next header (or EOF): a leading document title, or a
    heading immediately followed by another heading. Each returned
    (title, line) pair can be emitted as a standalone section so the
    text is chunked and searchable.
    """
    spans = _heading_spans(text)
    recovered: list[tuple[str, str]] = []
    for i, (start, end, title) in enumerate(spans):
        nxt_start = spans[i + 1][0] if i + 1 < len(spans) else len(text)
        tail = text[end:nxt_start].strip()
        if not tail:
            line = text[start:end].strip()
            recovered.append((title, line))
    return recovered


def chunk_document(
    text: str,
    *,
    source: str = "",
    page: int = 0,
    max_chunk_size: int = 1200,
    overlap: int = 200,
) -> list[Chunk]:
    """Chunk a document into retrieval units.

    Args:
        text: Full document text (markdown or plain text).
        source: Filename or URL for citation.
        page: Page number (for paginated documents).
        max_chunk_size: Maximum characters per chunk.
        overlap: Character overlap between consecutive chunks.

    Returns:
        List of Chunk objects with metadata.
    """
    if not text or not text.strip():
        return []

    chunks: list[Chunk] = []
    offset = 0

    # Split by headers first to get section context.
    # Recover header lines that _split_by_headers drops (leading titles,
    # consecutive headings) and emit them as standalone sections so the
    # text is not silently lost.
    sections = _split_by_headers(text)
    dropped = _recover_dropped_header_lines(text)
    if dropped:
        # Interleave: a dropped line belongs before the first section
        # whose body appears after it in the original text.
        merged: list[tuple[str, str]] = []
        d_iter = list(dropped)
        for title, body in sections:
            pos = text.find(body)
            while d_iter and text.find(d_iter[0][1]) < pos:
                merged.append(d_iter.pop(0))
            merged.append((title, body))
        merged.extend(d_iter)
        sections = merged

    for section_title, section_body in sections:
        if not section_body.strip():
            continue

        # Determine offset of this section in the original text
        section_offset = text.find(section_body, max(0, offset - len(section_title)))
        if section_offset < 0:
            section_offset = offset

        # Split section body into chunks.
        # The header line is prepended to the body first so it cannot be
        # dropped (it is not part of any body segment) and every chunk of
        # the section carries its section context. Skip the prefix when
        # the body already begins with the header line (recovered
        # standalone sections carry their own line).
        body_strips = section_body.lstrip()
        first_line = body_strips.split("\n", 1)[0].strip()
        # The body already leads with the heading line when it is a recovered
        # standalone section (its own line) or a markdown header we kept.
        already_has_header = bool(section_title) and (
            first_line == section_title
            or (first_line.startswith("#") and section_title in first_line)
        )
        if section_title and not already_has_header:
            body_for_split = f"## {section_title}\n{section_body}"
        else:
            body_for_split = section_body
        raw_chunks = _split_paragraphs(body_for_split, max_chunk_size)

        for i, rc in enumerate(raw_chunks):
            # Apply overlap: prepend tail of previous chunk
            if i > 0 and overlap > 0:
                prev_tail = raw_chunks[i - 1][-overlap:]
                rc = f"{prev_tail}\n{rc}"

            chunk_id = f"{source.replace('/', '_').replace(' ', '_')}_{page}_{len(chunks)}"
            chunks.append(Chunk(
                text=rc.strip(),
                source=source,
                page=page,
                section=section_title,
                char_offset=section_offset + i * max_chunk_size,
                chunk_id=chunk_id,
            ))

        offset += len(section_body)

    return chunks


def chunk_pdf_pages(
    pages: list[tuple[int, str]],
    *,
    source: str = "",
    max_chunk_size: int = 1200,
    overlap: int = 200,
) -> list[Chunk]:
    """Chunk a paginated document (e.g., PDF pages).

    Args:
        pages: List of (page_number, page_text) tuples.
        source: Filename for citation.
        max_chunk_size: Maximum characters per chunk.
        overlap: Character overlap.

    Returns:
        List of Chunk objects.
    """
    all_chunks: list[Chunk] = []
    for page_num, page_text in pages:
        page_chunks = chunk_document(
            page_text,
            source=source,
            page=page_num,
            max_chunk_size=max_chunk_size,
            overlap=overlap,
        )
        all_chunks.extend(page_chunks)
    return all_chunks
