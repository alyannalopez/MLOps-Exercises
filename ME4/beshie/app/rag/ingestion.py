"""Document ingestion pipeline — extract, chunk, embed, store.

Orchestrates the full ingestion workflow:
  1. Extract text from various document formats
  2. Extract images and run OCR (if available)
  3. Chunk the text (structure-aware)
  4. Generate embeddings
  5. Store in the vector store
  6. Publish progress events to EventBus

Supported formats:
  * PDF (text + images via PyMuPDF)
  * Markdown (.md)
  * Plain text (.txt)
  * HTML (basic extraction)
  * DOCX (via python-docx if available)

Design:
  * Async throughout (non-blocking).
  * Progress events at each stage (IngestionProgressEvent).
  * Errors are logged and reported, not raised (one bad file
    doesn't kill a batch).
  * Idempotent: re-ingesting a source replaces old chunks.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.events import EventBus, IngestionProgressEvent
from app.rag.chunker import Chunk, chunk_document, chunk_pdf_pages
from app.rag.embeddings import EmbeddingProvider
from app.rag.ocr import ImageProcessor, OCREngine, process_document_images
from app.rag.vision import VisionDescriber, describe_figures, figure_identifier
from app.rag.office import blocks_to_text, extract_office
from app.rag.store import InMemoryStore, StoredChunk, VectorStore

log = logging.getLogger("beshie.rag.ingestion")


@dataclass
class IngestionResult:
    """Result of ingesting a single document."""
    source: str
    success: bool
    chunks_added: int = 0
    images_extracted: int = 0
    ocr_texts: int = 0
    vision_descriptions: int = 0
    error: str = ""
    duration_ms: float = 0.0
    file_size_bytes: int = 0
    sha256: str = ""


@dataclass
class BatchIngestionResult:
    """Result of ingesting a batch of documents."""
    total_files: int
    succeeded: int = 0
    failed: int = 0
    total_chunks: int = 0
    results: list[IngestionResult] = field(default_factory=list)
    duration_ms: float = 0.0


# ---------------------------------------------------------------------------
# Text extractors (format-specific)
# ---------------------------------------------------------------------------

def extract_text_markdown(content: bytes) -> str:
    """Extract text from markdown (essentially the content itself)."""
    return content.decode("utf-8", errors="replace")


def extract_text_plain(content: bytes) -> str:
    """Extract text from plain text file."""
    return content.decode("utf-8", errors="replace")


def extract_text_html(content: bytes) -> str:
    """Extract readable text from HTML, PRESERVING block structure.

    Headings, paragraphs, list items, and table cells become separate lines
    so the chunker can recover section context and keep tables coherent.
    Uses BeautifulSoup when available; falls back to a regex strip otherwise.
    """
    html = content.decode("utf-8", errors="replace")
    try:
        from bs4 import BeautifulSoup, NavigableString
        soup = BeautifulSoup(html, "lxml" if _have_lxml() else "html.parser")
        for tag in soup(["script", "style", "noscript", "template"]):
            tag.decompose()
        block_tags = {
            "h1", "h2", "h3", "h4", "h5", "h6", "p", "div", "br", "hr",
            "li", "ul", "ol", "tr", "td", "th", "table", "section",
            "article", "header", "footer", "blockquote", "pre", "dt", "dd",
        }
        # Emit a line for each block element that has NO descendant block
        # element (so nested blocks aren't double-counted).
        out: list[str] = []
        heading_tags = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}

        def _has_block_desc(el) -> bool:
            return el.find(list(block_tags)) is not None

        for el in soup.find_all(True):
            if el.name in block_tags and not _has_block_desc(el):
                txt = el.get_text(" ", strip=True)
                if txt:
                    if el.name in heading_tags:
                        # Emit as a markdown header so the chunker recovers
                        # section context from the real heading structure.
                        out.append("#" * heading_tags[el.name] + " " + txt)
                    else:
                        out.append(txt)
        # Any text sitting directly in <body>/<html> (no block wrapper).
        if not out:
            txt = soup.get_text(" ", strip=True)
            if txt:
                out.append(txt)
        return "\n\n".join(out).strip()
    except ImportError:
        pass
    # Regex fallback: strip tags, keep line breaks for block tags.
    html = re.sub(r"<(script|style|noscript)[^>]*>.*?</\1>", "", html,
                  flags=re.DOTALL | re.IGNORECASE)
    html = re.sub(r"</?(?:h[1-6]|p|div|li|tr|br|hr|table|section|blockquote|pre)[^>]*>", "\n", html)
    text = re.sub(r"<[^>]+>", " ", html)
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.split("\n")]
    return "\n\n".join(ln for ln in lines if ln).strip()


def _have_lxml() -> bool:
    try:
        import lxml  # noqa: F401
        return True
    except ImportError:
        return False


def extract_text_pdf(content: bytes) -> tuple[str, list[tuple[int, str]]]:
    """Extract text from PDF. Returns (full_text, pages).

    pages is a list of (page_number, page_text) tuples.
    Falls back to empty if PyMuPDF is not available.
    """
    try:
        import fitz
    except ImportError:
        log.warning("PyMuPDF not available — cannot extract PDF text")
        return "", []

    import io
    pages: list[tuple[int, str]] = []
    try:
        doc = fitz.open(stream=content, filetype="pdf")
        for page_num, page in enumerate(doc, 1):
            text = page.get_text("text").strip()
            # Extract ruled/grid tables as structured rows so they stay
            # coherent (cell order + alignment) instead of scattered text.
            try:
                for tbl in page.find_tables().tables:
                    rows = [[(c or "").strip() for c in row] for row in tbl.extract()]
                    if rows and any(any(r) for r in rows):
                        from app.rag.office import serialize_table
                        text = (text + "\n\n" if text else "") + serialize_table(
                            rows, caption=f"[Tab. {page_num} of p.{page_num}]"
                        )
            except Exception as te:
                log.debug("PDF table extraction failed on page %d: %s", page_num, te)
            if text:
                pages.append((page_num, text))
        doc.close()
    except Exception as e:
        log.error("PDF extraction failed: %s", e)
        return "", []

    full_text = "\n\n".join(text for _, text in pages)
    return full_text, pages


def extract_text_docx(content: bytes) -> str:
    """Extract text from DOCX (requires python-docx)."""
    try:
        import docx
    except ImportError:
        log.warning("python-docx not available — cannot extract DOCX text")
        return ""

    import io
    try:
        from docx.document import Document as _Doc
        from docx.oxml.table import CT_Tbl
        from docx.oxml.text.paragraph import CT_P
        from docx.table import Table as _Table
        from docx.text.paragraph import Paragraph as _Paragraph

        doc = docx.Document(io.BytesIO(content))

        def _iter_block_items(parent):
            """Yield paragraphs and tables in body order (incl. nested)."""
            if isinstance(parent, _Doc):
                parent_elm = parent.element.body
            elif isinstance(parent, _Table):
                parent_elm = parent._tbl
            else:
                parent_elm = parent._element
            for child in parent_elm.iterchildren():
                if isinstance(child, CT_P):
                    yield _Paragraph(child, parent)
                elif isinstance(child, CT_Tbl):
                    yield _Table(child, parent)

        def _table_text(tbl: _Table) -> str:
            from app.rag.office import serialize_table
            rows = [[c.text.strip() for c in row.cells] for row in tbl.rows]
            if not any(any(r) for r in rows):
                return ""
            n = _table_counter[0]
            _table_counter[0] = n + 1
            return serialize_table(rows, caption=f"[Tab. {n}]")

        parts: list[str] = []
        _table_counter = [0]

        def _para_level(p) -> int:
            """Map a paragraph's Word style to a markdown heading level (0 = body)."""
            try:
                name = (p.style.name or "").lower()
            except Exception:
                return 0
            if name == "title":
                return 1
            if name.startswith("heading"):
                m = re.search(r"(\d+)", name)
                return int(m.group(1)) if m else 2
            return 0

        def _walk(container) -> None:
            for item in _iter_block_items(container):
                if isinstance(item, _Paragraph):
                    t = item.text.strip()
                    if t:
                        lvl = _para_level(item)
                        parts.append(f"{'#' * lvl} {t}" if lvl else t)
                else:  # table
                    t = _table_text(item)
                    if t:
                        parts.append(t)
                    # _table_text already flattened every cell (including
                    # nested tables) into the serialized rows. Do NOT recurse
                    # into cells again — that duplicated every table as loose
                    # cell lines and broke downstream structure detection.

        _walk(doc)
        return "\n\n".join(parts)
    except Exception as e:
        log.error("DOCX extraction failed: %s", e)
        return ""


# Format dispatch
_FORMAT_EXTENSIONS: dict[str, str] = {
    ".md": "markdown",
    ".markdown": "markdown",
    ".txt": "plain",
    ".text": "plain",
    ".html": "html",
    ".htm": "html",
    ".pdf": "pdf",
    ".docx": "docx",
    ".csv": "csv",
    ".tsv": "tsv",
    ".xlsx": "xlsx",
    ".pptx": "pptx",
    ".zip": "zip",
}


_ASSET_TAG_RE = re.compile(r"\[(Fig\.|Eq\.|Tab\.|Chart |Diagram |Photo |Screenshot )[^]]*\]")


def _asset_id_for_chunk(text: str) -> str:
    """Return the first figure/table/equation tag in a chunk's text, or "".

    Tags are written by the ingestion pipeline (vision blocks, PDF/DOCX
    table captions). Storing the tag as metadata["asset_id"] lets
    citations name the specific visual aid, not just its page.
    """
    m = _ASSET_TAG_RE.search(text)
    return m.group(0) if m else ""


def detect_format(filename: str) -> str:
    """Detect document format from extension."""
    ext = Path(filename).suffix.lower()
    return _FORMAT_EXTENSIONS.get(ext, "unknown")


# ---------------------------------------------------------------------------
# Document Ingester
# ---------------------------------------------------------------------------

class DocumentIngester:
    """Orchestrates document ingestion into the RAG knowledge base.

    Usage:
        ingester = DocumentIngester(store, embedder, bus)
        result = await ingester.ingest_file("report.pdf")
        batch = await ingester.ingest_directory("./docs/")
    """

    def __init__(
        self,
        store: VectorStore,
        embedder: EmbeddingProvider,
        bus: EventBus | None = None,
        *,
        max_chunk_size: int = 1200,
        overlap: int = 200,
        run_ocr: bool = True,
        max_file_size_mb: int = 50,
        vision_describer: VisionDescriber | None = None,
        vision_max_images: int = 8,
    ):
        self._store = store
        self._embedder = embedder
        self._bus = bus
        self._max_chunk_size = max_chunk_size
        self._overlap = overlap
        self._run_ocr = run_ocr
        self._max_file_size = max_file_size_mb * 1024 * 1024
        self._vision = vision_describer
        self._vision_max_images = vision_max_images

    async def _publish_progress(
        self,
        source: str,
        stage: str,
        progress: float,
        message: str = "",
    ) -> None:
        """Publish an ingestion progress event (if bus available)."""
        if self._bus is None:
            return
        try:
            await self._bus.publish(IngestionProgressEvent(
                file_name=source,
                stage=stage,
                progress=progress,
                message=message,
            ))
        except Exception as e:
            log.debug("failed to publish progress event: %s", e)

    async def ingest_file(self, file_path: str | Path) -> IngestionResult:
        """Ingest a single document file.

        Steps:
          1. Validate file (size, format)
          2. Extract text
          3. Extract images + OCR (if enabled)
          4. Chunk text
          5. Generate embeddings
          6. Store (replacing old chunks from same source)
          7. Report result
        """
        t0 = time.perf_counter()
        path = Path(file_path)
        source = str(path)
        result = IngestionResult(source=source, success=False)

        # Step 1: Validate
        await self._publish_progress(source, "validate", 0.05, "Validating file")

        if not path.exists():
            result.error = f"File not found: {path}"
            result.duration_ms = (time.perf_counter() - t0) * 1000
            return result

        file_size = path.stat().st_size
        result.file_size_bytes = file_size

        if file_size > self._max_file_size:
            result.error = f"File too large ({file_size} bytes > {self._max_file_size})"
            result.duration_ms = (time.perf_counter() - t0) * 1000
            return result

        fmt = detect_format(str(path))
        if fmt == "unknown":
            result.error = f"Unsupported format: {path.suffix}"
            result.duration_ms = (time.perf_counter() - t0) * 1000
            return result

        # Compute checksum
        sha = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(65536), b""):
                sha.update(block)
        result.sha256 = sha.hexdigest()

        # Step 2: Extract text
        await self._publish_progress(source, "extract", 0.15, f"Extracting text ({fmt})")

        content = path.read_bytes()
        pages: list[tuple[int, str]] = []

        if fmt == "pdf":
            full_text, pages = extract_text_pdf(content)
        elif fmt == "markdown":
            full_text = extract_text_markdown(content)
        elif fmt == "plain":
            full_text = extract_text_plain(content)
        elif fmt == "html":
            full_text = extract_text_html(content)
        elif fmt == "docx":
            full_text = extract_text_docx(content)
        elif fmt in ("csv", "tsv", "xlsx", "pptx"):
            blocks, err = extract_office(fmt, content, filename=path.name)
            if err:
                result.error = err
                result.duration_ms = (time.perf_counter() - t0) * 1000
                return result
            full_text = blocks_to_text(blocks)
        else:
            result.error = f"Extraction not implemented for: {fmt}"
            result.duration_ms = (time.perf_counter() - t0) * 1000
            return result

        # Step 3: Images + OCR
        # Runs BEFORE the empty-text check: a scanned document has no text
        # layer, so OCR is its only source of content.
        await self._publish_progress(source, "images", 0.30, "Extracting images")

        ocr_text_blocks: list[str] = []
        images: list = []
        ocr_results: list = []
        if self._run_ocr:
            try:
                images, ocr_results = await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda: process_document_images(path, source=source, run_ocr=self._run_ocr),
                )
                result.images_extracted = len(images)
                for img, ocr in zip(images, ocr_results):
                    if ocr.success and ocr.text.strip():
                        ocr_text_blocks.append(
                            f"[Figure p.{img.page}] {ocr.text.strip()}"
                        )
                        result.ocr_texts += 1
            except Exception as e:
                log.warning("image extraction failed for %s: %s", source, e)

        # Step 3b: Visual understanding (M1-F.3)
        # OCR covers printed text; charts, diagrams, equations, and
        # photographs need a vision model to become answerable content.
        # Also covers vector-drawn figures (no embedded images) via
        # full-page renders of PDFs.
        vision_blocks: list[str] = []
        if (self._vision is not None and self._vision.enabled
                and (images or fmt == "pdf")):
            await self._publish_progress(source, "vision", 0.38, "Describing figures")
            try:
                pairs = await describe_figures(
                    images, ocr_results, self._vision,
                    context=source,  # full path: needed for page-render fallback
                    max_images=self._vision_max_images,
                )
                fig_ordinals: dict[int, int] = {}  # page -> count seen
                for img_idx, page, desc in pairs:
                    if desc.success and desc.text.strip():
                        ord_n = fig_ordinals.get(page, 0) + 1
                        fig_ordinals[page] = ord_n
                        fig_id = figure_identifier(desc.image_kind, page, ord_n)
                        # Inline tag: the anchor that chunk metadata will
                        # reference so citations can name the figure.
                        vision_blocks.append(f"[{fig_id}] {desc.text.strip()}")
                        result.vision_descriptions += 1
            except Exception as e:
                log.warning("vision description failed for %s: %s", source, e)

        # Append OCR + vision text to the document
        extra_blocks = ocr_text_blocks + vision_blocks
        if extra_blocks:
            full_text = (full_text + "\n\n" if full_text.strip() else "") + \
                "\n\n".join(extra_blocks)

        if not full_text.strip():
            result.error = "No text extracted from document"
            result.duration_ms = (time.perf_counter() - t0) * 1000
            return result

        # Step 4: Chunk
        await self._publish_progress(source, "chunk", 0.45, "Chunking document")

        if pages:
            # Merge extra blocks (OCR + vision) into the LAST page so the
            # page-based chunker preserves them. Appending to full_text
            # alone would be discarded for PDFs (pages win).
            if extra_blocks:
                merged = list(pages)
                last_page, last_text = merged[-1]
                merged[-1] = (last_page,
                              (last_text + "\n\n" if last_text.strip() else "")
                              + "\n\n".join(extra_blocks))
                pages = merged
            chunks = chunk_pdf_pages(
                pages,
                source=source,
                max_chunk_size=self._max_chunk_size,
                overlap=self._overlap,
            )
        else:
            chunks = chunk_document(
                full_text,
                source=source,
                max_chunk_size=self._max_chunk_size,
                overlap=self._overlap,
            )

        if not chunks:
            result.error = "No chunks produced"
            result.duration_ms = (time.perf_counter() - t0) * 1000
            return result

        # Step 5: Embed
        await self._publish_progress(source, "embed", 0.60, f"Embedding {len(chunks)} chunks")

        texts = [c.text for c in chunks]
        # Batch embed (process in groups of 32 to manage memory)
        BATCH = 32
        all_embeddings: list[Any] = []
        for i in range(0, len(texts), BATCH):
            batch = texts[i:i + BATCH]
            embs = await self._embedder.embed(batch)
            all_embeddings.extend(embs)
            await self._publish_progress(
                source, "embed",
                0.60 + 0.20 * (i + len(batch)) / len(texts),
                f"Embedded {min(i + BATCH, len(texts))}/{len(texts)}"
            )

        # Step 6: Store (replace existing)
        await self._publish_progress(source, "store", 0.85, "Storing chunks")

        # Remove old chunks from this source
        await self._store.delete(source)

        stored_chunks = []
        for i, c in enumerate(chunks):
            meta = dict(c.metadata)
            # Attach the visual-aid identifier when this chunk contains a
            # figure or table tag (see _attach_asset_ids below).
            asset_id = _asset_id_for_chunk(c.text)
            if asset_id:
                meta["asset_id"] = asset_id
            stored_chunks.append(StoredChunk(
                chunk_id=c.chunk_id,
                text=c.text,
                embedding=all_embeddings[i],
                source=c.source,
                page=c.page,
                section=c.section,
                char_offset=c.char_offset,
                metadata=meta,
            ))

        added = await self._store.add(stored_chunks)
        result.chunks_added = added

        # Step 7: Done
        await self._publish_progress(source, "complete", 1.0, f"Ingested {added} chunks")

        result.success = True
        result.duration_ms = (time.perf_counter() - t0) * 1000
        log.info("ingested %s: %d chunks, %d images, %d vision, %.0fms",
                 source, added, result.images_extracted,
                 result.vision_descriptions, result.duration_ms)

        return result

    async def ingest_zip(self, zip_path: str | Path) -> BatchIngestionResult:
        """Ingest every supported document inside a ZIP archive.

        The archive is extracted to a temporary directory and fed through the
        same ``ingest_directory`` path used for folders, so per-file format
        dispatch, OCR/vision, chunking, embedding, and store replacement are
        all reused unchanged. Members whose names escape the extraction root
        (zip-slip) are skipped, and the total uncompressed size is capped to
        avoid decompression bombs. Unsupported member types are ignored (the
        directory scan only picks supported formats).
        """
        import tempfile
        import zipfile

        t0 = time.perf_counter()
        path = Path(zip_path)
        batch = BatchIngestionResult(total_files=0)

        if not path.exists():
            log.error("zip not found: %s", path)
            return batch

        file_size = path.stat().st_size
        if file_size > self._max_file_size:
            log.error("zip too large: %s (%d bytes)", path, file_size)
            return batch

        # Cap total uncompressed bytes (decompression-bomb guard).
        max_uncompressed = self._max_file_size * 4

        tmpdir = tempfile.mkdtemp(prefix="beshie_zip_")
        try:
            try:
                with zipfile.ZipFile(path, "r") as zf:
                    root = Path(tmpdir).resolve()
                    total = 0
                    for member in zf.namelist():
                        # Skip directories and zip-slip entries.
                        target = (root / member).resolve()
                        if not str(target).startswith(str(root) + os.sep) and target != root:
                            log.warning("skipping unsafe zip member: %s", member)
                            continue
                        if member.endswith("/"):
                            target.mkdir(parents=True, exist_ok=True)
                            continue
                        data = zf.read(member)
                        total += len(data)
                        if total > max_uncompressed:
                            log.error(
                                "zip %s exceeds uncompressed cap (%d bytes); aborting",
                                path, max_uncompressed,
                            )
                            break
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(data)
            except zipfile.BadZipFile as e:
                log.error("bad zip %s: %s", path, e)
                return batch

            # Reuse the directory ingestion path (recursive so nested folders
            # inside the archive are covered).
            return await self._ingest_dir_recursive(Path(tmpdir), t0)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    async def _ingest_dir_recursive(self, dir_path: Path, t0: float) -> BatchIngestionResult:
        """Ingest supported documents in a directory tree (recursive).

        Mirrors ``ingest_directory`` but walks subdirectories, so archives
        extracted from ZIPs (and nested folder structures) are fully covered.
        """
        batch = BatchIngestionResult(total_files=0)
        if not dir_path.is_dir():
            return batch

        files = sorted(
            f for f in dir_path.rglob("*")
            if f.is_file() and detect_format(f.name) != "unknown"
        )
        batch.total_files = len(files)

        for i, f in enumerate(files):
            await self._publish_progress(
                str(dir_path), "batch",
                i / max(len(files), 1),
                f"Processing {f.name} ({i + 1}/{len(files)})",
            )
            result = await self.ingest_file(f)
            batch.results.append(result)
            if result.success:
                batch.succeeded += 1
                batch.total_chunks += result.chunks_added
            else:
                batch.failed += 1

        batch.duration_ms = (time.perf_counter() - t0) * 1000
        log.info(
            "recursive ingestion: %d/%d succeeded, %d chunks, %.0fms",
            batch.succeeded, batch.total_files,
            batch.total_chunks, batch.duration_ms,
        )
        return batch

    async def ingest_directory(self, dir_path: str | Path) -> BatchIngestionResult:
        """Ingest all supported documents in a directory (non-recursive)."""
        t0 = time.perf_counter()
        path = Path(dir_path)
        batch = BatchIngestionResult(total_files=0)

        if not path.is_dir():
            log.error("directory not found: %s", path)
            return batch

        # Collect supported files
        files = sorted(
            f for f in path.iterdir()
            if f.is_file() and detect_format(f.name) != "unknown"
        )
        batch.total_files = len(files)

        for i, f in enumerate(files):
            await self._publish_progress(
                str(path), "batch",
                i / max(len(files), 1),
                f"Processing {f.name} ({i+1}/{len(files)})"
            )
            result = await self.ingest_file(f)
            batch.results.append(result)
            if result.success:
                batch.succeeded += 1
                batch.total_chunks += result.chunks_added
            else:
                batch.failed += 1

        batch.duration_ms = (time.perf_counter() - t0) * 1000
        log.info("batch ingestion: %d/%d succeeded, %d chunks, %.0fms",
                 batch.succeeded, batch.total_files,
                 batch.total_chunks, batch.duration_ms)

        return batch

    async def ingest_text(
        self,
        text: str,
        *,
        source: str = "inline",
        page: int = 0,
    ) -> IngestionResult:
        """Ingest raw text directly (no file I/O).

        Useful for: API submissions, test fixtures, web content.
        """
        t0 = time.perf_counter()
        result = IngestionResult(source=source, success=False)

        if not text.strip():
            result.error = "Empty text"
            result.duration_ms = (time.perf_counter() - t0) * 1000
            return result

        await self._publish_progress(source, "extract", 0.1, "Processing inline text")

        # Chunk
        await self._publish_progress(source, "chunk", 0.3, "Chunking text")
        chunks = chunk_document(
            text,
            source=source,
            page=page,
            max_chunk_size=self._max_chunk_size,
            overlap=self._overlap,
        )

        if not chunks:
            result.error = "No chunks produced"
            result.duration_ms = (time.perf_counter() - t0) * 1000
            return result

        # Embed
        await self._publish_progress(source, "embed", 0.5, f"Embedding {len(chunks)} chunks")
        texts = [c.text for c in chunks]
        embeddings = await self._embedder.embed(texts)

        # Store (replace)
        await self._publish_progress(source, "store", 0.8, "Storing chunks")
        await self._store.delete(source)
        stored = [
            StoredChunk(
                chunk_id=c.chunk_id,
                text=c.text,
                embedding=embeddings[i],
                source=c.source,
                page=c.page,
                section=c.section,
                char_offset=c.char_offset,
                metadata=c.metadata,
            )
            for i, c in enumerate(chunks)
        ]
        added = await self._store.add(stored)

        await self._publish_progress(source, "complete", 1.0, f"Ingested {added} chunks")

        result.success = True
        result.chunks_added = added
        result.duration_ms = (time.perf_counter() - t0) * 1000

        return result
