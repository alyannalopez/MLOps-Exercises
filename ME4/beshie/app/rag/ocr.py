"""Image extraction and OCR for multimodal document processing.

Extracts images from PDFs and documents, runs OCR to convert
scanned text and figures into searchable text.

Design:
  * ImageProcessor: extract images from PDFs (PyMuPDF/fitz) or
    standalone image files (Pillow).
  * OCREngine: pytesseract wrapper with confidence scoring.
  * Graceful degradation: returns empty results if tesseract or
    pymupdf is not installed.
  * Metadata: image position, page, confidence, dimensions.
"""
from __future__ import annotations

import io
import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger("beshie.rag.ocr")


@dataclass
class ExtractedImage:
    """An image extracted from a document."""
    data: bytes                 # Raw image bytes (PNG or JPEG)
    format: str = "png"         # "png" | "jpeg"
    width: int = 0
    height: int = 0
    page: int = 0               # Source page (0 = unknown)
    position: tuple[float, float, float, float] = (0, 0, 0, 0)  # bbox
    source: str = ""            # Source document
    image_index: int = 0        # Index within the document


@dataclass
class OCRResult:
    """OCR output for a single image."""
    text: str = ""
    confidence: float = 0.0     # Average word confidence (0-100)
    word_count: int = 0
    processing_time_ms: float = 0.0
    success: bool = True
    error: str = ""


# ---------------------------------------------------------------------------
# Image Processor
# ---------------------------------------------------------------------------

class ImageProcessor:
    """Extract and preprocess images from documents.

    Supports:
      * PDF files (via PyMuPDF/fitz) — extracts embedded images
      * Standalone images (PNG, JPEG, TIFF) — via Pillow
    """

    def __init__(self, *, min_width: int = 50, min_height: int = 50):
        self._min_width = min_width
        self._min_height = min_height
        self._has_pil = False
        self._has_fitz = False
        self._check_deps()

    def _check_deps(self) -> None:
        try:
            from PIL import Image  # noqa: F401
            self._has_pil = True
        except ImportError:
            pass
        try:
            import fitz  # noqa: F401
            self._has_fitz = True
        except ImportError:
            pass

    @property
    def pil_available(self) -> bool:
        return self._has_pil

    @property
    def fitz_available(self) -> bool:
        return self._has_fitz

    def extract_from_pdf(self, pdf_path: str | Path, *, source: str = "") -> list[ExtractedImage]:
        """Extract all images from a PDF file.

        Returns empty list if PyMuPDF is not available.
        """
        if not self._has_fitz:
            log.warning("PyMuPDF not available — cannot extract images from PDF")
            return []

        import fitz
        images: list[ExtractedImage] = []
        source = source or str(pdf_path)

        try:
            doc = fitz.open(str(pdf_path))
        except Exception as e:
            log.error("failed to open PDF %s: %s", pdf_path, e)
            return []

        for page_num, page in enumerate(doc, 1):
            for img_idx, img_info in enumerate(page.get_images(full=True)):
                xref = img_info[0]
                try:
                    pix = fitz.Pixmap(doc, xref)
                    if pix.width < self._min_width or pix.height < self._min_height:
                        continue

                    # Convert to PNG bytes
                    if pix.n > 4:  # CMYK or other
                        pix = fitz.Pixmap(fitz.csRGB, pix)
                    img_data = pix.tobytes("png")

                    # Get bounding box
                    rects = page.get_image_rects(xref)
                    bbox = (0.0, 0.0, 0.0, 0.0)
                    if rects:
                        r = rects[0]
                        bbox = (r.x0, r.y0, r.x1, r.y1)

                    images.append(ExtractedImage(
                        data=img_data,
                        format="png",
                        width=pix.width,
                        height=pix.height,
                        page=page_num,
                        position=bbox,
                        source=source,
                        image_index=len(images),
                    ))
                except Exception as e:
                    log.debug("failed to extract image xref=%d: %s", xref, e)
                    continue

        doc.close()
        log.info("extracted %d images from %s", len(images), source)
        return images

    def load_image(self, image_path: str | Path, *, source: str = "") -> ExtractedImage | None:
        """Load a standalone image file.

        Returns None if Pillow is not available or file cannot be read.
        """
        if not self._has_pil:
            log.warning("Pillow not available — cannot load image")
            return None

        from PIL import Image
        path = Path(image_path)
        source = source or str(path)

        try:
            with Image.open(path) as img:
                if img.width < self._min_width or img.height < self._min_height:
                    return None

                buf = io.BytesIO()
                fmt = "png" if img.mode in ("RGBA", "LA", "PA") else "jpeg"
                if fmt == "jpeg" and img.mode not in ("RGB", "L"):
                    img = img.convert("RGB")
                img.save(buf, format=fmt.upper())
                data = buf.getvalue()

            return ExtractedImage(
                data=data,
                format=fmt,
                width=img.width,
                height=img.height,
                page=0,
                source=source,
                image_index=0,
            )
        except Exception as e:
            log.error("failed to load image %s: %s", image_path, e)
            return None

    def preprocess_for_ocr(self, image: ExtractedImage) -> bytes:
        """Preprocess an image for better OCR results.

        - Upscale small images (min 100px per side)
        - Convert to grayscale
        - Apply light contrast enhancement
        """
        if not self._has_pil:
            return image.data

        from PIL import Image, ImageEnhance, ImageOps

        try:
            img = Image.open(io.BytesIO(image.data))

            # Convert to grayscale
            if img.mode != "L":
                img = ImageOps.grayscale(img)

            # Upscale if small
            if img.width < 100 or img.height < 100:
                scale = max(100 / img.width, 100 / img.height)
                new_size = (int(img.width * scale), int(img.height * scale))
                img = img.resize(new_size, Image.LANCZOS)

            # Enhance contrast
            enhancer = ImageEnhance.Contrast(img)
            img = enhancer.enhance(1.5)

            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()
        except Exception as e:
            log.debug("preprocessing failed, returning original: %s", e)
            return image.data


# ---------------------------------------------------------------------------
# OCR Engine
# ---------------------------------------------------------------------------

class OCREngine:
    """OCR via pytesseract with graceful degradation.

    Returns empty results (success=False) if tesseract is not installed.
    """

    def __init__(self, *, language: str = "eng", timeout: float = 30.0):
        self._language = language
        self._timeout = timeout
        self._available: bool | None = None  # Lazy check

    def _check_available(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            import pytesseract
            # Check if tesseract binary exists
            pytesseract.get_tesseract_version()
            self._available = True
        except Exception:
            self._available = False
            log.info("tesseract not available — OCR will return empty results")
        return self._available

    @property
    def available(self) -> bool:
        return self._check_available()

    def recognize(self, image_data: bytes, *, preprocess: bool = True) -> OCRResult:
        """Run OCR on image bytes.

        Args:
            image_data: PNG/JPEG image bytes.
            preprocess: Whether to apply preprocessing (requires Pillow).

        Returns:
            OCRResult with text, confidence, and timing.
        """
        import time
        t0 = time.perf_counter()

        if not self._check_available():
            return OCRResult(
                text="",
                confidence=0.0,
                word_count=0,
                processing_time_ms=(time.perf_counter() - t0) * 1000,
                success=False,
                error="tesseract not installed",
            )

        try:
            import pytesseract
            from PIL import Image

            img = Image.open(io.BytesIO(image_data))

            # Run OCR with word-level data for confidence
            data = pytesseract.image_to_data(
                img,
                lang=self._language,
                output_type=pytesseract.Output.DICT,
            )

            words: list[str] = []
            confidences: list[float] = []

            for i, word in enumerate(data["text"]):
                conf = float(data["conf"][i])
                if conf >= 0 and word.strip():
                    words.append(word.strip())
                    confidences.append(conf)

            text = " ".join(words)
            avg_conf = sum(confidences) / len(confidences) if confidences else 0.0

            elapsed = (time.perf_counter() - t0) * 1000
            log.debug("OCR: %d words, confidence=%.1f%%, %.0fms",
                      len(words), avg_conf, elapsed)

            return OCRResult(
                text=text,
                confidence=avg_conf,
                word_count=len(words),
                processing_time_ms=elapsed,
                success=True,
            )

        except Exception as e:
            elapsed = (time.perf_counter() - t0) * 1000
            log.error("OCR failed: %s", e)
            return OCRResult(
                text="",
                confidence=0.0,
                word_count=0,
                processing_time_ms=elapsed,
                success=False,
                error=str(e),
            )


# ---------------------------------------------------------------------------
# Convenience: process a document's images
# ---------------------------------------------------------------------------

def process_document_images(
    doc_path: str | Path,
    *,
    source: str = "",
    run_ocr: bool = True,
) -> tuple[list[ExtractedImage], list[OCRResult]]:
    """Extract images from a document and optionally run OCR.

    Returns:
        (images, ocr_results) — parallel lists.
        ocr_results[i] corresponds to images[i].
    """
    processor = ImageProcessor()
    ocr_engine = OCREngine()

    path = Path(doc_path)
    source = source or str(path)

    # Determine extraction method
    if path.suffix.lower() == ".pdf":
        images = processor.extract_from_pdf(path, source=source)
    elif path.suffix.lower() in (".png", ".jpg", ".jpeg", ".tiff", ".bmp"):
        img = processor.load_image(path, source=source)
        images = [img] if img else []
    else:
        log.warning("unsupported document type for image extraction: %s", path.suffix)
        return [], []

    # Run OCR on each image
    ocr_results: list[OCRResult] = []
    for img in images:
        if run_ocr and ocr_engine.available:
            processed = processor.preprocess_for_ocr(img)
            result = ocr_engine.recognize(processed)
        else:
            result = OCRResult(success=False, error="OCR not available")
        ocr_results.append(result)

    log.info("processed %d images from %s (%d with OCR text)",
             len(images), source,
             sum(1 for r in ocr_results if r.success and r.text))

    return images, ocr_results
