"""Visual understanding for document figures — M1-F.3.

OCR (ocr.py) recognizes printed text. This module goes further: it sends
figure images (charts, diagrams, equations, photographs) to a multimodal
vision model via OpenRouter and obtains a structured natural-language
description that captures VALUES, LABELS, TRENDS, and RELATIONSHIPS —
the content that OCR alone cannot recover.

Design:
  * VisionDescriber: async client for OpenRouter chat/completions with
    image_url (base64 data URI) content parts.
  * Prompt engineering: figure-type-specific instructions (chart →
    axis labels, series, verbatim values, trends; diagram → components
    and flow; equation → LaTeX transcription; photo → objects/context).
  * Image preprocessing: downscale to max_dim, re-encode as JPEG to
    keep payloads small.
  * Graceful degradation: any failure (network, auth, model error,
    oversized image) returns "" and logs — the ingestion pipeline
    continues with OCR text only.
  * Cost control: max_images_per_doc cap, applied by the caller.

No secrets are ever logged; error messages are sanitized before logging.
"""
from __future__ import annotations

import base64
import io
import logging
import re
from dataclasses import dataclass
from typing import Any

log = logging.getLogger("beshie.rag.vision")

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

DEFAULT_VISION_MODEL = "openai/gpt-4o-mini"

# Minimum OCR text length for an image to be treated as "already covered
# by OCR" and skipped by the vision model. Dense text pages/screenshots
# yield long OCR output; charts/diagrams/photos yield little or none.
OCR_TEXT_SKIP_THRESHOLD = 200

VISION_PROMPT = """You are a document-analysis engine. Describe the figure shown in this image so that a question-answering system can answer questions about it WITHOUT seeing the image.

Rules:
- First classify the figure type: chart/graph, diagram, table, equation/math, photograph, screenshot, or other.
- CHARTS/GRAPHS: state the chart type, axis labels and units, every series name, and the DATA VALUES verbatim (read numbers from axes/labels/legends as precisely as possible). State the trend or comparison the chart illustrates.
- DIAGRAMS: name every component/node, the connectors/arrows, and the flow or relationship they express.
- TABLES: reproduce the table contents row by row, including header names.
- EQUATIONS: transcribe the mathematics in LaTeX, then state in one sentence what it expresses.
- PHOTOGRAPHS: name the main objects, setting, and anything textually legible in the scene.
- Be factual. Do not invent values, labels, or relationships that are not visible. If a value is illegible, say so.
- Plain text output, 3-12 sentences. No preamble, no markdown headers."""


@dataclass
class VisionDescription:
    """Result of describing one image."""
    success: bool
    text: str = ""
    model: str = ""
    error: str = ""
    duration_ms: float = 0.0
    image_kind: str = ""       # "chart" | "diagram" | "table" | "equation" | "photo" | "screenshot" | "other"


class VisionDescriber:
    """Describes document figures using a multimodal LLM via OpenRouter.

    Usage:
        describer = VisionDescriber(api_key="...", model="openai/gpt-4o-mini")
        desc = await describer.describe(image_bytes, fmt="png")
        if desc.success:
            ...  # desc.text is a factual description of the figure
    """

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_VISION_MODEL,
        *,
        max_dim: int = 1280,
        timeout_s: float = 60.0,
        max_tokens: int = 500,
        enabled: bool = True,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._max_dim = max_dim
        self._timeout_s = timeout_s
        self._max_tokens = max_tokens
        self.enabled = enabled and bool(api_key)

    # ------------------------------------------------------------------
    # Image preparation
    # ------------------------------------------------------------------

    def prepare_image(self, data: bytes, fmt: str = "png") -> tuple[bytes, str]:
        """Downscale and re-encode an image for the vision API.

        Returns (jpeg_bytes, mime_type). Falls back to the original
        bytes (as PNG) if Pillow is unavailable or decoding fails.
        """
        try:
            from PIL import Image

            img = Image.open(io.BytesIO(data))
            if img.mode not in ("RGB", "L"):
                img = img.convert("RGB")
            w, h = img.size
            longest = max(w, h)
            if longest > self._max_dim:
                scale = self._max_dim / longest
                img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85)
            return buf.getvalue(), "image/jpeg"
        except Exception as e:
            log.debug("image prep fallback: %s", e)
            return data, f"image/{fmt if fmt in ('png', 'jpeg', 'jpg') else 'png'}"

    # ------------------------------------------------------------------
    # Description
    # ------------------------------------------------------------------

    async def describe(self, data: bytes, fmt: str = "png", context: str = "") -> VisionDescription:
        """Describe one figure image. Never raises — returns success=False on error."""
        if not self.enabled:
            return VisionDescription(success=False, error="disabled", model=self._model)

        import time
        t0 = time.perf_counter()

        try:
            jpeg, mime = self.prepare_image(data, fmt)
            b64 = base64.b64encode(jpeg).decode("ascii")
            data_uri = f"data:{mime};base64,{b64}"

            prompt = VISION_PROMPT
            if context:
                prompt += f"\n\nContext: this figure appears in a document titled or near: {context[:300]}"

            body: dict[str, Any] = {
                "model": self._model,
                "max_tokens": self._max_tokens,
                "temperature": 0.1,
                "messages": [
                    {"role": "user", "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": data_uri}},
                    ]},
                ],
            }

            text, err = await self._call_openrouter(body)
            if err:
                return VisionDescription(
                    success=False, error=err, model=self._model,
                    duration_ms=(time.perf_counter() - t0) * 1000,
                )

            text = (text or "").strip()
            kind = self._classify(text)
            return VisionDescription(
                success=bool(text), text=text, model=self._model,
                image_kind=kind,
                duration_ms=(time.perf_counter() - t0) * 1000,
            )
        except Exception as e:
            log.warning("vision describe failed: %s", e)
            return VisionDescription(
                success=False, error=str(e)[:200], model=self._model,
                duration_ms=(time.perf_counter() - t0) * 1000,
            )

    async def _call_openrouter(self, body: dict[str, Any]) -> tuple[str, str]:
        """POST to OpenRouter chat/completions. Returns (text, error)."""
        import httpx

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/beshie",
            "X-Title": "Beshie",
        }
        try:
            async with httpx.AsyncClient(timeout=self._timeout_s) as client:
                resp = await client.post(OPENROUTER_CHAT_URL, json=body, headers=headers)
            if resp.status_code != 200:
                detail = resp.text[:300] if resp.text else ""
                # Sanitize: never log the request body (contains base64 image)
                return "", f"HTTP {resp.status_code}: {detail}"
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                return "", "no choices in response"
            msg = choices[0].get("message") or {}
            content = msg.get("content")
            if isinstance(content, list):
                # Some models return content as a list of parts
                content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
            return (content or "").strip(), ""
        except httpx.HTTPError as e:
            return "", f"network error: {type(e).__name__}"
        except Exception as e:
            return "", f"unexpected error: {type(e).__name__}: {str(e)[:150]}"

    @staticmethod
    def _classify(text: str) -> str:
        """Best-effort figure-type classification from the description."""
        t = text.lower()
        if re.search(r"\b(bar ?chart|line ?chart|pie ?chart|scatter|graph|histogram|area chart)\b", t):
            return "chart"
        if re.search(r"\b(diagram|flowchart|flow chart|architecture|sequence)\b", t):
            return "diagram"
        if re.search(r"\b(table|tabular|columns? and rows?)\b", t):
            return "table"
        if re.search(r"\b(equation|formula|latex|mathematical)\b", t):
            return "equation"
        if re.search(r"\b(photo|photograph|picture of|image shows)\b", t):
            return "photo"
        if re.search(r"\b(screenshot|screen capture|ui\b|interface)\b", t):
            return "screenshot"
        return "other"


def select_figure_candidates(
    images: list,
    ocr_results: list,
    *,
    max_images: int = 8,
    skip_ocr_covered: bool = True,
) -> list[int]:
    """Pick which extracted images deserve a vision-model description.

    Selection policy:
      * Skip images whose OCR already recovered >= OCR_TEXT_SKIP_THRESHOLD
        chars (dense text pages — OCR is sufficient).
      * Cap at max_images per document (cost control).
      * Order: page order, then reading position.

    Returns indices into `images`, in processing order.
    """
    candidates: list[tuple[int, int]] = []  # (sort_key, idx)
    for idx, (img, ocr) in enumerate(zip(images, ocr_results)):
        ocr_len = len(ocr.text.strip()) if (ocr and ocr.success) else 0
        if skip_ocr_covered and ocr_len >= OCR_TEXT_SKIP_THRESHOLD:
            continue
        candidates.append(((img.page or 0, idx), idx))

    candidates.sort(key=lambda c: c[0])
    return [idx for _, idx in candidates[:max_images]]


async def describe_figures(
    images: list,
    ocr_results: list,
    describer: VisionDescriber | None,
    *,
    context: str = "",
    max_images: int = 8,
    concurrency: int = 2,
    include_page_renders: bool = True,
) -> list[tuple[int, VisionDescription]]:
    """Describe the figures of a document (async).

    Sources, in priority order:
      1. Embedded images (charts/diagrams/photos inserted into the doc).
      2. Full-page renders — only when the document has no embedded
         images. Vector-drawn charts (common in generated PDFs) are
         invisible to embedded-image extraction but fully visible to a
         page render, so this is the reliable path for such documents.

    Returns (image_index, page, description) triples; image_index refers
    to the `images` list (embedded images) or -1 for a page render.
    `page` is the 1-based source page (0 = unknown) — for embedded
    images it is taken from the image itself, for page renders from the
    rendered page. Callers use it to build stable figure identifiers
    (e.g. "Fig. 2 of p.3") for citations.
    """
    import asyncio

    if describer is None or not describer.enabled:
        return []

    sem = asyncio.Semaphore(concurrency)

    if images:
        indices = select_figure_candidates(images, ocr_results, max_images=max_images)
        if not indices:
            return []

        async def _one(idx: int) -> tuple[int, int, VisionDescription]:
            img = images[idx]
            async with sem:
                desc = await describer.describe(img.data, img.format, context=context)
            return idx, img.page, desc

        return list(await asyncio.gather(*(_one(i) for i in indices)))

    # No embedded images: fall back to page renders (vector-drawn figures)
    if include_page_renders and context:
        try:
            page_data = _render_pages(context, max_images)
        except Exception as e:
            log.warning("page render failed for %s: %s", context, e)
            page_data = []
        if page_data:
            async def _render(page_no: int, data: bytes) -> tuple[int, int, VisionDescription]:
                async with sem:
                    desc = await describer.describe(data, "png", context=context)
                return -1, page_no, desc

            return list(await asyncio.gather(*(_render(p, d) for p, d in page_data)))

    return []


def figure_identifier(kind: str, page: int, ordinal: int) -> str:
    """Build a stable, human-readable identifier for a figure.

    Examples: "Fig. 2 of p.3", "Eq. 1 of p.7", "Tab. 1 of p.2".
    Used in chunk metadata and inline tags so citations can point at a
    specific visual aid, not just its page.
    """
    prefix = {
        "equation": "Eq.",
        "table": "Tab.",
        "chart": "Chart",
        "diagram": "Diagram",
        "photograph": "Photo",
        "screenshot": "Screenshot",
    }.get(kind, "Fig.")
    page_part = f" of p.{page}" if page > 0 else ""
    return f"{prefix} {ordinal}{page_part}"


def _render_pages(source: str, max_pages: int) -> list[tuple[int, bytes]]:
    """Render PDF pages to PNG images (for vision analysis of vector figures)."""
    from pathlib import Path

    import fitz

    path = Path(source)
    if not path.exists() or path.suffix.lower() != ".pdf":
        return []

    doc = fitz.open(str(path))
    try:
        out: list[tuple[int, bytes]] = []
        for page_no in range(min(max_pages, len(doc))):
            page = doc.load_page(page_no)
            pix = page.get_pixmap(dpi=110)
            out.append((page_no + 1, pix.tobytes("png")))
        return out
    finally:
        doc.close()
