#!/usr/bin/env python
"""Ground-truth extraction probe: what can the CURRENT ingestion code pull
out of each fixture? Run: .venv/bin/python scripts/probe_extraction.py
"""
import sys, io
sys.path.insert(0, ".")
from pathlib import Path
from app.rag.ingestion import (
    extract_text_pdf, extract_text_docx, extract_text_html,
    extract_text_markdown, extract_text_plain, detect_format,
)
from app.rag.ocr import process_document_images

DOCS = Path("tests/fixtures/docs")

def probe(name):
    p = DOCS / name
    content = p.read_bytes()
    fmt = detect_format(name)
    print(f"\n{'='*70}\n{name}  (format={fmt}, {len(content)} bytes)")
    try:
        if fmt == "pdf":
            text, pages = extract_text_pdf(content)
            print(f"  text chars: {len(text)}")
            print("  preview:", repr(text[:200]))
            imgs, ocr = process_document_images(p, name, True)
            print(f"  images extracted: {len(imgs)}, ocr successes: {sum(o.success for o in ocr)}")
            for i, o in zip(imgs, ocr):
                if o.success:
                    print(f"    OCR img{i} p{o.page}: {o.text[:150]!r}")
        elif fmt == "docx":
            text = extract_text_docx(content)
            print(f"  text chars: {len(text)}")
            print("  preview:", repr(text[:300]))
        elif fmt == "html":
            text = extract_text_html(content)
            print(f"  text chars: {len(text)}")
            print("  preview:", repr(text[:300]))
        elif fmt == "markdown":
            text = extract_text_markdown(content)
            print(f"  text chars: {len(text)}")
            print("  preview:", repr(text[:300]))
        elif fmt == "plain":
            text = extract_text_plain(content)
            print(f"  text chars: {len(text)}")
            print("  preview:", repr(text[:300]))
        else:
            print(f"  !! detect_format returned '{fmt}' -> ingest_file would REJECT this file")
    except Exception as e:
        print(f"  EXCEPTION: {type(e).__name__}: {e}")

for n in ["sales.csv", "budget.xlsx", "briefing.pptx", "report.docx",
          "report.pdf", "scanned.pdf", "inline_image.pdf", "memo.html", "notes.md"]:
    probe(n)
