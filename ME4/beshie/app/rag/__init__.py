"""Beshie RAG — multimodal document intelligence.

M1-F: Provides the document ingestion, OCR, embedding, and retrieval
layers that enable Beshie to search and cite from uploaded documents.

Components:
  * chunker.py    — Structure-aware document chunking
  * store.py      — Vector store (in-memory + optional ChromaDB)
  * retriever.py  — Hybrid retrieval (BM25 + vector + RRF)
  * ingestion.py  — Document ingestion pipeline
  * ocr.py        — Image extraction + OCR
  * embeddings.py — Embedding provider (ONNX MiniLM / hashing fallback)

Design principles:
  * No external database required for development (in-memory store).
  * Graceful degradation when optional deps (tesseract, pymupdf) absent.
  * All progress reported via EventBus (IngestionProgressEvent).
  * Citations carry source, page, section for traceability.
"""
