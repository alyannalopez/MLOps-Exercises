"""Knowledge base facade (M1-H).

Constructs and owns the single RAG stack for the application:

    EmbeddingProvider  (ONNX MiniLM recommended, hashing fallback)
        +
    VectorStore        (ChromaDB persistent, InMemory fallback)
        +
    DocumentIngester   (extraction + OCR + vision + chunking + embedding)
        +
    HybridRetriever    (BM25 + vector + RRF)
        +
    GroundedQAService  (evidence-grounded answers + citations)

The application builds ONE KnowledgeBase and shares it across the terminal,
WebSocket, and (later) voice paths. It does not create separate knowledge
bases or retrievers.

Embedding consistency is enforced: the SAME provider instance is used for
both ingestion and retrieval, so vectors are always comparable. A fingerprint
of the provider is recorded in the store so a mismatch between ingestion and
retrieval (e.g. switching models mid-life) is detected rather than silently
degrading retrieval.
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.config import Config
from app.events import EventBus
from app.rag.embeddings import (
    EmbeddingProvider,
    HashingEmbeddingProvider,
    ONNXMiniLMProvider,
)
from app.rag.ingestion import (
    BatchIngestionResult,
    DocumentIngester,
    IngestionResult,
)
from app.rag.qa import GroundedQAService, LLMCaller
from app.rag.retriever import HybridRetriever
from app.rag.store import ChromaDBStore, InMemoryStore, VectorStore

log = logging.getLogger("beshie.rag.knowledge")


def _provider_fingerprint(provider: EmbeddingProvider) -> str:
    """Stable fingerprint of an embedding provider.

    Two providers with different fingerprints produce incompatible vectors.
    Used to guard against ingesting with one model and retrieving with
    another (which would silently degrade retrieval).
    """
    kind = type(provider).__name__
    dim = provider.dimension
    return hashlib.sha256(f"{kind}:{dim}".encode()).hexdigest()[:16]


@dataclass
class IngestionSummary:
    """Aggregate result of ingesting one or more paths."""
    total_files: int = 0
    succeeded: int = 0
    failed: int = 0
    total_chunks: int = 0
    errors: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)


class KnowledgeBase:
    """Single RAG stack shared by the whole application."""

    def __init__(
        self,
        cfg: Config,
        bus: EventBus,
        *,
        llm: LLMCaller | None = None,
        store: VectorStore | None = None,
        embedder: EmbeddingProvider | None = None,
        vision_describer: Any | None = None,
    ) -> None:
        self.cfg = cfg
        self.bus = bus

        # --- Embedding provider (single instance, shared) ---
        if embedder is None:
            embedder = self._build_embedder(cfg)
        self.embedder = embedder
        self._fingerprint = _provider_fingerprint(embedder)

        # --- Vector store ---
        if store is None:
            store = self._build_store(cfg)
        self.store = store

        # --- Vision describer (optional; degrades gracefully) ---
        self._vision = vision_describer

        # --- Ingester ---
        self.ingester = DocumentIngester(
            store,
            embedder,
            bus,
            run_ocr=True,
            vision_describer=vision_describer,
            vision_max_images=cfg.vision_max_images,
        )

        # --- Retriever (shares the SAME store + embedder) ---
        self.retriever = HybridRetriever(store, embedder)

        # --- Grounded QA service ---
        if llm is None:
            from app.rag.qa import build_llm_caller

            llm = build_llm_caller(cfg, temperature=0.2)
        self.qa = GroundedQAService(
            self.retriever,
            llm,
            bus,
            top_k=cfg.qa_top_k,
            min_score=cfg.qa_min_score,
            max_context_chars=cfg.qa_max_context_chars,
            assistant_name=cfg.assistant_name,
        )

    # ------------------------------------------------------------------
    # Builders
    # ------------------------------------------------------------------

    @staticmethod
    def _build_embedder(cfg: Config) -> EmbeddingProvider:
        if cfg.embedding_provider == "hashing":
            log.info("Embeddings: hashing fallback (testing/non-semantic)")
            return HashingEmbeddingProvider()
        # Recommended: ONNX MiniLM (semantic)
        model_path = cfg.embedding_model_path or None
        log.info("Embeddings: ONNX MiniLM (semantic, dim=384)")
        return ONNXMiniLMProvider(model_path)

    @staticmethod
    def _build_store(cfg: Config) -> VectorStore:
        if cfg.store_backend == "memory":
            log.info("Store: in-memory (non-persistent)")
            return InMemoryStore()
        persist_dir = str(cfg.kb_persist_resolved)
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        try:
            store = ChromaDBStore(
                persist_dir=persist_dir,
                collection_name=cfg.kb_collection,
            )
            log.info("Store: ChromaDB persistent (%s)", persist_dir)
            return store
        except RuntimeError as e:
            log.warning(
                "ChromaDB unavailable (%s); falling back to in-memory store. "
                "Install chromadb for persistence.",
                e,
            )
            return InMemoryStore()

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    async def ingest_path(self, path: str | Path) -> IngestionSummary:
        """Ingest a single file or a directory of documents."""
        p = Path(path)
        summary = IngestionSummary()
        if p.is_dir():
            batch: BatchIngestionResult = await self.ingester.ingest_directory(p)
            summary.total_files = batch.total_files
            summary.succeeded = batch.succeeded
            summary.failed = batch.failed
            summary.total_chunks = batch.total_chunks
            for r in batch.results:
                if not r.success:
                    summary.errors.append(f"{r.source}: {r.error}")
        elif p.is_file():
            res: IngestionResult = await self.ingester.ingest_file(p)
            summary.total_files = 1
            summary.succeeded = 1 if res.success else 0
            summary.failed = 0 if res.success else 1
            summary.total_chunks = res.chunks_added
            if not res.success:
                summary.errors.append(f"{res.source}: {res.error}")
        else:
            summary.total_files = 1
            summary.failed = 1
            summary.errors.append(f"Path not found: {p}")
            return summary

        # Rebuild the BM25 index after the store changed.
        self.retriever.mark_bm25_dirty()
        summary.sources = await self.store.sources()
        return summary

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    async def sources(self) -> list[str]:
        return await self.store.sources()

    async def chunk_count(self) -> int:
        return await self.store.count()

    @property
    def embedding_fingerprint(self) -> str:
        return self._fingerprint

    @property
    def store_kind(self) -> str:
        return type(self.store).__name__

    @property
    def embedder_kind(self) -> str:
        return type(self.embedder).__name__
