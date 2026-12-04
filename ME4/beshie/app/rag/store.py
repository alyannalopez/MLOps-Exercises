"""Vector store — in-memory and optional ChromaDB backends.

Stores chunk embeddings and supports similarity search with
metadata filtering.

Design:
  * InMemoryStore: numpy cosine similarity, O(n) scan.
    Suitable for < 100k chunks (development, testing, small KBs).
  * ChromaDBStore: persistent, scalable (optional dependency).
  * Both implement the same VectorStore ABC.
  * Metadata filtering: by source, page range, section.
"""
from __future__ import annotations

import logging
import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

log = logging.getLogger("beshie.rag.store")


@dataclass
class StoredChunk:
    """A chunk with its embedding and metadata."""
    chunk_id: str
    text: str
    embedding: np.ndarray
    source: str = ""
    page: int = 0
    section: str = ""
    char_offset: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchResult:
    """A single retrieval result."""
    chunk_id: str
    text: str
    score: float
    source: str = ""
    page: int = 0
    section: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class VectorStore(ABC):
    """Abstract vector store interface."""

    @abstractmethod
    async def add(self, chunks: list[StoredChunk]) -> int:
        """Add chunks to the store. Returns count added."""

    @abstractmethod
    async def query(
        self,
        embedding: np.ndarray,
        top_k: int = 5,
        *,
        source_filter: str | None = None,
        page_range: tuple[int, int] | None = None,
        min_score: float = 0.0,
    ) -> list[SearchResult]:
        """Find top-k most similar chunks.

        Args:
            embedding: Query embedding (normalized).
            top_k: Maximum results to return.
            source_filter: Only return chunks from this source.
            page_range: (min_page, max_page) inclusive filter.
            min_score: Minimum similarity score (0.0-1.0).

        Returns:
            List of SearchResult, sorted by score descending.
        """

    @abstractmethod
    async def delete(self, source: str) -> int:
        """Remove all chunks from a source. Returns count removed."""

    @abstractmethod
    async def count(self) -> int:
        """Total number of stored chunks."""

    @abstractmethod
    async def sources(self) -> list[str]:
        """List of unique source identifiers."""

    @abstractmethod
    async def all_texts(self) -> list[str]:
        """All stored chunk texts in a STABLE order.

        Used to rebuild the BM25 index. The order must be consistent
        between calls (so BM25 doc i maps to the same chunk each time)
        and must match the order implied by ``query`` result positions.
        """


# ---------------------------------------------------------------------------
# In-memory implementation
# ---------------------------------------------------------------------------

class InMemoryStore(VectorStore):
    """In-memory vector store using numpy cosine similarity.

    Thread-safe via asyncio (single event loop).
    O(n) scan per query — fine for < 100k chunks.
    """

    def __init__(self) -> None:
        self._chunks: list[StoredChunk] = []
        self._matrix: np.ndarray | None = None  # (n, dim) normalized
        self._dirty = False

    def _ensure_matrix(self) -> None:
        """Rebuild the embedding matrix if dirty."""
        if self._dirty or self._matrix is None:
            if self._chunks:
                self._matrix = np.array([c.embedding for c in self._chunks])
            else:
                self._matrix = np.empty((0, 0))
            self._dirty = False

    async def add(self, chunks: list[StoredChunk]) -> int:
        if not chunks:
            return 0
        self._chunks.extend(chunks)
        self._dirty = True
        log.debug("added %d chunks (total: %d)", len(chunks), len(self._chunks))
        return len(chunks)

    async def query(
        self,
        embedding: np.ndarray,
        top_k: int = 5,
        *,
        source_filter: str | None = None,
        page_range: tuple[int, int] | None = None,
        min_score: float = 0.0,
    ) -> list[SearchResult]:
        if not self._chunks:
            return []

        self._ensure_matrix()
        if self._matrix is None or self._matrix.shape[0] == 0:
            return []

        # Normalize query embedding
        q = embedding / (np.linalg.norm(embedding) + 1e-10)

        # Compute cosine similarities
        scores = self._matrix @ q  # (n,)

        # Build candidate indices with filters
        candidates: list[tuple[int, float]] = []
        for i, sc in enumerate(scores):
            chunk = self._chunks[i]
            if sc < min_score:
                continue
            if source_filter and chunk.source != source_filter:
                continue
            if page_range:
                lo, hi = page_range
                if chunk.page and (chunk.page < lo or chunk.page > hi):
                    continue
            candidates.append((i, float(sc)))

        # Sort by score descending
        candidates.sort(key=lambda x: x[1], reverse=True)

        results = []
        for idx, sc in candidates[:top_k]:
            chunk = self._chunks[idx]
            results.append(SearchResult(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                score=sc,
                source=chunk.source,
                page=chunk.page,
                section=chunk.section,
                metadata=chunk.metadata,
            ))

        return results

    async def delete(self, source: str) -> int:
        before = len(self._chunks)
        self._chunks = [c for c in self._chunks if c.source != source]
        removed = before - len(self._chunks)
        if removed:
            self._dirty = True
            log.info("deleted %d chunks from '%s'", removed, source)
        return removed

    async def count(self) -> int:
        return len(self._chunks)

    async def sources(self) -> list[str]:
        return list({c.source for c in self._chunks if c.source})

    async def all_texts(self) -> list[str]:
        return [c.text for c in self._chunks]


# ---------------------------------------------------------------------------
# ChromaDB implementation (optional)
# ---------------------------------------------------------------------------

class ChromaDBStore(VectorStore):
    """Persistent vector store using ChromaDB.

    Requires: pip install chromadb
    Falls back gracefully if chromadb is not installed.
    """

    def __init__(self, persist_dir: str = "./chroma_db", collection_name: str = "beshie_kb"):
        try:
            import chromadb
        except ImportError:
            raise RuntimeError(
                "chromadb is not installed. Run: pip install chromadb"
            )
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    async def add(self, chunks: list[StoredChunk]) -> int:
        if not chunks:
            return 0
        ids = [c.chunk_id for c in chunks]
        embeddings = [c.embedding.tolist() for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [
            {
                "source": c.source,
                "page": c.page,
                "section": c.section,
                "char_offset": c.char_offset,
                **{k: str(v) for k, v in c.metadata.items()},
            }
            for c in chunks
        ]
        self._collection.add(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)
        return len(chunks)

    async def query(
        self,
        embedding: np.ndarray,
        top_k: int = 5,
        *,
        source_filter: str | None = None,
        page_range: tuple[int, int] | None = None,
        min_score: float = 0.0,
    ) -> list[SearchResult]:
        where = None
        if source_filter:
            where = {"source": source_filter}

        result = self._collection.query(
            query_embeddings=[embedding.tolist()],
            n_results=top_k,
            where=where,
        )

        results: list[SearchResult] = []
        if result["ids"] and result["ids"][0]:
            for i, cid in enumerate(result["ids"][0]):
                dist = result["distances"][0][i]
                # ChromaDB cosine distance: 0 = identical, 2 = opposite
                score = 1.0 - dist / 2.0
                if score < min_score:
                    continue
                meta = result["metadatas"][0][i]
                results.append(SearchResult(
                    chunk_id=cid,
                    text=result["documents"][0][i],
                    score=score,
                    source=meta.get("source", ""),
                    page=int(meta.get("page", 0)),
                    section=meta.get("section", ""),
                    metadata={k: v for k, v in meta.items() if k not in ("source", "page", "section")},
                ))
        return results

    async def delete(self, source: str) -> int:
        self._collection.delete(where={"source": source})
        return 0  # ChromaDB doesn't return count

    async def count(self) -> int:
        return self._collection.count()

    async def sources(self) -> list[str]:
        # ChromaDB doesn't have a native "distinct" — approximate
        all_data = self._collection.get(include=["metadatas"])
        return list({m.get("source", "") for m in all_data["metadatas"] if m.get("source")})

    async def all_texts(self) -> list[str]:
        # Stable order: sort by chunk id so the BM25 doc position is
        # deterministic across rebuilds (ChromaDB's native order is not).
        all_data = self._collection.get(include=["documents"])
        ids = all_data["ids"]
        docs = all_data["documents"]
        pairs = sorted(zip(ids, docs), key=lambda p: p[0])
        return [d for _, d in pairs]
