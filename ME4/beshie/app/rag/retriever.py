"""Hybrid retriever — combines vector similarity with BM25 lexical search.

Uses Reciprocal Rank Fusion (RRF) to merge rankings from:
  1. Dense vector search (semantic similarity)
  2. Sparse BM25 search (exact keyword matching)

Design:
  * No external BM25 library required (built-in implementation).
  * RRF: score(d) = Σ 1/(k + rank_i(d)) where k=60 (standard).
  * Returns top-k results with combined scores and source metadata.
  * Supports metadata filtering (source, page range).
  * retrieve_with_context() formats results for LLM prompt injection.
"""
from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.rag.store import VectorStore, SearchResult

log = logging.getLogger("beshie.rag.retriever")


@dataclass
class RetrievalResult:
    """A single retrieval result with provenance."""
    text: str
    score: float
    source: str = ""
    page: int = 0
    section: str = ""
    chunk_id: str = ""
    vector_score: float = 0.0
    bm25_score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalResponse:
    """Full retrieval response for a query."""
    query: str
    results: list[RetrievalResult] = field(default_factory=list)
    total_candidates: int = 0
    retrieval_time_ms: float = 0.0

    def format_for_prompt(self, max_chars: int = 4000) -> str:
        """Format results as a context block for LLM injection.

        Includes source citations for each passage.
        """
        if not self.results:
            return "(no relevant documents found)"

        parts: list[str] = []
        total_chars = 0

        for i, r in enumerate(self.results, 1):
            citation = _build_citation(r.source, r.page, r.section,
                                       asset_id=r.metadata.get("asset_id", ""))
            entry = f"[{i}] {citation}\n{r.text}"
            if total_chars + len(entry) > max_chars:
                break
            parts.append(entry)
            total_chars += len(entry)

        return "\n\n".join(parts)


def _build_citation(source: str, page: int, section: str, asset_id: str = "") -> str:
    """Build a human-readable citation string.

    Includes the visual-aid identifier (e.g. "[Fig. 1 of p.2]") when the
    chunk contains a figure, table, or equation, so the citation points
    at the specific asset rather than just the page.
    """
    parts = []
    if source:
        parts.append(source)
    if page > 0:
        parts.append(f"p.{page}")
    if section:
        parts.append(f"§ {section}")
    if asset_id:
        parts.append(asset_id)
    return " — ".join(parts) if parts else "unknown source"


# ---------------------------------------------------------------------------
# BM25 (built-in, no external dependency)
# ---------------------------------------------------------------------------

class _BM25Index:
    """Minimal BM25 index for a collection of documents.

    Parameters (standard Okapi BM25):
      k1 = 1.5 (term frequency saturation)
      b  = 0.75 (length normalization)
    """

    K1 = 1.5
    B = 0.75

    def __init__(self) -> None:
        self._docs: list[list[str]] = []       # tokenized docs
        self._doc_lens: list[int] = []
        self._avg_dl: float = 0.0
        self._df: Counter[str] = Counter()     # document frequency
        self._tf: list[Counter[str]] = []      # term frequencies per doc
        self._n_docs: int = 0
        self._dirty: bool = False

    def index(self, documents: list[str]) -> None:
        """Build/rebuild the BM25 index from raw text documents."""
        self._docs = []
        self._doc_lens = []
        self._df = Counter()
        self._tf = []
        self._n_docs = len(documents)

        for doc in documents:
            tokens = _tokenize(doc)
            self._docs.append(tokens)
            self._doc_lens.append(len(tokens))
            tf = Counter(tokens)
            self._tf.append(tf)
            for term in tf:
                self._df[term] += 1

        total_len = sum(self._doc_lens)
        self._avg_dl = total_len / self._n_docs if self._n_docs else 0.0
        self._dirty = False

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        """Return (doc_index, score) pairs sorted by score descending."""
        if self._n_docs == 0:
            return []

        query_tokens = _tokenize(query)
        scores = np.zeros(self._n_docs, dtype=np.float32)

        for term in query_tokens:
            if term not in self._df:
                continue

            idf = math.log(
                (self._n_docs - self._df[term] + 0.5) /
                (self._df[term] + 0.5) + 1.0
            )

            for i in range(self._n_docs):
                tf = self._tf[i].get(term, 0)
                if tf == 0:
                    continue
                dl = self._doc_lens[i]
                denom = tf + self.K1 * (1 - self.B + self.B * dl / self._avg_dl)
                scores[i] += idf * tf * (self.K1 + 1) / denom

        # Get top-k indices
        if self._n_docs <= top_k:
            indices = list(range(self._n_docs))
        else:
            # Partial selection for efficiency
            top_indices = np.argpartition(scores, -top_k)[-top_k:]
            indices = top_indices.tolist()

        # Sort by score
        indexed = [(i, float(scores[i])) for i in indices if scores[i] > 0]
        indexed.sort(key=lambda x: x[1], reverse=True)

        return indexed[:top_k]


def _tokenize(text: str) -> list[str]:
    """Simple tokenizer: lowercase, split on non-alphanumeric, remove stopwords."""
    # Remove punctuation, lowercase
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = text.split()
    # Remove very short tokens (but keep numbers)
    tokens = [t for t in tokens if len(t) > 1 or t.isdigit()]
    return tokens


# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion
# ---------------------------------------------------------------------------

def reciprocal_rank_fusion(
    ranked_lists: list[list[int]],
    k: int = 60,
) -> list[tuple[int, float]]:
    """Merge multiple ranked lists using RRF.

    Args:
        ranked_lists: List of ranked document indices (best first).
        k: RRF constant (standard: 60).

    Returns:
        List of (doc_index, rrf_score) sorted by score descending.
    """
    scores: dict[int, float] = {}

    for ranked in ranked_lists:
        for rank, doc_idx in enumerate(ranked):
            if doc_idx not in scores:
                scores[doc_idx] = 0.0
            scores[doc_idx] += 1.0 / (k + rank + 1)

    # Sort by RRF score
    merged = list(scores.items())
    merged.sort(key=lambda x: x[1], reverse=True)
    return merged


# ---------------------------------------------------------------------------
# Hybrid Retriever
# ---------------------------------------------------------------------------

class HybridRetriever:
    """Combines vector search and BM25 for robust retrieval.

    Usage:
        store = InMemoryStore()
        embedder = HashingEmbeddingProvider()
        retriever = HybridRetriever(store, embedder)

        # After ingestion:
        results = await retriever.retrieve("What is the budget?", top_k=5)
    """

    def __init__(
        self,
        store: VectorStore,
        embedder: "EmbeddingProvider",
        *,
        rrf_k: int = 60,
        vector_weight: float = 0.6,
        bm25_weight: float = 0.4,
    ):
        self._store = store
        self._embedder = embedder
        self._rrf_k = rrf_k
        self._vector_weight = vector_weight
        self._bm25_weight = bm25_weight
        self._bm25 = _BM25Index()
        self._bm25_docs: list[str] = []
        self._bm25_dirty = True

    def mark_bm25_dirty(self) -> None:
        """Call after adding/removing documents to rebuild BM25 index."""
        self._bm25_dirty = True

    async def _ensure_bm25(self) -> None:
        """Rebuild BM25 index if dirty."""
        if not self._bm25_dirty:
            return
        # Pull all chunk texts through the store's stable-order accessor.
        # (Previously this read ``store._chunks``, which only InMemoryStore
        # exposes — so the BM25 index was silently empty for the persistent
        # ChromaDB store, degrading hybrid retrieval to vector-only.)
        self._bm25_docs = await self._store.all_texts()
        self._bm25.index(self._bm25_docs)
        self._bm25_dirty = False

    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
        *,
        source_filter: str | None = None,
        page_range: tuple[int, int] | None = None,
        min_score: float = 0.0,
    ) -> RetrievalResponse:
        """Execute hybrid retrieval.

        Args:
            query: Natural language query.
            top_k: Number of results to return.
            source_filter: Restrict to a specific source.
            page_range: Restrict to page range.
            min_score: Minimum combined score.

        Returns:
            RetrievalResponse with ranked results.
        """
        import time
        t0 = time.perf_counter()

        # 0. Ensure BM25 index is current
        await self._ensure_bm25()

        # 1. Vector search
        query_embedding = await self._embedder.embed_single(query)
        vector_results = await self._store.query(
            query_embedding,
            top_k=top_k * 3,  # Fetch more for fusion
            source_filter=source_filter,
            page_range=page_range,
            min_score=min_score,
        )

        # 2. BM25 search (if index available)
        # BM25 ranks over self._bm25_docs, which is a positional copy of
        # the store's chunk list — so BM25 index i == store chunk i.
        bm25_results: list[tuple[int, float]] = []
        if self._bm25._n_docs > 0:
            bm25_results = self._bm25.search(query, top_k=top_k * 3)

        # 3. Merge with RRF.
        # The vector store applies source/page filters, so the candidate
        # set is the union of vector hits and (filter-respecting) BM25
        # hits, keyed by chunk_id.
        store_chunks = list(getattr(self._store, "_chunks", []) or [])

        def _passes_filters(chunk) -> bool:
            if source_filter and getattr(chunk, "source", None) != source_filter:
                return False
            if page_range:
                lo, hi = page_range
                pg = getattr(chunk, "page", 0)
                if not (lo <= pg <= hi):
                    return False
            return True

        bm25_hits = [
            store_chunks[pos]
            for pos, _ in bm25_results
            if pos < len(store_chunks) and _passes_filters(store_chunks[pos])
        ]

        candidates: list[Any] = list(vector_results)
        vec_ids = {getattr(r, "chunk_id", "") for r in vector_results}
        for ch in bm25_hits:
            if getattr(ch, "chunk_id", "") not in vec_ids:
                candidates.append(ch)

        cand_ids = [getattr(c, "chunk_id", str(i)) for i, c in enumerate(candidates)]
        seen = set()
        cand_ids = [x for x in cand_ids if not (x in seen or seen.add(x))]
        id_to_pos = {cid: i for i, cid in enumerate(cand_ids)}
        vector_map = {r.chunk_id: r for r in vector_results}

        vector_list = [id_to_pos[r.chunk_id] for r in vector_results
                       if r.chunk_id in id_to_pos]
        bm25_list = [id_to_pos[getattr(ch, "chunk_id", "")]
                     for ch in bm25_hits
                     if getattr(ch, "chunk_id", "") in id_to_pos]

        if bm25_list:
            # Margin-gated fusion.
            #
            # Plain RRF gives lexical and semantic signals co-equal weight,
            # which lets shared generic tokens ("percent", "improves")
            # displace a clear semantic match. Instead we scale the BM25
            # contribution by the vector margin between the top two
            # candidates:
            #   * decisive semantic signal (large margin)  -> alpha ~ 0,
            #     the vector ranking stands;
            #   * ambiguous semantic signal (small margin) -> alpha ~ 1,
            #     full RRF lets lexical agreement break the tie.
            # BM25-only candidates (below the vector top_k*3 cutoff) are
            # appended so exact-keyword recall is never lost.
            if len(vector_list) >= 2:
                s_top = vector_map[cand_ids[vector_list[0]]].score
                s_2nd = vector_map[cand_ids[vector_list[1]]].score
                margin = max(0.0, s_top - s_2nd)
            else:
                margin = 0.0
            alpha = max(0.0, 1.0 - margin / 0.25)  # 0.25 = full-suppression scale

            base = {p: 1.0 / (self._rrf_k + p + 1) for p in vector_list}
            for p in bm25_list:
                if p not in base:
                    base[p] = 0.0
            fused_scores: dict[int, float] = {}
            for p, vscore in base.items():
                fused_scores[p] = vscore
            for rank, p in enumerate(bm25_list):
                fused_scores[p] = fused_scores.get(p, 0.0) + \
                    alpha * (1.0 / (self._rrf_k + rank + 1))
            fused = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
        else:
            # Vector-only: rank by vector score (already sorted)
            fused = [(i, 1.0 / (self._rrf_k + i + 1))
                     for i in range(len(vector_results))]

        # 4. Build results
        results: list[RetrievalResult] = []

        for fused_pos, rrf_score in fused[:top_k]:
            chunk_id = cand_ids[fused_pos] if fused_pos < len(cand_ids) else ""

            # Prefer vector result metadata (richer)
            if chunk_id in vector_map:
                vr = vector_map[chunk_id]
                results.append(RetrievalResult(
                    text=vr.text,
                    score=rrf_score * self._vector_weight + vr.score * self._bm25_weight,
                    source=vr.source,
                    page=vr.page,
                    section=vr.section,
                    chunk_id=vr.chunk_id,
                    vector_score=vr.score,
                    metadata=vr.metadata,
                ))
            else:
                # BM25-only hit (rare: chunk below vector top_k*3 cutoff)
                sc = candidates[fused_pos] if fused_pos < len(candidates) else None
                if sc is None:
                    continue
                results.append(RetrievalResult(
                    text=sc.text,
                    score=rrf_score * self._bm25_weight,
                    source=sc.source,
                    page=getattr(sc, "page", 0),
                    section=getattr(sc, "section", ""),
                    chunk_id=chunk_id,
                    metadata=getattr(sc, "metadata", {}),
                ))

        elapsed_ms = (time.perf_counter() - t0) * 1000

        return RetrievalResponse(
            query=query,
            results=results,
            total_candidates=len(vector_results),
            retrieval_time_ms=elapsed_ms,
        )

    async def retrieve_with_context(
        self,
        query: str,
        top_k: int = 5,
        *,
        max_context_chars: int = 4000,
        source_filter: str | None = None,
    ) -> tuple[RetrievalResponse, str]:
        """Retrieve and format context for LLM prompt injection.

        Returns:
            (response, formatted_context_string)
        """
        response = await self.retrieve(
            query,
            top_k=top_k,
            source_filter=source_filter,
        )
        context = response.format_for_prompt(max_chars=max_context_chars)
        return response, context
