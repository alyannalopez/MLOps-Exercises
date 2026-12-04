"""Embedding providers — local ONNX and deterministic hashing fallback.

Provides text-to-vector conversion for the RAG retrieval layer.

Design:
  * EmbeddingProvider ABC — swappable backends.
  * ONNXMiniLMProvider: all-MiniLM-L6-v2 via onnxruntime (384-dim).
    Runs locally, no API key needed.
  * HashingEmbeddingProvider: deterministic feature-hashing fallback.
    No model download required. Lower quality but functional.
  * Vectors are L2-normalized for cosine similarity.
"""
from __future__ import annotations

import hashlib
import logging
import struct
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

log = logging.getLogger("beshie.rag.embeddings")


class EmbeddingProvider(ABC):
    """Abstract embedding provider."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Embedding vector dimensionality."""

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[np.ndarray]:
        """Embed a batch of texts.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of numpy arrays, each shape (dimension,), L2-normalized.
        """

    async def embed_single(self, text: str) -> np.ndarray:
        """Embed a single text (convenience wrapper)."""
        results = await self.embed([text])
        return results[0]


# ---------------------------------------------------------------------------
# ONNX MiniLM (primary)
# ---------------------------------------------------------------------------

class ONNXMiniLMProvider(EmbeddingProvider):
    """Sentence embeddings via all-MiniLM-L6-v2 ONNX model.

    384-dimensional vectors, L2-normalized.
    Requires: onnxruntime (already in venv).
    Model is downloaded on first use (~90MB) and cached.
    """

    MODEL_URL = (
        "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/"
        "onnx/model.onnx"
    )
    MODEL_DIM = 384
    MAX_SEQ_LEN = 128  # Truncate for speed (full model supports 256)

    def __init__(self, model_path: str | None = None):
        self._model_path = model_path
        self._session = None
        self._tokenizer = None

    @property
    def dimension(self) -> int:
        return self.MODEL_DIM

    async def _ensure_loaded(self) -> None:
        if self._session is not None:
            return

        import asyncio
        loop = asyncio.get_event_loop()

        def _load():
            import onnxruntime as ort
            from transformers import AutoTokenizer

            # Load tokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(
                "sentence-transformers/all-MiniLM-L6-v2"
            )

            # Load ONNX model
            if self._model_path:
                self._session = ort.InferenceSession(self._model_path)
            else:
                # Try local cache first, then download
                import urllib.request
                import os
                cache_dir = os.path.expanduser("~/.cache/beshie/models")
                os.makedirs(cache_dir, exist_ok=True)
                local_path = os.path.join(cache_dir, "all-MiniLM-L6-v2.onnx")

                if not os.path.exists(local_path):
                    log.info("downloading MiniLM ONNX model (~90MB)...")
                    urllib.request.urlretrieve(self.MODEL_URL, local_path)
                    log.info("model downloaded to %s", local_path)

                self._session = ort.InferenceSession(local_path)

        await loop.run_in_executor(None, _load)
        log.info("ONNXMiniLM loaded (dim=%d)", self.MODEL_DIM)

    async def embed(self, texts: list[str]) -> list[np.ndarray]:
        if not texts:
            return []

        await self._ensure_loaded()

        import asyncio
        loop = asyncio.get_event_loop()

        def _encode():
            encodings = self._tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=self.MAX_SEQ_LEN,
                return_tensors="np",
            )
            inputs = {
                "input_ids": encodings["input_ids"].astype(np.int64),
                "attention_mask": encodings["attention_mask"].astype(np.int64),
                "token_type_ids": encodings.get(
                    "token_type_ids",
                    np.zeros_like(encodings["input_ids"]),
                ).astype(np.int64),
            }
            outputs = self._session.run(None, inputs)
            # Mean pooling (matches sentence-transformers config)
            hidden = outputs[0]  # (batch, seq_len, dim)
            mask = encodings["attention_mask"].astype(np.float32)  # (batch, seq_len)
            mask_expanded = mask[:, :, np.newaxis]  # (batch, seq_len, 1)
            summed = np.sum(hidden * mask_expanded, axis=1)  # (batch, dim)
            counts = np.sum(mask_expanded, axis=1)  # (batch, 1)
            counts = np.where(counts == 0, 1, counts)
            embeddings = summed / counts
            # L2 normalize
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1, norms)
            return embeddings / norms

        return await loop.run_in_executor(None, _encode)


# ---------------------------------------------------------------------------
# Hashing fallback (no model required)
# ---------------------------------------------------------------------------

class HashingEmbeddingProvider(EmbeddingProvider):
    """Deterministic feature-hashing embedding.

    No model download required. Produces lower-quality embeddings
    than neural models, but functional for basic keyword matching.
    Useful for: testing, development, environments without model access.

    Algorithm:
      1. Tokenize text (lowercase, split on non-alphanumeric).
      2. For each token, compute SHA-256 hash → bucket index + sign.
      3. Accumulate into fixed-size vector.
      4. L2-normalize.
    """

    def __init__(self, dimension: int = 384):
        self._dim = dimension

    @property
    def dimension(self) -> int:
        return self._dim

    async def embed(self, texts: list[str]) -> list[np.ndarray]:
        results: list[np.ndarray] = []
        for text in texts:
            vec = self._hash_embed(text)
            results.append(vec)
        return results

    def _hash_embed(self, text: str) -> np.ndarray:
        """Compute a deterministic hash-based embedding."""
        vec = np.zeros(self._dim, dtype=np.float32)

        # Tokenize
        tokens = text.lower().split()
        # Also add bigrams for some phrase sensitivity
        bigrams = [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
        all_features = tokens + bigrams

        for feat in all_features:
            h = hashlib.sha256(feat.encode("utf-8")).digest()
            # First 4 bytes → bucket index
            bucket = struct.unpack_from("I", h, 0)[0] % self._dim
            # Next 4 bytes → sign (+1 or -1)
            sign_byte = h[4]
            sign = 1.0 if sign_byte < 128 else -1.0
            vec[bucket] += sign

        # L2 normalize
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm

        return vec


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_embedding_provider(
    backend: str = "hashing",
    *,
    model_path: str | None = None,
    dimension: int = 384,
) -> EmbeddingProvider:
    """Create an embedding provider by name.

    Args:
        backend: "onnx" for MiniLM, "hashing" for fallback.
        model_path: Optional path to ONNX model file.
        dimension: Vector dimension (for hashing backend).

    Returns:
        Configured EmbeddingProvider instance.
    """
    if backend == "onnx":
        return ONNXMiniLMProvider(model_path=model_path)
    elif backend == "hashing":
        return HashingEmbeddingProvider(dimension=dimension)
    else:
        raise ValueError(f"Unknown embedding backend: {backend!r}")
