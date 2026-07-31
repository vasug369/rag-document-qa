"""Embedding backend.

Defaults to FastEmbed, which runs the model through ONNX Runtime on CPU. That
keeps the install ~200 MB instead of the ~2.5 GB a torch/sentence-transformers
stack needs, and it runs fully offline once the model is cached.

BGE-style models are asymmetric: passages and queries are encoded with
different prefixes. ``embed_query`` and ``embed_documents`` are therefore not
interchangeable, and using the wrong one costs real retrieval accuracy.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


class Embedder:
    """Thin wrapper over FastEmbed returning L2-normalised float32 vectors.

    Normalising here means the FAISS inner-product index computes cosine
    similarity, so scores are directly comparable across queries.
    """

    def __init__(self, model_name: str, cache_dir: Path) -> None:
        from fastembed import TextEmbedding

        cache_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name
        log.info("loading embedding model %s", model_name)
        self._model = TextEmbedding(model_name=model_name, cache_dir=str(cache_dir))
        self.dimension = int(self._model.get_embedding_size(model_name))

    @staticmethod
    def _normalise(vectors: np.ndarray) -> np.ndarray:
        vectors = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        # Guard against a zero vector (empty/degenerate text) producing NaNs.
        norms[norms == 0] = 1.0
        return vectors / norms

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        vectors = np.vstack(list(self._model.passage_embed(texts)))
        return self._normalise(vectors)

    def embed_query(self, text: str) -> np.ndarray:
        vector = np.vstack(list(self._model.query_embed([text])))
        return self._normalise(vector)[0]


_cached: Embedder | None = None


def get_embedder(model_name: str, cache_dir: Path) -> Embedder:
    """Process-wide singleton — loading the ONNX session takes a second or two."""
    global _cached
    if _cached is None or _cached.model_name != model_name:
        _cached = Embedder(model_name, cache_dir)
    return _cached
