"""Shared fixtures.

The unit tests deliberately avoid loading the real embedding model: they run in
milliseconds against a deterministic fake, so the retrieval logic is tested
without a 130 MB download or ONNX startup cost. The one test that exercises the
real model is marked ``slow``.
"""

from __future__ import annotations

import numpy as np
import pytest

from app.config import Settings
from app.vectorstore import ChunkRecord, FaissStore


class FakeEmbedder:
    """Hash-based deterministic embedder with a stable, testable geometry."""

    dimension = 8
    model_name = "fake"

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dimension, dtype=np.float32)
        for token in text.lower().split():
            vector[hash(token) % self.dimension] += 1.0
        if not vector.any():
            vector[0] = 1.0
        return vector / np.linalg.norm(vector)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return np.vstack([self._vector(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._vector(text)


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        docs_dir=tmp_path / "data",
        storage_dir=tmp_path / "storage",
        chunk_size=200,
        chunk_overlap=40,
        top_k=3,
        fetch_k=10,
    )


@pytest.fixture
def records() -> list[ChunkRecord]:
    return [
        ChunkRecord(
            chunk_id="a::1::0",
            text="canary deployments soak for two hours before production",
            source="handbook.md",
            page=1,
        ),
        ChunkRecord(
            chunk_id="b::2::0",
            text="error code order_not_cancellable means the order already shipped",
            source="api.md",
            page=2,
        ),
        ChunkRecord(
            chunk_id="c::1::0",
            text="application logs are retained for ninety days",
            source="policy.md",
            page=1,
        ),
    ]


@pytest.fixture
def store(embedder, records) -> FaissStore:
    store = FaissStore(embedder.dimension)
    store.add(records, embedder.embed_documents([r.text for r in records]))
    return store
