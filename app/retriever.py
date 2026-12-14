"""Retrieval: dense vectors, BM25 keywords, rank fusion, MMR diversification.

Dense search alone reliably misses exact-token queries — error codes, function
names, product SKUs, anything where the literal string matters more than the
paraphrase. BM25 alone misses everything phrased differently from the document.
Running both and fusing the ranks is what closes each one's blind spot; the
eval harness in ``eval/`` measures the difference rather than assuming it.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import numpy as np

from .config import Settings
from .embeddings import Embedder
from .vectorstore import ChunkRecord, FaissStore

log = logging.getLogger(__name__)

# Standard RRF damping constant. Large enough that the top few ranks are not
# wildly dominant, small enough that deep ranks stop mattering.
RRF_K = 60

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def fuse_ranks(
    dense: list[tuple[int, float]],
    keyword: list[tuple[int, float]],
    dense_weight: float,
) -> dict[int, dict]:
    """Weighted Reciprocal Rank Fusion.

    Fusing on *rank* rather than raw score sidesteps the fact that cosine
    similarity and BM25 live on completely different, un-normalisable
    scales — a hand-tuned score blend silently re-tunes itself every time
    the corpus changes.

    ``dense`` and ``keyword`` are best-first lists of (key, score); the key is
    whatever identifies a chunk to the caller (a list position for the FAISS
    store, a row id for Postgres).
    """
    fused: dict[int, dict] = {}
    for rank, (key, _) in enumerate(dense):
        entry = fused.setdefault(key, {"score": 0.0, "dense": None, "bm25": None})
        entry["score"] += dense_weight / (RRF_K + rank + 1)
        entry["dense"] = rank
    for rank, (key, _) in enumerate(keyword):
        entry = fused.setdefault(key, {"score": 0.0, "dense": None, "bm25": None})
        entry["score"] += (1.0 - dense_weight) / (RRF_K + rank + 1)
        entry["bm25"] = rank
    return fused


def mmr_select(
    query_vector: np.ndarray, vectors: np.ndarray, k: int, lambda_: float
) -> list[int]:
    """Maximal Marginal Relevance: relevance minus redundancy.

    Returns indices into ``vectors``. Without it, a query whose answer is
    repeated across several documents burns the whole context window on
    near-duplicate chunks.
    """
    n = len(vectors)
    if n <= k:
        return list(range(n))
    relevance = vectors @ query_vector
    similarity = vectors @ vectors.T

    selected: list[int] = []
    remaining = list(range(n))
    while remaining and len(selected) < k:
        if not selected:
            best = max(remaining, key=lambda i: relevance[i])
        else:
            best = max(
                remaining,
                key=lambda i: lambda_ * relevance[i]
                - (1 - lambda_) * max(similarity[i][j] for j in selected),
            )
        selected.append(best)
        remaining.remove(best)
    return selected


@dataclass
class RetrievedChunk:
    record: ChunkRecord
    score: float
    dense_rank: int | None = None
    bm25_rank: int | None = None

    @property
    def source(self) -> str:
        return self.record.source

    def why(self) -> str:
        parts = []
        if self.dense_rank is not None:
            parts.append(f"dense#{self.dense_rank + 1}")
        if self.bm25_rank is not None:
            parts.append(f"bm25#{self.bm25_rank + 1}")
        return "+".join(parts) or "n/a"


class Retriever:
    def __init__(self, store: FaissStore, embedder: Embedder, settings: Settings) -> None:
        self.store = store
        self.embedder = embedder
        self.settings = settings
        self._position = {r.chunk_id: i for i, r in enumerate(store.records)}
        self._bm25 = None
        if settings.retrieval_mode == "hybrid" and len(store) > 0:
            self._bm25 = self._build_bm25()

    def _build_bm25(self):
        from rank_bm25 import BM25Okapi

        corpus = [tokenize(r.text) for r in self.store.records]
        if not any(corpus):
            return None
        return BM25Okapi(corpus)

    # --- individual retrievers ---------------------------------------

    def _dense(self, query: str, k: int) -> list[tuple[int, float]]:
        query_vector = self.embedder.embed_query(query)
        hits = self.store.search(query_vector, k)
        return [(self._position[rec.chunk_id], score) for rec, score in hits]

    def _keyword(self, query: str, k: int) -> list[tuple[int, float]]:
        if self._bm25 is None:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        top = np.argsort(scores)[::-1][:k]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0]

    # --- fusion + diversification ------------------------------------

    @staticmethod
    def _fuse(
        dense: list[tuple[int, float]],
        keyword: list[tuple[int, float]],
        dense_weight: float,
    ) -> dict[int, dict]:
        return fuse_ranks(dense, keyword, dense_weight)

    def _mmr(
        self, query_vector: np.ndarray, positions: list[int], k: int, lambda_: float
    ) -> list[int]:
        if len(positions) <= k:
            return positions
        vectors = self.store.vectors_for(positions)
        return [positions[i] for i in mmr_select(query_vector, vectors, k, lambda_)]

    # --- public API ---------------------------------------------------

    def retrieve(self, query: str, k: int | None = None) -> list[RetrievedChunk]:
        k = k or self.settings.top_k
        if len(self.store) == 0:
            return []

        fetch_k = max(self.settings.fetch_k, k)
        dense = self._dense(query, fetch_k)
        keyword = (
            self._keyword(query, fetch_k)
            if self.settings.retrieval_mode == "hybrid"
            else []
        )
        fused = self._fuse(dense, keyword, self.settings.dense_weight)
        if not fused:
            return []

        ordered = sorted(fused.items(), key=lambda kv: kv[1]["score"], reverse=True)
        candidates = [position for position, _ in ordered]

        if self.settings.use_mmr and len(candidates) > k:
            query_vector = self.embedder.embed_query(query)
            candidates = self._mmr(
                query_vector, candidates, k, self.settings.mmr_lambda
            )
        else:
            candidates = candidates[:k]

        return [
            RetrievedChunk(
                record=self.store.records[position],
                score=fused[position]["score"],
                dense_rank=fused[position]["dense"],
                bm25_rank=fused[position]["bm25"],
            )
            for position in candidates
        ]


def build_retriever(settings: Settings) -> Retriever:
    """Load the persisted index and wrap it in a retriever."""
    from .embeddings import get_embedder

    embedder = get_embedder(settings.embedding_model, settings.embedding_cache_dir)
    store = FaissStore.load_or_new(settings.index_dir, embedder.dimension)
    return Retriever(store, embedder, settings)
