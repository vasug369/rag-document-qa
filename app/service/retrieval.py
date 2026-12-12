"""Hybrid retrieval over one tenant's chunks in PostgreSQL.

Dense candidates come from pgvector (cosine distance, HNSW index). Keyword
candidates come from BM25 over the same tenant's chunks. Both lists are fused
with the same weighted Reciprocal Rank Fusion and MMR as the local tool, so
the eval harness's conclusions carry over.

Every query runs in a tenant transaction, so RLS decides which rows exist. The
BM25 index is the one piece of tenant data held outside Postgres, which makes
its cache key the one place isolation could break in application code; it is
keyed by tenant id and rebuilt from RLS-filtered rows only.

BM25 is kept in process memory per tenant and rebuilt when the tenant's corpus
changes (detected by chunk count + highest chunk id, both cheap). That is fine
up to tens of thousands of chunks per tenant; past that, the keyword side
should move to a search engine or a persisted inverted index.
"""

from __future__ import annotations

import asyncio
import uuid
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
from psycopg_pool import AsyncConnectionPool

from ..retriever import RetrievedChunk, fuse_ranks, mmr_select, tokenize
from ..vectorstore import ChunkRecord
from .db import tenant_transaction
from .settings import ServiceSettings


def _as_array(value) -> np.ndarray:
    # pgvector-python returns a Vector object (or an ndarray in older releases).
    if hasattr(value, "to_numpy"):
        value = value.to_numpy()
    return np.asarray(value, dtype=np.float32)


@dataclass
class _Bm25Entry:
    version: tuple[int, int]
    ids: list[int]
    index: object | None


class TenantRetriever:
    def __init__(self, pool: AsyncConnectionPool, embedder, settings: ServiceSettings) -> None:
        self.pool = pool
        self.embedder = embedder
        self.settings = settings
        self._bm25: OrderedDict[str, _Bm25Entry] = OrderedDict()

    async def _bm25_for(self, conn, tenant_id: str) -> _Bm25Entry:
        cur = await conn.execute("SELECT count(*), coalesce(max(id), 0) FROM chunks")
        count, max_id = await cur.fetchone()
        version = (int(count), int(max_id))

        cached = self._bm25.get(tenant_id)
        if cached is not None and cached.version == version:
            self._bm25.move_to_end(tenant_id)
            return cached

        cur = await conn.execute("SELECT id, text FROM chunks ORDER BY id")
        rows = await cur.fetchall()
        ids = [r[0] for r in rows]
        corpus = [tokenize(r[1]) for r in rows]
        index = None
        if any(corpus):
            from rank_bm25 import BM25Okapi

            index = await asyncio.to_thread(BM25Okapi, corpus)
        entry = _Bm25Entry(version=version, ids=ids, index=index)
        self._bm25[tenant_id] = entry
        self._bm25.move_to_end(tenant_id)
        while len(self._bm25) > self.settings.bm25_cache_tenants:
            self._bm25.popitem(last=False)
        return entry

    @staticmethod
    def _keyword(entry: _Bm25Entry, query: str, k: int) -> list[tuple[int, float]]:
        tokens = tokenize(query)
        if entry.index is None or not tokens:
            return []
        scores = entry.index.get_scores(tokens)
        top = np.argsort(scores)[::-1][:k]
        return [(entry.ids[int(i)], float(scores[i])) for i in top if scores[i] > 0]

    async def retrieve(
        self, tenant_id: uuid.UUID | str, query: str, k: int | None = None
    ) -> list[RetrievedChunk]:
        tenant = str(tenant_id)
        k = k or self.settings.top_k
        fetch_k = max(self.settings.fetch_k, k)
        query_vector = await asyncio.to_thread(self.embedder.embed_query, query)

        async with tenant_transaction(self.pool, tenant) as conn:
            await conn.execute(
                "SELECT set_config('hnsw.ef_search', %s, true)",
                (str(max(self.settings.hnsw_ef_search, fetch_k)),),
            )
            cur = await conn.execute(
                "SELECT id, 1 - (embedding <=> %s) FROM chunks "
                "ORDER BY embedding <=> %s LIMIT %s",
                (query_vector, query_vector, fetch_k),
            )
            dense = [(row[0], float(row[1])) for row in await cur.fetchall()]

            keyword: list[tuple[int, float]] = []
            if self.settings.retrieval_mode == "hybrid":
                entry = await self._bm25_for(conn, tenant)
                keyword = self._keyword(entry, query, fetch_k)

            fused = fuse_ranks(dense, keyword, self.settings.dense_weight)
            if not fused:
                return []
            ordered = [cid for cid, _ in sorted(fused.items(), key=lambda kv: kv[1]["score"], reverse=True)]

            cur = await conn.execute(
                "SELECT c.id, c.text, c.page, c.embedding, d.filename "
                "FROM chunks c JOIN documents d ON d.id = c.document_id "
                "WHERE c.id = ANY(%s)",
                (ordered,),
            )
            rows = {row[0]: row for row in await cur.fetchall()}

        ordered = [cid for cid in ordered if cid in rows]
        if self.settings.use_mmr and len(ordered) > k:
            vectors = np.vstack([_as_array(rows[cid][3]) for cid in ordered])
            picked = mmr_select(query_vector, vectors, k, self.settings.mmr_lambda)
            ordered = [ordered[i] for i in picked]
        else:
            ordered = ordered[:k]

        return [
            RetrievedChunk(
                record=ChunkRecord(
                    chunk_id=str(cid),
                    text=rows[cid][1],
                    source=rows[cid][4],
                    page=rows[cid][2],
                ),
                score=fused[cid]["score"],
                dense_rank=fused[cid]["dense"],
                bm25_rank=fused[cid]["bm25"],
            )
            for cid in ordered
        ]
