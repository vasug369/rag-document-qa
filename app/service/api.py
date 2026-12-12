"""Multi-tenant HTTP API.

Run with ``uvicorn app.service.api:app``. Every ``/v1`` route authenticates a
per-tenant API key, applies that tenant's rate limit, and does all data access
inside a tenant transaction, so Row-Level Security decides what the request
can see. A document id from another tenant is indistinguishable from one that
does not exist (404), which is the behaviour you want: no existence oracle.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from fastapi import Depends, FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.responses import StreamingResponse
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, Field
from starlette.concurrency import iterate_in_threadpool

from .. import generation
from ..generation import InsufficientCredits, MissingAPIKey
from ..loaders import SUPPORTED_SUFFIXES
from ..retriever import RetrievedChunk
from .db import create_pool, resolve_key, tenant_transaction
from .keys import hash_key, looks_like_key
from .queue import IngestJob
from .ratelimit import RateLimiter
from .retrieval import TenantRetriever
from .settings import ServiceSettings, get_service_settings

log = logging.getLogger(__name__)


class JobPublisher(Protocol):
    async def publish(self, job: IngestJob) -> None: ...


@dataclass
class ServiceState:
    settings: ServiceSettings
    pool: AsyncConnectionPool
    limiter: RateLimiter | None
    publisher: JobPublisher
    retriever: TenantRetriever
    closers: list = field(default_factory=list)


@dataclass(frozen=True)
class Tenant:
    id: uuid.UUID
    rate_limit_per_min: int


# --- schemas ---------------------------------------------------------


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    k: int | None = Field(None, ge=1, le=20)
    history: list[dict] = Field(default_factory=list, max_length=20)


class SourceOut(BaseModel):
    number: int
    document: str
    page: int | None
    score: float
    matched: str
    excerpt: str


def _sources(chunks: list[RetrievedChunk]) -> list[dict]:
    return [
        SourceOut(
            number=n,
            document=c.record.source,
            page=c.record.page,
            score=round(c.score, 5),
            matched=c.why(),
            excerpt=c.record.text[:400],
        ).model_dump()
        for n, c in enumerate(chunks, start=1)
    ]


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


# --- dependencies ----------------------------------------------------


def _state(request: Request) -> ServiceState:
    return request.app.state.svc


async def authenticate(request: Request, response: Response) -> Tenant:
    key = request.headers.get("x-api-key", "")
    auth = request.headers.get("authorization", "")
    if not key and auth.lower().startswith("bearer "):
        key = auth[7:].strip()
    if not key or not looks_like_key(key):
        raise HTTPException(status_code=401, detail="missing or malformed API key")

    state = _state(request)
    resolved = await resolve_key(state.pool, hash_key(key))
    if resolved is None:
        raise HTTPException(status_code=401, detail="invalid or revoked API key")
    tenant = Tenant(id=resolved[0], rate_limit_per_min=resolved[1])

    if state.limiter is not None:
        try:
            decision = await state.limiter.hit(str(tenant.id), tenant.rate_limit_per_min)
        except Exception:  # noqa: BLE001
            # Fail open: a Redis outage should degrade limiting, not take the
            # whole API down with it.
            log.warning("rate limiter unavailable; allowing request", exc_info=True)
        else:
            response.headers["X-RateLimit-Limit"] = str(tenant.rate_limit_per_min)
            response.headers["X-RateLimit-Remaining"] = str(decision.remaining)
            if not decision.allowed:
                raise HTTPException(
                    status_code=429,
                    detail="rate limit exceeded",
                    headers={"Retry-After": str(max(1, decision.retry_after_s))},
                )
    request.state.tenant = tenant
    return tenant


# --- app factory -----------------------------------------------------


async def connect(settings: ServiceSettings) -> ServiceState:
    import aio_pika
    from redis.asyncio import Redis

    from ..embeddings import get_embedder
    from .queue import RabbitPublisher, declare_topology

    pool = create_pool(settings)
    await pool.open(wait=True)
    redis = Redis.from_url(settings.redis_url)
    connection = await aio_pika.connect_robust(settings.rabbitmq_url)
    channel = await connection.channel()
    exchange = await declare_topology(channel, settings)
    # Load the ONNX model at startup, not on the first request: the first
    # question should not pay a two-second cold start in its time-to-first-token.
    embedder = await asyncio.to_thread(
        get_embedder, settings.embedding_model, settings.embedding_cache_dir
    )
    return ServiceState(
        settings=settings,
        pool=pool,
        limiter=RateLimiter(redis, settings.rate_limit_burst_seconds),
        publisher=RabbitPublisher(exchange),
        retriever=TenantRetriever(pool, embedder, settings),
        closers=[connection.close, redis.aclose, pool.close],
    )


def create_app(state: ServiceState | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if state is not None:
            app.state.svc = state
            yield
            return
        app.state.svc = await connect(get_service_settings())
        try:
            yield
        finally:
            for close in app.state.svc.closers:
                await close()

    app = FastAPI(
        title="Multi-Tenant Document Q&A",
        description="RAG over each tenant's own documents, isolated by Row-Level Security.",
        version="2.0.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    @app.get("/ready")
    async def ready(request: Request) -> dict:
        svc = _state(request)
        async with svc.pool.connection() as conn:
            await conn.execute("SELECT 1")
        return {"status": "ready"}

    # --- documents ---------------------------------------------------

    @app.post("/v1/documents", status_code=202)
    async def upload(request: Request, files: list[UploadFile], tenant: Tenant = Depends(authenticate)) -> dict:
        svc = _state(request)
        accepted, rejected, jobs = [], [], []
        for f in files:
            name = Path(f.filename or "").name
            if not name or Path(name).suffix.lower() not in SUPPORTED_SUFFIXES:
                rejected.append({"filename": f.filename, "reason": "unsupported type"})
                continue
            content = await f.read(svc.settings.max_upload_bytes + 1)
            if len(content) > svc.settings.max_upload_bytes:
                rejected.append({"filename": name, "reason": "too large"})
                continue
            digest = hashlib.sha256(content).hexdigest()

            async with tenant_transaction(svc.pool, tenant.id) as conn:
                cur = await conn.execute(
                    "INSERT INTO documents (filename, content_hash) VALUES (%s, %s) "
                    "ON CONFLICT (tenant_id, content_hash) DO NOTHING RETURNING id",
                    (name, digest),
                )
                row = await cur.fetchone()
                if row is not None:
                    doc_id = row[0]
                    await conn.execute(
                        "INSERT INTO document_blobs (document_id, content) VALUES (%s, %s)",
                        (doc_id, content),
                    )
                    accepted.append({"id": str(doc_id), "filename": name, "status": "queued", "duplicate": False})
                    jobs.append(IngestJob(str(tenant.id), str(doc_id), digest))
                else:
                    cur = await conn.execute(
                        "SELECT id, filename, status FROM documents WHERE content_hash = %s", (digest,)
                    )
                    existing = await cur.fetchone()
                    accepted.append({"id": str(existing[0]), "filename": existing[1],
                                     "status": existing[2], "duplicate": True})

        # Publish after commit, so a worker never receives a job for a row it
        # cannot see yet. If publishing fails the document stays "queued" and
        # POST /v1/documents/{id}/reprocess re-sends it.
        for job in jobs:
            await svc.publisher.publish(job)

        if not accepted:
            raise HTTPException(status_code=400, detail={"rejected": rejected,
                                                         "allowed": sorted(SUPPORTED_SUFFIXES)})
        return {"documents": accepted, "rejected": rejected}

    @app.get("/v1/documents")
    async def list_documents(request: Request, tenant: Tenant = Depends(authenticate)) -> dict:
        async with tenant_transaction(_state(request).pool, tenant.id) as conn:
            cur = await conn.execute(
                "SELECT id, filename, status, chunk_count, attempts, error, created_at, updated_at "
                "FROM documents ORDER BY created_at DESC LIMIT 500"
            )
            rows = await cur.fetchall()
        return {"documents": [_doc(r) for r in rows]}

    async def _get_doc(request: Request, tenant: Tenant, doc_id: uuid.UUID):
        async with tenant_transaction(_state(request).pool, tenant.id) as conn:
            cur = await conn.execute(
                "SELECT id, filename, status, chunk_count, attempts, error, created_at, updated_at, "
                "content_hash FROM documents WHERE id = %s",
                (doc_id,),
            )
            row = await cur.fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="document not found")
        return row

    @app.get("/v1/documents/{doc_id}")
    async def get_document(doc_id: uuid.UUID, request: Request, tenant: Tenant = Depends(authenticate)) -> dict:
        return _doc(await _get_doc(request, tenant, doc_id))

    @app.post("/v1/documents/{doc_id}/reprocess", status_code=202)
    async def reprocess(doc_id: uuid.UUID, request: Request, tenant: Tenant = Depends(authenticate)) -> dict:
        row = await _get_doc(request, tenant, doc_id)
        if row[2] == "ready":
            return {"id": str(doc_id), "status": "ready", "requeued": False}
        async with tenant_transaction(_state(request).pool, tenant.id) as conn:
            await conn.execute(
                "UPDATE documents SET status = 'queued', attempts = 0, error = NULL, "
                "updated_at = now() WHERE id = %s",
                (doc_id,),
            )
        await _state(request).publisher.publish(IngestJob(str(tenant.id), str(doc_id), row[8]))
        return {"id": str(doc_id), "status": "queued", "requeued": True}

    @app.delete("/v1/documents/{doc_id}", status_code=204)
    async def delete_document(doc_id: uuid.UUID, request: Request, tenant: Tenant = Depends(authenticate)) -> Response:
        async with tenant_transaction(_state(request).pool, tenant.id) as conn:
            cur = await conn.execute("DELETE FROM documents WHERE id = %s", (doc_id,))
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="document not found")
        return Response(status_code=204)

    # --- retrieval + answers -----------------------------------------

    async def _retrieve(request: Request, tenant: Tenant, body: AskRequest) -> list[RetrievedChunk]:
        chunks = await _state(request).retriever.retrieve(tenant.id, body.question, body.k)
        if not chunks:
            raise HTTPException(status_code=409, detail="no indexed documents for this tenant yet")
        return chunks

    @app.post("/v1/search")
    async def search(body: AskRequest, request: Request, tenant: Tenant = Depends(authenticate)) -> dict:
        """Retrieval only — no LLM call, no token spend."""
        return {"results": _sources(await _retrieve(request, tenant, body))}

    @app.post("/v1/ask")
    async def ask(body: AskRequest, request: Request, tenant: Tenant = Depends(authenticate)) -> dict:
        chunks = await _retrieve(request, tenant, body)
        try:
            answer = await asyncio.to_thread(
                generation.generate_answer, body.question, chunks, _state(request).settings, body.history
            )
        except (MissingAPIKey, InsufficientCredits) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {
            "answer": answer.text,
            "sources": _sources(answer.chunks),
            "cited": [c.number for c in answer.citations],
            "model": answer.model,
            "refused": answer.refused,
            "usage": {"input_tokens": answer.input_tokens, "output_tokens": answer.output_tokens},
        }

    @app.post("/v1/ask/stream")
    async def ask_stream(body: AskRequest, request: Request, tenant: Tenant = Depends(authenticate)) -> StreamingResponse:
        """SSE: ``sources``, then ``token``s, then ``done`` carrying ttft_ms.

        ttft_ms is measured server-side from request arrival to the first
        token leaving, so a load test can read it from the stream instead of
        approximating it with time-to-first-byte (which here is the sources
        event, i.e. retrieval latency only).
        """
        started = request.state.started_at
        svc = _state(request)
        if not svc.settings.gemini_api_key:
            raise HTTPException(status_code=503, detail=generation.CREDENTIAL_HELP)
        chunks = await _retrieve(request, tenant, body)
        retrieval_ms = (time.perf_counter() - started) * 1000

        async def events() -> AsyncIterator[str]:
            yield _sse("sources", {"sources": _sources(chunks), "retrieval_ms": round(retrieval_ms, 1)})
            ttft_ms = None
            try:
                deltas = generation.stream_answer(body.question, chunks, svc.settings, body.history)
                async for delta in iterate_in_threadpool(deltas):
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - started) * 1000
                    yield _sse("token", {"text": delta})
            except Exception as exc:  # noqa: BLE001 — surface mid-stream failures
                log.exception("stream failed")
                yield _sse("error", {"detail": str(exc)})
            if ttft_ms is not None:
                log.info("tenant=%s ttft_ms=%.1f retrieval_ms=%.1f", tenant.id, ttft_ms, retrieval_ms)
            yield _sse("done", {"ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None})

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "Server-Timing": f"retrieval;dur={retrieval_ms:.1f}",
            },
        )

    @app.middleware("http")
    async def _timing(request: Request, call_next):
        request.state.started_at = time.perf_counter()
        return await call_next(request)

    return app


def _doc(row) -> dict:
    return {
        "id": str(row[0]),
        "filename": row[1],
        "status": row[2],
        "chunks": row[3],
        "attempts": row[4],
        "error": row[5],
        "created_at": row[6].isoformat(),
        "updated_at": row[7].isoformat(),
    }


app = create_app()
