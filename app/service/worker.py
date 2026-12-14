"""Ingestion worker: consume jobs, chunk + embed, write chunks exactly once.

Run with ``python -m app.service.worker``. In production this is its own ECS
service, scaled independently of the API, because embedding is CPU-bound and
must not compete with request latency.

Idempotency, in three layers:

1. Upload: ``UNIQUE (tenant_id, content_hash)`` means the same bytes uploaded
   twice by a tenant are one document and one job.
2. Worker, before doing work: the document row is locked and a document that
   is already ``ready`` for this content hash is acked and skipped. This is
   what makes a redelivered message (crash before ack, broker failover) a
   no-op.
3. Worker, when writing: old chunks are deleted and new ones inserted in the
   same transaction as the status flip, under a row lock re-checked at write
   time. Two workers racing on the same job cannot both write.
"""

from __future__ import annotations

import asyncio
import logging
import signal
import tempfile
import uuid
from pathlib import Path

import aio_pika
from aio_pika.abc import AbstractIncomingMessage
from psycopg_pool import AsyncConnectionPool

from ..embeddings import get_embedder
from ..ingest import chunk_file
from ..vectorstore import ChunkRecord
from .db import create_pool, tenant_transaction
from .queue import (
    ATTEMPT_HEADER,
    DEAD_KEY,
    DLX,
    IngestJob,
    declare_topology,
    job_message,
    route_failure,
)
from .settings import ServiceSettings, get_service_settings

log = logging.getLogger(__name__)


class PermanentIngestError(Exception):
    """Retrying will not help (unsupported or empty file). Goes straight to DLQ."""


def chunk_bytes(filename: str, content: bytes, settings: ServiceSettings) -> list[ChunkRecord]:
    """Reuse the local tool's loaders and splitter on in-memory bytes."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        path = tmp_dir / Path(filename).name
        path.write_bytes(content)
        return chunk_file(path, settings.model_copy(update={"docs_dir": tmp_dir}))


async def process_document(
    pool: AsyncConnectionPool, embedder, settings: ServiceSettings, job: IngestJob
) -> str:
    """Index one document. Returns "indexed", "skipped" or "missing"."""
    async with tenant_transaction(pool, job.tenant_id) as conn:
        cur = await conn.execute(
            "SELECT d.status, d.content_hash, d.filename, b.content "
            "FROM documents d JOIN document_blobs b ON b.document_id = d.id "
            "WHERE d.id = %s FOR UPDATE OF d",
            (job.document_id,),
        )
        row = await cur.fetchone()
        if row is None:
            return "missing"  # deleted since upload, or another tenant's id
        status, content_hash, filename, content = row
        if content_hash != job.content_hash:
            return "missing"
        if status == "ready":
            return "skipped"
        await conn.execute(
            "UPDATE documents SET status = 'processing', attempts = attempts + 1, "
            "updated_at = now() WHERE id = %s",
            (job.document_id,),
        )

    # The slow part runs outside any transaction so no row lock is held while
    # the CPU is busy embedding.
    records = await asyncio.to_thread(chunk_bytes, filename, bytes(content), settings)
    if not records:
        raise PermanentIngestError(f"no extractable text in {filename}")
    vectors = await asyncio.to_thread(embedder.embed_documents, [r.text for r in records])

    async with tenant_transaction(pool, job.tenant_id) as conn:
        cur = await conn.execute(
            "SELECT status, content_hash FROM documents WHERE id = %s FOR UPDATE",
            (job.document_id,),
        )
        row = await cur.fetchone()
        if row is None or row[1] != job.content_hash:
            return "missing"
        if row[0] == "ready":
            return "skipped"  # another delivery of this job won the race
        await conn.execute("DELETE FROM chunks WHERE document_id = %s", (job.document_id,))
        async with conn.cursor() as cur:
            await cur.executemany(
                "INSERT INTO chunks (document_id, ordinal, page, text, embedding) "
                "VALUES (%s, %s, %s, %s, %s)",
                [
                    (job.document_id, i, r.page, r.text, vectors[i])
                    for i, r in enumerate(records)
                ],
            )
        await conn.execute(
            "UPDATE documents SET status = 'ready', chunk_count = %s, error = NULL, "
            "updated_at = now() WHERE id = %s",
            (len(records), job.document_id),
        )
    return "indexed"


async def record_failure(
    pool: AsyncConnectionPool, job: IngestJob, error: str, final: bool
) -> None:
    async with tenant_transaction(pool, job.tenant_id) as conn:
        await conn.execute(
            "UPDATE documents SET status = %s, error = %s, updated_at = now() "
            "WHERE id = %s AND status <> 'ready'",
            ("failed" if final else "queued", error[:2000], job.document_id),
        )


class Worker:
    def __init__(self, settings: ServiceSettings, pool: AsyncConnectionPool, channel, embedder) -> None:
        self.settings = settings
        self.pool = pool
        self.channel = channel
        self.embedder = embedder
        self._dlx = None

    async def setup(self) -> None:
        await declare_topology(self.channel, self.settings)
        self._dlx = await self.channel.get_exchange(DLX)

    async def handle(self, message: AbstractIncomingMessage) -> None:
        try:
            job = IngestJob.from_body(message.body)
        except (ValueError, KeyError, TypeError) as exc:
            log.error("unparseable job %s: %s", message.message_id, exc)
            await message.reject(requeue=False)  # x-dead-letter-exchange → DLQ
            return

        attempt = int((message.headers or {}).get(ATTEMPT_HEADER, 1))
        try:
            outcome = await process_document(self.pool, self.embedder, self.settings, job)
            log.info("job %s attempt %d: %s", job.message_id, attempt, outcome)
        except Exception as exc:  # noqa: BLE001 — every failure is routed, none is lost
            permanent = isinstance(exc, PermanentIngestError)
            route = route_failure(attempt, self.settings, permanent=permanent)
            error = f"{type(exc).__name__}: {exc}"
            await record_failure(self.pool, job, error, final=route.kind == "dead")
            headers = {"x-error": error[:500]}
            if route.kind == "retry":
                log.warning("job %s attempt %d failed, retry in %d ms: %s",
                            job.message_id, attempt, route.delay_ms, error)
                await self.channel.default_exchange.publish(
                    job_message(job, route.next_attempt, headers), routing_key=route.queue
                )
            else:
                log.error("job %s dead-lettered after attempt %d: %s",
                          job.message_id, attempt, error)
                await self._dlx.publish(job_message(job, attempt, headers), routing_key=DEAD_KEY)
        # Ack only after the follow-up message is confirmed by the broker. A
        # crash in between redelivers this one, which idempotency absorbs.
        await message.ack()


async def run(settings: ServiceSettings | None = None) -> None:
    settings = settings or get_service_settings()
    embedder = get_embedder(settings.embedding_model, settings.embedding_cache_dir)
    if embedder.dimension != settings.embedding_dimension:
        raise SystemExit(
            f"embedding model produces {embedder.dimension}-dim vectors but the schema "
            f"stores vector({settings.embedding_dimension}); add a migration first"
        )

    pool = create_pool(settings)
    await pool.open()
    connection = await aio_pika.connect_robust(settings.rabbitmq_url)
    channel = await connection.channel()
    await channel.set_qos(prefetch_count=settings.worker_prefetch)

    worker = Worker(settings, pool, channel, embedder)
    await worker.setup()
    queue = await channel.get_queue("ingest.jobs")
    tag = await queue.consume(worker.handle)

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):  # ECS sends SIGTERM on scale-in / deploy
        loop.add_signal_handler(sig, stop.set)
    log.info("worker %s consuming", uuid.uuid4().hex[:8])
    await stop.wait()

    await queue.cancel(tag)  # stop taking new work; in-flight handlers finish
    await connection.close()
    await pool.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    asyncio.run(run())


if __name__ == "__main__":
    main()
