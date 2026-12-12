"""The ingestion worker writes each document's chunks exactly once."""

from __future__ import annotations

import asyncio
import uuid

import pytest

from app.service.db import tenant_transaction
from app.service.queue import IngestJob
from app.service.worker import PermanentIngestError, process_document

from .conftest import add_document

pytestmark = pytest.mark.anyio

TEXT = "\n\n".join(
    f"Section {i}. Canary deployments soak for two hours before promotion to production." * 2
    for i in range(6)
)


async def _doc_state(pool, tenant_id, doc_id):
    async with tenant_transaction(pool, tenant_id) as conn:
        cur = await conn.execute(
            "SELECT status, chunk_count, attempts, (SELECT array_agg(id ORDER BY id) FROM chunks "
            "WHERE document_id = %s) FROM documents WHERE id = %s",
            (doc_id, doc_id),
        )
        return await cur.fetchone()


async def test_redelivered_job_is_a_no_op(pool, embedder, service_settings, tenant_a):
    doc_id, digest = await add_document(pool, tenant_a.id, "runbook.md", TEXT)
    job = IngestJob(str(tenant_a.id), doc_id, digest)

    assert await process_document(pool, embedder, service_settings, job) == "indexed"
    status, count, attempts, ids = await _doc_state(pool, tenant_a.id, doc_id)
    assert status == "ready" and count > 1 and len(ids) == count

    assert await process_document(pool, embedder, service_settings, job) == "skipped"
    assert await _doc_state(pool, tenant_a.id, doc_id) == (status, count, attempts, ids)


async def test_concurrent_duplicate_deliveries_write_once(pool, embedder, service_settings, tenant_a):
    doc_id, digest = await add_document(pool, tenant_a.id, "race.md", TEXT)
    job = IngestJob(str(tenant_a.id), doc_id, digest)

    outcomes = await asyncio.gather(
        *(process_document(pool, embedder, service_settings, job) for _ in range(4))
    )

    assert outcomes.count("indexed") == 1
    status, count, _, ids = await _doc_state(pool, tenant_a.id, doc_id)
    assert status == "ready" and len(ids) == count


async def test_job_for_another_tenants_document_is_missing(pool, embedder, service_settings, tenant_a, tenant_b):
    """A forged job naming tenant A with tenant B's document id finds nothing."""
    doc_id, digest = await add_document(pool, tenant_b.id, "b.md", TEXT)
    job = IngestJob(str(tenant_a.id), doc_id, digest)

    assert await process_document(pool, embedder, service_settings, job) == "missing"
    status, count, _, _ = await _doc_state(pool, tenant_b.id, doc_id)
    assert status == "queued" and count == 0


async def test_stale_hash_is_ignored(pool, embedder, service_settings, tenant_a):
    doc_id, _ = await add_document(pool, tenant_a.id, "x.md", TEXT)
    job = IngestJob(str(tenant_a.id), doc_id, "f" * 64)
    assert await process_document(pool, embedder, service_settings, job) == "missing"


async def test_empty_document_is_a_permanent_failure(pool, embedder, service_settings, tenant_a):
    doc_id, digest = await add_document(pool, tenant_a.id, "empty.md", "   ")
    with pytest.raises(PermanentIngestError):
        await process_document(pool, embedder, service_settings, IngestJob(str(tenant_a.id), doc_id, digest))


async def test_unknown_document_is_missing(pool, embedder, service_settings, tenant_a):
    job = IngestJob(str(tenant_a.id), str(uuid.uuid4()), "a" * 64)
    assert await process_document(pool, embedder, service_settings, job) == "missing"
