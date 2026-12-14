"""Tenant isolation is enforced by PostgreSQL, not by WHERE clauses.

Each test connects as rag_app — the role the API and worker use — so a pass
here means the database itself refuses cross-tenant access.
"""

from __future__ import annotations

import psycopg
import pytest

from app.service.db import create_pool, resolve_key, tenant_transaction
from app.service.keys import hash_key
from app.service.retrieval import TenantRetriever
from app.service.worker import process_document
from app.service.queue import IngestJob

from .conftest import add_document

pytestmark = pytest.mark.anyio


async def _count(pool, tenant_id, table: str) -> int:
    async with tenant_transaction(pool, tenant_id) as conn:
        cur = await conn.execute(f"SELECT count(*) FROM {table}")
        return (await cur.fetchone())[0]


async def test_tenant_sees_only_its_own_documents(pool, tenant_a, tenant_b):
    await add_document(pool, tenant_a.id, "a.md", "alpha document for tenant a")
    await add_document(pool, tenant_b.id, "b.md", "bravo document for tenant b")

    async with tenant_transaction(pool, tenant_a.id) as conn:
        cur = await conn.execute("SELECT filename, tenant_id FROM documents")
        rows = await cur.fetchall()

    assert rows and all(r[1] == tenant_a.id for r in rows)
    assert "b.md" not in {r[0] for r in rows}


async def test_no_tenant_set_sees_nothing(database, pool, tenant_a):
    """Forgetting to set the tenant must fail closed, not open."""
    await add_document(pool, tenant_a.id, "x.md", "some content to hide")

    with psycopg.connect(database.app_dsn) as conn:
        for table in ("documents", "document_blobs", "chunks"):
            assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0


async def test_cannot_write_rows_for_another_tenant(pool, tenant_a, tenant_b):
    with pytest.raises(psycopg.errors.InsufficientPrivilege, match="row-level security"):
        async with tenant_transaction(pool, tenant_a.id) as conn:
            await conn.execute(
                "INSERT INTO documents (tenant_id, filename, content_hash) VALUES (%s, %s, %s)",
                (tenant_b.id, "planted.md", "0" * 64),
            )


async def test_cannot_move_a_row_to_another_tenant(pool, tenant_a, tenant_b):
    doc_id, _ = await add_document(pool, tenant_a.id, "mine.md", "content that stays mine")
    with pytest.raises(psycopg.errors.InsufficientPrivilege, match="row-level security"):
        async with tenant_transaction(pool, tenant_a.id) as conn:
            await conn.execute(
                "UPDATE documents SET tenant_id = %s WHERE id = %s", (tenant_b.id, doc_id)
            )


async def test_cannot_update_or_delete_another_tenants_rows(pool, tenant_a, tenant_b):
    doc_id, _ = await add_document(pool, tenant_b.id, "theirs.md", "tenant b private text")

    async with tenant_transaction(pool, tenant_a.id) as conn:
        updated = await conn.execute(
            "UPDATE documents SET filename = 'pwned' WHERE id = %s", (doc_id,)
        )
        deleted = await conn.execute("DELETE FROM documents WHERE id = %s", (doc_id,))
    assert updated.rowcount == 0
    assert deleted.rowcount == 0

    async with tenant_transaction(pool, tenant_b.id) as conn:
        cur = await conn.execute("SELECT filename FROM documents WHERE id = %s", (doc_id,))
        assert (await cur.fetchone())[0] == "theirs.md"


async def test_app_role_cannot_read_keys_or_tenants(database):
    with psycopg.connect(database.app_dsn) as conn:
        for table in ("api_keys", "tenants"):
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                conn.execute(f"SELECT * FROM {table}")
            conn.rollback()


def test_app_role_cannot_bypass_rls(database):
    with psycopg.connect(database.admin_dsn) as conn:
        roles = conn.execute(
            "SELECT bool_or(rolbypassrls), bool_or(rolsuper) FROM pg_roles WHERE rolname IN ('rag_app', %s)",
            (database.app_role,),
        ).fetchone()
        bypass, superuser = roles
        owners = {
            r[0]
            for r in conn.execute(
                "SELECT tableowner FROM pg_tables WHERE tablename IN "
                "('documents', 'document_blobs', 'chunks')"
            )
        }
        forced = conn.execute(
            "SELECT bool_and(relforcerowsecurity AND relrowsecurity) FROM pg_class "
            "WHERE relname IN ('documents', 'document_blobs', 'chunks')"
        ).fetchone()[0]
    assert not bypass and not superuser
    assert not owners & {"rag_app", database.app_role}
    assert forced


async def test_tenant_does_not_leak_through_a_pooled_connection(service_settings, tenant_a):
    """The tenant is transaction-local; the next borrower of the same
    connection starts with no tenant at all."""
    service_settings.db_pool_min = service_settings.db_pool_max = 1
    pool = create_pool(service_settings)
    await pool.open(wait=True)
    try:
        await add_document(pool, tenant_a.id, "leak.md", "should not outlive the transaction")
        async with pool.connection() as conn:
            cur = await conn.execute("SELECT current_setting('app.tenant_id', true), count(*) FROM documents")
            setting, visible = await cur.fetchone()
        assert not setting
        assert visible == 0
    finally:
        await pool.close()


async def test_api_key_resolution_respects_revocation(database, pool, tenant_a):
    assert (await resolve_key(pool, hash_key(tenant_a.key)))[0] == tenant_a.id
    assert await resolve_key(pool, hash_key("rdq_nope_nope")) is None

    with psycopg.connect(database.admin_dsn, autocommit=True) as conn:
        conn.execute("UPDATE api_keys SET revoked_at = now() WHERE key_prefix = %s", (tenant_a.key_prefix,))
    assert await resolve_key(pool, hash_key(tenant_a.key)) is None


async def test_retrieval_never_returns_another_tenants_chunks(
    pool, embedder, service_settings, tenant_a, tenant_b
):
    """Both halves of hybrid search: pgvector and the in-process BM25 cache."""
    secret = "zebracorn quarterly figures are confidential to tenant b"
    for tenant, name, text in (
        (tenant_a, "a.md", "deployment checklist and rollback steps for the orders service"),
        (tenant_b, "b.md", secret),
    ):
        doc_id, digest = await add_document(pool, tenant.id, name, text)
        await process_document(pool, embedder, service_settings, IngestJob(str(tenant.id), doc_id, digest))

    retriever = TenantRetriever(pool, embedder, service_settings)
    # Warm B's BM25 cache first, so a cache keyed wrongly would show up.
    b_hits = await retriever.retrieve(tenant_b.id, "zebracorn")
    a_hits = await retriever.retrieve(tenant_a.id, "zebracorn quarterly figures confidential")

    assert b_hits and b_hits[0].record.source == "b.md"
    assert a_hits, "tenant a still gets its own best matches"
    assert all(h.record.source == "a.md" for h in a_hits)
    assert all("zebracorn" not in h.record.text for h in a_hits)


async def test_mmr_path_over_many_chunks_stays_in_tenant(pool, embedder, service_settings, tenant_a, tenant_b):
    """Enough chunks that MMR runs (candidates > k), which reads embeddings back."""
    long_text = "\n\n".join(
        f"Paragraph {i}: canary deployments soak for two hours; rollback uses the deploy tool {i}."
        for i in range(12)
    )
    for tenant, name in ((tenant_a, "a-long.md"), (tenant_b, "b-long.md")):
        doc_id, digest = await add_document(pool, tenant.id, name, long_text + name)
        await process_document(pool, embedder, service_settings, IngestJob(str(tenant.id), doc_id, digest))

    retriever = TenantRetriever(pool, embedder, service_settings)
    hits = await retriever.retrieve(tenant_a.id, "canary deployments soak rollback")

    assert len(hits) == service_settings.top_k
    assert {h.record.source for h in hits} <= {"a-long.md", "a.md"}
