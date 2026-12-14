"""Fixtures for the multi-tenant service tests.

These run against real PostgreSQL (with pgvector), Redis and RabbitMQ, because
the properties under test — Row-Level Security, row locks, Lua atomicity,
dead-lettering — live in those systems and a mock would only test the mock.
Each suite skips cleanly when its service is not configured:

    TEST_ADMIN_DATABASE_URL=postgresql://postgres:postgres@localhost:5432/postgres
    TEST_REDIS_URL=redis://localhost:6379/15
    TEST_RABBITMQ_URL=amqp://guest:guest@localhost:5672/

A fresh database is created per test session and dropped afterwards. Tests
connect as a throwaway login role that is a member of rag_app (so it gets
exactly rag_app's grants and none of the owner's), which leaves the shared
rag_app role and its password untouched on a developer's machine.
"""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass

import numpy as np
import pytest

from app.service.keys import generate_key
from app.service.settings import ServiceSettings

APP_PASSWORD = "rag_app_test_only"  # for a throwaway role, never rag_app itself


class FakeEmbedder384:
    """Deterministic bag-of-words embedder at the schema's 384 dimensions."""

    dimension = 384
    model_name = "fake-384"

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dimension, dtype=np.float32)
        for token in text.lower().split():
            vector[hash(token) % self.dimension] += 1.0
        if not vector.any():
            vector[0] = 1.0
        return vector / np.linalg.norm(vector)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._vector(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._vector(text)


@pytest.fixture
def anyio_backend():
    return "asyncio"


def _with_db(dsn: str, dbname: str) -> str:
    from psycopg.conninfo import conninfo_to_dict, make_conninfo

    params = conninfo_to_dict(dsn)
    params["dbname"] = dbname
    return make_conninfo(**params)


@dataclass
class Database:
    admin_dsn: str
    app_dsn: str
    app_role: str


@pytest.fixture(scope="session")
def database():
    base = os.environ.get("TEST_ADMIN_DATABASE_URL")
    if not base:
        pytest.skip("TEST_ADMIN_DATABASE_URL not set")
    import psycopg
    from psycopg import sql
    from psycopg.conninfo import conninfo_to_dict

    from app.service.migrate import migrate

    try:
        admin = psycopg.connect(base, autocommit=True, connect_timeout=3)
    except psycopg.OperationalError as exc:
        pytest.skip(f"postgres unreachable: {exc}")

    name = f"ragqa_test_{uuid.uuid4().hex[:8]}"
    admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    admin_dsn = _with_db(base, name)
    migrate(admin_dsn)
    role = f"{name}_app"
    admin.execute(
        sql.SQL("CREATE ROLE {} LOGIN NOSUPERUSER NOBYPASSRLS INHERIT PASSWORD {} IN ROLE rag_app").format(
            sql.Identifier(role), sql.Literal(APP_PASSWORD)
        )
    )

    params = conninfo_to_dict(admin_dsn)
    params.update(user=role, password=APP_PASSWORD)
    from psycopg.conninfo import make_conninfo

    yield Database(admin_dsn=admin_dsn, app_dsn=make_conninfo(**params), app_role=role)

    admin.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))
    admin.execute(sql.SQL("DROP ROLE IF EXISTS {}").format(sql.Identifier(role)))
    admin.close()


@dataclass
class TenantFixture:
    id: uuid.UUID
    name: str
    key: str
    key_prefix: str


def make_tenant(database: Database, rate_limit: int = 600) -> TenantFixture:
    import psycopg

    name = f"t-{uuid.uuid4().hex[:8]}"
    key = generate_key()
    with psycopg.connect(database.admin_dsn, autocommit=True) as conn:
        tenant_id = conn.execute(
            "INSERT INTO tenants (name, rate_limit_per_min) VALUES (%s, %s) RETURNING id",
            (name, rate_limit),
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO api_keys (tenant_id, key_prefix, key_hash) VALUES (%s, %s, %s)",
            (tenant_id, key.prefix, key.digest),
        )
    return TenantFixture(id=tenant_id, name=name, key=key.plaintext, key_prefix=key.prefix)


@pytest.fixture
def tenant_a(database) -> TenantFixture:
    return make_tenant(database)


@pytest.fixture
def tenant_b(database) -> TenantFixture:
    return make_tenant(database)


@pytest.fixture
def service_settings(database, tmp_path) -> ServiceSettings:
    return ServiceSettings(
        database_url=database.app_dsn,
        admin_database_url=database.admin_dsn,
        docs_dir=tmp_path / "data",
        storage_dir=tmp_path / "storage",
        chunk_size=200,
        chunk_overlap=40,
        top_k=3,
        fetch_k=10,
        gemini_api_key=None,
    )


@pytest.fixture
async def pool(service_settings):
    from app.service.db import create_pool

    p = create_pool(service_settings)
    await p.open(wait=True)
    yield p
    await p.close()


@pytest.fixture
def embedder() -> FakeEmbedder384:
    return FakeEmbedder384()


async def add_document(pool, tenant_id, filename: str, text: str) -> tuple[str, str]:
    """Insert a document + blob as the app role, the way the upload route does."""
    import hashlib

    from app.service.db import tenant_transaction

    content = text.encode("utf-8")
    digest = hashlib.sha256(content).hexdigest()
    async with tenant_transaction(pool, tenant_id) as conn:
        cur = await conn.execute(
            "INSERT INTO documents (filename, content_hash) VALUES (%s, %s) RETURNING id",
            (filename, digest),
        )
        doc_id = (await cur.fetchone())[0]
        await conn.execute(
            "INSERT INTO document_blobs (document_id, content) VALUES (%s, %s)", (doc_id, content)
        )
    return str(doc_id), digest
