"""PostgreSQL access with the tenant bound to each transaction.

Every tenant-scoped query runs inside :func:`tenant_transaction`, which sets
``app.tenant_id`` with ``set_config(..., is_local => true)``. The setting dies
with the transaction, so a pooled connection handed to the next request
carries no tenant at all, and the RLS policies return nothing until a tenant
is set again. Nothing leaks between requests through the pool.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from pgvector.psycopg import register_vector_async
from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

from .settings import ServiceSettings


async def _configure(conn: AsyncConnection) -> None:
    await register_vector_async(conn)


def create_pool(settings: ServiceSettings, dsn: str | None = None) -> AsyncConnectionPool:
    return AsyncConnectionPool(
        dsn or settings.database_url,
        min_size=settings.db_pool_min,
        max_size=settings.db_pool_max,
        configure=_configure,
        open=False,
    )


@asynccontextmanager
async def tenant_transaction(
    pool: AsyncConnectionPool, tenant_id: uuid.UUID | str
) -> AsyncIterator[AsyncConnection]:
    """A transaction in which RLS sees exactly one tenant."""
    tenant = str(uuid.UUID(str(tenant_id)))  # reject anything that isn't a UUID
    async with pool.connection() as conn:
        async with conn.transaction():
            await conn.execute("SELECT set_config('app.tenant_id', %s, true)", (tenant,))
            yield conn


async def resolve_key(pool: AsyncConnectionPool, digest: bytes) -> tuple[uuid.UUID, int] | None:
    """Map an API key hash to (tenant_id, rate_limit_per_min), or None."""
    async with pool.connection() as conn:
        cur = await conn.execute(
            "SELECT tenant_id, rate_limit_per_min FROM resolve_api_key(%s)", (digest,)
        )
        row = await cur.fetchone()
    return (row[0], row[1]) if row else None
