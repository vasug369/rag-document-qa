"""Settings for the multi-tenant service (API + worker)."""

from __future__ import annotations

from functools import lru_cache

from ..config import Settings


class ServiceSettings(Settings):
    # rag_app: the non-owner role the API and worker run as. RLS applies to it.
    database_url: str = "postgresql://rag_app:rag_app@localhost:5432/ragqa"
    # Schema owner, used only by migrations and tenant/key administration.
    admin_database_url: str = "postgresql://postgres:postgres@localhost:5432/ragqa"
    rabbitmq_url: str = "amqp://guest:guest@localhost:5672/"
    redis_url: str = "redis://localhost:6379/0"

    db_pool_min: int = 1
    db_pool_max: int = 10

    # --- ingestion ---
    ingest_max_attempts: int = 5
    # First retry waits this long; each further retry doubles it.
    retry_base_delay_ms: int = 2000
    retry_max_delay_ms: int = 60000
    worker_prefetch: int = 4
    max_upload_bytes: int = 20 * 1024 * 1024

    # --- rate limiting ---
    # Token bucket burst size, as a multiple of the per-minute rate / 60.
    # 10 means a tenant at 60 req/min can burst 10 requests at once.
    rate_limit_burst_seconds: int = 10

    # --- retrieval ---
    # Raised above top_k because the RLS tenant filter is applied after the
    # HNSW scan; see migrations/001_multi_tenant.sql.
    hnsw_ef_search: int = 100
    # Max tenants whose BM25 index is kept in memory per process.
    bm25_cache_tenants: int = 64

    embedding_dimension: int = 384  # must match vector(384) in the schema


@lru_cache
def get_service_settings() -> ServiceSettings:
    return ServiceSettings()
