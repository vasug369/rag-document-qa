-- Multi-tenant schema with tenant isolation enforced by Row-Level Security.
--
-- Run by the schema owner (see app/service/migrate.py). The API and worker
-- connect as rag_app, which does not own these tables and has no BYPASSRLS,
-- so every query it makes is filtered by the policies below. Isolation does
-- not depend on application code remembering a WHERE clause.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'rag_app') THEN
        -- NOLOGIN here; the operator sets LOGIN + PASSWORD out of band so no
        -- credential ever lives in a migration file.
        CREATE ROLE rag_app NOLOGIN NOSUPERUSER NOBYPASSRLS;
    END IF;
END
$$;

-- The tenant for the current transaction. NULL when unset, so every policy
-- comparison is NULL and the query sees nothing: isolation fails closed.
CREATE OR REPLACE FUNCTION current_tenant_id() RETURNS uuid
LANGUAGE sql STABLE AS $$
    SELECT NULLIF(current_setting('app.tenant_id', true), '')::uuid
$$;

CREATE TABLE tenants (
    id                  uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name                text NOT NULL UNIQUE,
    -- requests per minute; the API enforces it with a Redis token bucket
    rate_limit_per_min  integer NOT NULL DEFAULT 60 CHECK (rate_limit_per_min > 0),
    created_at          timestamptz NOT NULL DEFAULT now()
);

-- Only the SHA-256 of a key is stored. The plaintext is shown once at issue
-- time; a database leak does not leak usable keys.
CREATE TABLE api_keys (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id   uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    key_prefix  text NOT NULL,
    key_hash    bytea NOT NULL UNIQUE,
    created_at  timestamptz NOT NULL DEFAULT now(),
    revoked_at  timestamptz
);

CREATE TABLE documents (
    id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id     uuid NOT NULL DEFAULT current_tenant_id() REFERENCES tenants(id) ON DELETE CASCADE,
    filename      text NOT NULL,
    content_hash  text NOT NULL,          -- SHA-256 of the uploaded bytes
    status        text NOT NULL DEFAULT 'queued'
                  CHECK (status IN ('queued', 'processing', 'ready', 'failed')),
    attempts      integer NOT NULL DEFAULT 0,
    error         text,
    chunk_count   integer NOT NULL DEFAULT 0,
    created_at    timestamptz NOT NULL DEFAULT now(),
    updated_at    timestamptz NOT NULL DEFAULT now(),
    -- The same bytes uploaded twice by one tenant are one document. This is
    -- the first idempotency guard; the worker's row lock is the second.
    UNIQUE (tenant_id, content_hash)
);

CREATE TABLE document_blobs (
    document_id  uuid PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
    tenant_id    uuid NOT NULL DEFAULT current_tenant_id() REFERENCES tenants(id) ON DELETE CASCADE,
    content      bytea NOT NULL
);

CREATE TABLE chunks (
    id           bigserial PRIMARY KEY,
    tenant_id    uuid NOT NULL DEFAULT current_tenant_id() REFERENCES tenants(id) ON DELETE CASCADE,
    document_id  uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ordinal      integer NOT NULL,
    page         integer,
    text         text NOT NULL,
    embedding    vector(384) NOT NULL,    -- BAAI/bge-small-en-v1.5
    UNIQUE (document_id, ordinal)
);

CREATE INDEX chunks_tenant_idx ON chunks (tenant_id);
CREATE INDEX documents_tenant_status_idx ON documents (tenant_id, status);
-- Approximate cosine search. Note: with RLS the tenant filter is applied to
-- the index's candidates, so a small tenant in a large shared index can get
-- fewer than k rows back; retrieval.py raises hnsw.ef_search to compensate.
CREATE INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);

-- --- Row-Level Security ---------------------------------------------------

ALTER TABLE documents      ENABLE ROW LEVEL SECURITY;
ALTER TABLE documents      FORCE ROW LEVEL SECURITY;
ALTER TABLE document_blobs ENABLE ROW LEVEL SECURITY;
ALTER TABLE document_blobs FORCE ROW LEVEL SECURITY;
ALTER TABLE chunks         ENABLE ROW LEVEL SECURITY;
ALTER TABLE chunks         FORCE ROW LEVEL SECURITY;

CREATE POLICY tenant_isolation ON documents
    USING (tenant_id = current_tenant_id())
    WITH CHECK (tenant_id = current_tenant_id());
CREATE POLICY tenant_isolation ON document_blobs
    USING (tenant_id = current_tenant_id())
    WITH CHECK (tenant_id = current_tenant_id());
CREATE POLICY tenant_isolation ON chunks
    USING (tenant_id = current_tenant_id())
    WITH CHECK (tenant_id = current_tenant_id());

-- --- API key resolution ----------------------------------------------------
-- rag_app cannot read api_keys or tenants. The only way in is this function,
-- which maps a key hash to its tenant and nothing else.

CREATE OR REPLACE FUNCTION resolve_api_key(p_key_hash bytea)
RETURNS TABLE (tenant_id uuid, rate_limit_per_min integer)
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = public, pg_temp AS $$
    SELECT t.id, t.rate_limit_per_min
    FROM api_keys k JOIN tenants t ON t.id = k.tenant_id
    WHERE k.key_hash = p_key_hash AND k.revoked_at IS NULL
$$;

REVOKE ALL ON tenants, api_keys FROM PUBLIC;
REVOKE ALL ON FUNCTION resolve_api_key(bytea) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION resolve_api_key(bytea) TO rag_app;
GRANT EXECUTE ON FUNCTION current_tenant_id() TO rag_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON documents, document_blobs, chunks TO rag_app;
GRANT USAGE ON SEQUENCE chunks_id_seq TO rag_app;
