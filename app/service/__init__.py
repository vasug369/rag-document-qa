"""Multi-tenant service mode.

The local tool in ``app/`` indexes one person's documents into FAISS on disk.
This package runs the same pipeline as a hosted service: tenants authenticate
with API keys, data lives in PostgreSQL + pgvector with Row-Level Security
isolating tenants, ingestion runs asynchronously through RabbitMQ workers, and
requests are rate-limited per tenant in Redis.

Loading, chunking, embedding, rank fusion, MMR and answer generation are shared
with the local tool; only storage, transport and tenancy differ.
"""
