# AI Document Q&A Assistant (RAG Chatbot)

Runs two ways: as a **local tool** over your own folder of documents, or as a
**multi-tenant service** (FastAPI, PostgreSQL + pgvector with Row-Level
Security, RabbitMQ ingestion workers, Redis rate limiting, AWS ECS). The
service mode is described [below](#multi-tenant-service-mode).

Ask questions about your own documents and get answers that are grounded in
them, with a citation on every claim. PDFs, Word files, Markdown and plain text
go in; a cited answer comes out.

Built with **LangChain** (loading and chunking), **FAISS** (vector search),
**FastEmbed/ONNX** (embeddings, CPU-only) and **Gemini** (answer generation).

```
                  ┌──────────────────────── ingest ────────────────────────┐
  data/*.pdf ───► load ──► chunk ──► embed ──► FAISS index + BM25 corpus
                  └────────────────────────────────────────────────────────┘

                  ┌──────────────────────── query ─────────────────────────┐
  question ─────► embed ──┬──► dense search (FAISS, cosine)  ─┐
                          └──► keyword search (BM25)          ├─► rank fusion
                                                              │      │
                                          MMR de-duplication ◄┘      ▼
                                                    │        top-k excerpts
                                                    ▼
                             Gemini ◄── grounded prompt + numbered context
                                                    │
                                                    ▼
                                    answer with [n] citations → source, page
                  └────────────────────────────────────────────────────────┘
```

---

## Quickstart

```bash
cd rag_project

make install                  # venv + dependencies + .env
# put your documents in data/  (four sample docs are already there)
make ingest                   # builds the index — no API key needed

make search Q="how do I roll back the orders service"   # retrieval only, free
make chat                     # conversational Q&A  (needs an API key)
make serve                    # web UI at http://127.0.0.1:8000
```

Only answer *generation* needs a Gemini API key. Ingestion and retrieval run
entirely locally, so you can index and search documents offline and for free.

Add your key to `.env` (a free one is available at aistudio.google.com/apikey):

```
GEMINI_API_KEY=...
```

The first `make ingest` downloads the embedding model (~130 MB) into
`storage/models/`. Everything after that is offline.

---

## Usage

### Command line

```bash
rag ingest                      # index new/changed files in data/
rag ingest --rebuild            # re-embed everything from scratch
rag ask "What is a SEV2 incident?"
rag ask "..." --k 8 --no-stream
rag search "order_not_cancellable"     # retrieval only, no LLM call
rag chat                        # multi-turn; /reset clears history, /exit quits
rag stats                       # what is currently indexed
rag serve                       # web UI + REST API
```

(`rag` is installed by `make install`. Without it, use `.venv/bin/python -m app.cli …`.)

### REST API

| Method | Path            | Purpose                                          |
|--------|-----------------|--------------------------------------------------|
| `GET`  | `/`             | Web chat UI                                       |
| `GET`  | `/health`       | Liveness probe                                    |
| `GET`  | `/stats`        | Indexed chunks, documents, active retrieval mode  |
| `POST` | `/search`       | Retrieval only — no LLM call, no token spend      |
| `POST` | `/ask`          | Answer with citations (JSON)                      |
| `POST` | `/ask/stream`   | Same, streamed as SSE (`sources` → `token` → `done`) |
| `POST` | `/documents`    | Upload files and index them incrementally         |
| `POST` | `/reindex`      | Re-run ingestion                                  |

```bash
curl -X POST localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "When can an order be cancelled?", "k": 5}'
```

Interactive API docs are at `/docs` once the server is running.

---

## How retrieval works, and why

**Chunking.** Documents are split recursively on paragraph → line → sentence
boundaries at ~900 characters with 150 characters of overlap. The overlap exists
so a sentence that straddles a boundary is still retrievable from either side.

**Two retrievers, because each has a blind spot.** Vector search matches
meaning, so it finds the right passage when the question is worded nothing like
the document — but it is unreliable on exact tokens like `order_not_cancellable`
or `429`. BM25 matches those tokens exactly, and fails the moment the user
paraphrases. Running both covers each one's weakness.

**Fusion on rank, not score.** Cosine similarity and BM25 scores live on
incomparable scales, and any hand-tuned blend of them silently re-tunes itself
whenever the corpus changes. Reciprocal Rank Fusion combines the two *orderings*
instead, which is stable across corpora.

**MMR.** Maximal Marginal Relevance trades a little relevance for diversity, so
a question whose answer is repeated in several documents does not spend the whole
context window on near-duplicate chunks.

**Grounding.** The model gets a numbered `CONTEXT` block and is instructed to
answer only from it, cite every claim as `[n]`, and say so plainly when the
answer is not there. Citation markers are parsed out of the response and mapped
back to a source file and page number. Markers that point at excerpts which were
never supplied are dropped, so a hallucinated `[7]` cannot resolve to a real
document.

**Incremental ingestion.** A manifest of SHA-256 content hashes means re-running
`ingest` only re-embeds files that changed. Edited files have their old chunks
dropped before the new ones are added, so stale text cannot linger in the index,
and deleted files are removed from it.

---

## Evaluation

The point of `eval/` is that retrieval claims should be measured, not asserted.

```bash
make eval              # retrieval metrics, no API calls
make eval-answers      # also generates answers and has Gemini grade them
```

It compares four configurations on the same question set and reports:

- **hit@k** — the document containing the answer appears in the top *k*
- **keyword@k** — fraction of expected answer keywords present in the retrieved
  text; the closest cheap proxy for *could the model actually answer from this?*
- **MRR** — mean reciprocal rank of the first correct chunk

### Results on the sample corpus

25 questions over 25 chunks from the four documents in `data/`:

| configuration | hit@1 | hit@3 | keyword@1 | keyword@3 | keyword@5 | MRR   |
|---------------|-------|-------|-----------|-----------|-----------|-------|
| dense only    |  96%  | 100%  |   92.0%   |   96.0%   |  100.0%   | 0.980 |
| dense + MMR   |  96%  | 100%  |   92.0%   |   96.0%   |   98.0%   | 0.980 |
| hybrid        |  96%  | 100%  |   92.0%   |  **100%** |  100.0%   | 0.973 |
| hybrid + MMR  |  96%  | 100%  |   92.0%   |   96.0%   |   98.0%   | 0.980 |

**Read this honestly: the sample corpus is too small and too clean to separate
these configurations.** Four well-structured documents, no vocabulary mismatch,
and 25 chunks means retrieving 5 of them covers a fifth of the corpus — every
configuration finds the answer. Hybrid's advantage shows up only at k=3, and
MMR slightly *hurts* here because there is no redundancy to remove.

The failures at k=1 are the interesting part, and they are all chunk-boundary
problems rather than ranking problems:

- *"How do I stop the same order being created twice if my request retries?"* —
  dense retrieval pulls the runbook's retry section; the idempotency-key answer
  is in the API reference. Hybrid gets the right document, still not the right
  chunk first.
- *"How should webhook signatures be verified?"* — the runbook's
  webhook-*failure* section outranks the API reference's webhook-*signature*
  section.

Both are answered correctly at the default `TOP_K=5`. Header-aware chunking
would likely fix them at k=1; that is the obvious next tuning step.

**To get numbers that mean anything, run this against your own corpus.**
Replace `data/` with real documents, write 20–50 questions in
`eval/questions.yaml` with the document that actually answers each one, and
re-run `make eval`. On a larger corpus with messier documents, the gap between
dense and hybrid widens considerably — that is the environment these techniques
are for.

---

## Multi-tenant service mode

Everything above describes the **local mode**: one person, one FAISS index on
disk. `app/service/` runs the same pipeline as a **multi-tenant service**:

```
 client ──X-API-Key──► FastAPI (ECS service: api)
                         │  auth: SHA-256(key) → tenant      (resolve_api_key, SECURITY DEFINER)
                         │  rate limit: token bucket          (Redis, atomic Lua)
                         │  every query: SET LOCAL app.tenant_id → Row-Level Security
                         │
         upload ─────────┼──► documents + blob (Postgres) ──► RabbitMQ  ingest.jobs
                         │                                         │
                         │                     ECS service: worker ◄┘  chunk → embed → write once
                         │                                         │   fail → ingest.retry.{2s,4s,8s,16s}
                         │                                         └── give up → ingest.dead (DLQ)
                         │
         ask ────────────┴──► pgvector (cosine, HNSW) + BM25 ──► RRF + MMR ──► Gemini ──SSE──► client
```

### Tenant isolation: Row-Level Security, not WHERE clauses

`migrations/001_multi_tenant.sql` puts `tenant_id` on `documents`,
`document_blobs` and `chunks`, enables **and forces** RLS on all three, and
adds one policy per table: `tenant_id = current_tenant_id()`, for reads
(`USING`) and writes (`WITH CHECK`).

- The API and worker connect as `rag_app`, which owns nothing and has no
  `BYPASSRLS`. Owners and superusers skip RLS; the app role cannot.
- The tenant is set per transaction with `set_config('app.tenant_id', …, true)`.
  It dies with the transaction, so a pooled connection never carries one
  request's tenant into the next.
- `current_tenant_id()` is `NULL` when unset, so a forgotten tenant returns
  zero rows instead of everyone's: **isolation fails closed**.
- `rag_app` cannot read `api_keys` or `tenants` at all. Keys are resolved by a
  `SECURITY DEFINER` function that returns a tenant id for a key hash and
  nothing else. Only SHA-256 hashes of keys are stored.
- Another tenant's document id gets a 404, the same as a missing one.

`tests/service/test_rls_isolation.py` checks all of this against a real
PostgreSQL as the app role: cross-tenant reads, writes, moves, updates and
deletes are refused, unset tenant sees nothing, no leakage through a pool of
size one, and hybrid retrieval (including the in-process BM25 cache) never
returns another tenant's chunk. Removing the `ENABLE ROW LEVEL SECURITY` lines
from the migration makes 8 of those tests fail.

### Ingestion: at-least-once delivery, exactly-once effect

Uploads are stored, committed, then published to RabbitMQ; the HTTP call
returns `202` with the document id. Workers consume with a prefetch limit.
Duplicate work is stopped at three points:

1. **Upload**: `UNIQUE (tenant_id, content_hash)` on the SHA-256 of the bytes.
   The same file uploaded twice is one document and one job.
2. **Worker start**: the document row is locked; a document already `ready`
   for that hash is acked and skipped. A redelivered message is a no-op.
3. **Worker write**: old chunks are deleted and new ones inserted in the same
   transaction as the status change, under a re-checked row lock, so two
   workers racing on one job cannot both write.

Failures are routed, never dropped. Transient errors go to a per-delay retry
queue (`x-message-ttl` dead-letters back to the main exchange), doubling each
time up to a cap. One queue per delay, because RabbitMQ only expires messages
at the head of a queue. Permanent errors (no extractable text) and exhausted
retries go to `ingest.dead` with the attempt count and error in headers, and the
document is marked `failed`. `POST /v1/documents/{id}/reprocess` re-queues it.

### Retrieval and streaming

Dense candidates come from pgvector (`<=>` cosine, HNSW index); keyword
candidates from BM25 over the tenant's chunks; both are fused with the same
weighted RRF and MMR as local mode. `/v1/ask/stream` sends `sources` first,
then `token`s, then `done` with a server-measured `ttft_ms`, and a
`Server-Timing: retrieval;dur=…` header.

### Rate limiting

A Redis token bucket per tenant (`tenants.rate_limit_per_min`, burst of 10 s
worth). The read-refill-spend step is one Lua script, so API replicas cannot
both spend the last token, and it uses Redis time, so task clock skew does not
matter. Over the limit returns `429` with `Retry-After`. If Redis is down, the
API logs it and lets requests through rather than failing every request.

### Running it

```bash
make service-up                              # Docker: Postgres+pgvector, RabbitMQ, Redis, API, worker
docker compose -f docker-compose.service.yml run --rm migrate rag-admin create-tenant acme
docker compose -f docker-compose.service.yml run --rm migrate rag-admin issue-key acme   # shown once

curl -H "X-API-Key: rdq_..." -F files=@data/api_reference.md localhost:8000/v1/documents
curl -H "X-API-Key: rdq_..." -H 'Content-Type: application/json' \
     -d '{"question":"When can an order be cancelled?"}' localhost:8000/v1/ask/stream

make service-test                            # whole suite against the real services
make loadtest KEY=rdq_...                    # k6: search latency + time-to-first-token
```

| Method   | Path                              | Purpose                                     |
|----------|-----------------------------------|---------------------------------------------|
| `POST`   | `/v1/documents`                   | Upload; returns 202 and queues ingestion     |
| `GET`    | `/v1/documents`, `/v1/documents/{id}` | Status, chunk count, attempts, last error |
| `POST`   | `/v1/documents/{id}/reprocess`    | Re-queue a failed or stuck document          |
| `DELETE` | `/v1/documents/{id}`              | Remove a document and its chunks             |
| `POST`   | `/v1/search`                      | Retrieval only                               |
| `POST`   | `/v1/ask`, `/v1/ask/stream`       | Cited answer, JSON or SSE                    |
| `GET`    | `/health`, `/ready`               | Liveness, and readiness (database reachable) |

### Deployment

`deploy/ecs/` holds Fargate task definitions for the API, the worker and a
one-off migration task; `.github/workflows/deploy.yml` (manual trigger, AWS
via OIDC) builds the image, pushes to ECR, runs migrations, then rolls both
services. `.github/workflows/ci.yml` runs the full suite against Postgres +
pgvector, Redis and RabbitMQ service containers on every push and PR. See
`deploy/README.md` for the AWS resources it expects (RDS, Amazon MQ,
ElastiCache, Secrets Manager).

### What is verified, and what is not yet

| Claim | Status |
|---|---|
| Per-tenant API keys, RLS isolation | Tested against real PostgreSQL 16 + pgvector |
| Idempotent RabbitMQ ingestion, backoff, DLQ | Tested against real PostgreSQL and RabbitMQ |
| Hybrid pgvector + BM25, SSE streaming | Tested; ran end to end locally (API + worker + broker) |
| Redis rate limiting | Tested against real Redis, including 50 concurrent hits |
| ECS Fargate API + worker, RDS, deploy workflow | Written, **not yet run against an AWS account** |
| Time to first token under 500 ms | k6 script and server-side measurement exist; **not yet measured**. TTFT is mostly the Gemini call, so it depends on the model and region, not only on this code |

### Service-mode limitations

- Raw uploads are stored in Postgres (`bytea`, 20 MB cap). At scale they belong
  in S3, with the row holding the object key.
- Jobs are published after the upload commits. If the broker is unreachable at
  that moment the document stays `queued` until reprocessed; a transactional
  outbox would close that gap.
- BM25 is rebuilt in memory per tenant when the tenant's corpus changes. Fine
  to tens of thousands of chunks per tenant, then it belongs in a search engine.
- With RLS, the tenant filter is applied to HNSW's candidates, so a tiny tenant
  in a huge shared index can get fewer than k results. `hnsw.ef_search` is
  raised to compensate; pgvector 0.8's iterative scans or per-tenant partial
  indexes are the stronger fixes.
- The schema fixes vectors at 384 dimensions (`bge-small-en-v1.5`); a different
  embedding model needs a migration, and the worker refuses to start otherwise.

---

## Configuration

Everything is set in `.env` (see `.env.example`); defaults work without one.

| Variable          | Default                  | Notes                                            |
|-------------------|--------------------------|--------------------------------------------------|
| `GEMINI_API_KEY`  | —                        | Needed only for answering, not for indexing      |
| `MODEL`           | `gemini-3.6-flash`       | Any current Gemini model                          |
| `MAX_TOKENS`      | `8000`                   | Caps thinking + answer together                   |
| `CHUNK_SIZE`      | `900`                    | Characters per chunk                              |
| `CHUNK_OVERLAP`   | `150`                    | Overlap between adjacent chunks                   |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | 384-dim, runs on CPU via ONNX                     |
| `TOP_K`           | `5`                      | Chunks passed to the model                        |
| `FETCH_K`         | `20`                     | Candidates per retriever before fusion            |
| `RETRIEVAL_MODE`  | `hybrid`                 | `hybrid` (vectors + BM25) or `dense`              |
| `DENSE_WEIGHT`    | `0.6`                    | Dense share of the fused rank                     |
| `USE_MMR`         | `true`                   | Diversify results                                 |
| `MMR_LAMBDA`      | `0.5`                    | 1.0 = pure relevance, 0.0 = pure diversity        |

Changing `EMBEDDING_MODEL` or `CHUNK_SIZE` requires `make reindex` — the stored
vectors were produced by the old settings. A dimension mismatch is detected on
load and reported rather than silently returning nonsense.

---

## Why these dependencies

**FastEmbed instead of sentence-transformers.** The usual choice pulls in
PyTorch (~2.5 GB installed). FastEmbed runs the same class of model through ONNX
Runtime for about 200 MB, with no GPU and no CUDA. On a laptop with limited disk
that is the difference between the project running and not running.

**A thin FAISS wrapper instead of a vector-store abstraction.** The store is
~150 lines over raw `faiss` plus a JSON sidecar. That buys exact per-file
deletion (needed for incremental re-ingest), an index that can be inspected in a
text editor, and no dependency on unpickling arbitrary objects at load time.

**The google-genai SDK directly for generation.** LangChain does the document
loading and chunking; the model call itself is explicit, which keeps prompt
shape, streaming, citation parsing and safety-block handling visible instead
of buried in a chain.

**Flat index.** `IndexFlatIP` is exact and needs no training step. Approximate
indexes (IVF, HNSW) only start paying off in the hundreds of thousands of
chunks; below that they add tuning burden and cost recall for nothing.

---

## Project structure

```
app/
  config.py       settings (env-driven, with working defaults)
  loaders.py      PDF / DOCX / MD / TXT → documents with source + page
  ingest.py       chunking, hashing manifest, incremental indexing
  embeddings.py   FastEmbed wrapper, L2-normalised vectors
  vectorstore.py  FAISS index + JSON records, per-file delete, persistence
  retriever.py    dense + BM25, reciprocal rank fusion, MMR
  prompts.py      grounding prompt, context formatting, query condensing
  generation.py   Gemini calls, streaming, citations, safety-block handling
  rag.py          pipeline orchestration + chat session
  cli.py          ingest / ask / chat / search / stats / serve
  api.py          FastAPI: REST + SSE streaming + uploads
web/index.html    single-page chat UI (no build step, no CDN)
eval/             question set + evaluation harness
app/service/       multi-tenant service: API keys, RLS, RabbitMQ worker,
                  Redis rate limiting, pgvector + BM25 retrieval
migrations/       SQL schema and RLS policies
deploy/           ECS Fargate task definitions
loadtest/         k6 script (search latency, time-to-first-token)
tests/            48 local-mode tests + 47 service tests
data/             your documents (four samples included)
storage/          index, manifest, model cache (git-ignored)
```

---

## Testing

```bash
make test          # local-mode tests run anywhere; service tests skip without services
make service-test  # everything, against real Postgres/pgvector, Redis and RabbitMQ
```

The retrieval tests run against a deterministic fake embedder, so they are fast
and do not download a model. The generation tests stub the google-genai SDK
and assert on the request that would be sent, the citation parsing,
safety-block handling, and the credential/quota-error paths.

---

## Known limitations

- **Scanned PDFs are skipped.** Text extraction only; there is no OCR. Pages
  with no extractable text are logged and ignored.
- **English-tuned.** The embedding model and the BM25 tokenizer both assume
  English. A multilingual corpus needs a multilingual embedding model.
- **Chunk boundaries are the main accuracy limit** at k=1 (see Evaluation).
  Header-aware splitting is the next improvement.
- **The BM25 index is rebuilt in memory on load.** Fine to tens of thousands of
  chunks; beyond that it should be persisted or moved to a search engine.
- **Local mode is single-process, single-user.** It has no auth and no
  per-user isolation. For that, use the multi-tenant service mode above.

---

## License

MIT.
