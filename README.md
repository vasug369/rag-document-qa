# AI Document Q&A Assistant (RAG Chatbot)

Ask questions about your own documents and get answers that are grounded in
them, with a citation on every claim. PDFs, Word files, Markdown and plain text
go in; a cited answer comes out.

Built with **LangChain** (loading and chunking), **FAISS** (vector search),
**FastEmbed/ONNX** (embeddings, CPU-only) and **Claude** (answer generation).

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
                             Claude ◄── grounded prompt + numbered context
                                                    │
                                                    ▼
                                    answer with [n] citations → source, page
                  └────────────────────────────────────────────────────────┘
```

---

## Quickstart

```bash
cd /mnt/shared/rag_project

make install                  # venv + dependencies + .env
# put your documents in data/  (four sample docs are already there)
make ingest                   # builds the index — no API key needed

make search Q="how do I roll back the orders service"   # retrieval only, free
make chat                     # conversational Q&A  (needs an API key)
make serve                    # web UI at http://127.0.0.1:8000
```

Only answer *generation* needs an Anthropic API key. Ingestion and retrieval run
entirely locally, so you can index and search documents offline and for free.

Add your key to `.env`:

```
ANTHROPIC_API_KEY=sk-ant-...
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
make eval-answers      # also generates answers and has Claude grade them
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

## Configuration

Everything is set in `.env` (see `.env.example`); defaults work without one.

| Variable          | Default                  | Notes                                            |
|-------------------|--------------------------|--------------------------------------------------|
| `ANTHROPIC_API_KEY` | —                      | Needed only for answering, not for indexing      |
| `MODEL`           | `claude-opus-5`          | Any current Claude model                          |
| `EFFORT`          | `medium`                 | `low`…`max` — reasoning depth vs cost and latency |
| `MAX_TOKENS`      | `8000`                   | Caps thinking + answer together                   |
| `ENABLE_FALLBACKS`| `true`                   | Retry on another model if a classifier declines   |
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

**The Anthropic SDK directly for generation.** LangChain does the document
loading and chunking; the model call itself is explicit, which keeps prompt
shape, streaming, citation parsing and refusal handling visible instead of
buried in a chain.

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
  generation.py   Anthropic calls, streaming, citations, refusal handling
  rag.py          pipeline orchestration + chat session
  cli.py          ingest / ask / chat / search / stats / serve
  api.py          FastAPI: REST + SSE streaming + uploads
web/index.html    single-page chat UI (no build step, no CDN)
eval/             question set + evaluation harness
tests/            48 tests, no network calls
data/             your documents (four samples included)
storage/          index, manifest, model cache (git-ignored)
```

---

## Testing

```bash
make test     # 48 tests, ~0.5s, no API key or network required
```

The retrieval tests run against a deterministic fake embedder, so they are fast
and do not download a model. The generation tests stub the Anthropic SDK and
assert on the request that would be sent, the citation parsing, refusal
handling, and the credential-error paths.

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
- **Single-process, single-user.** There is no auth on the API, no request
  queueing, and no per-user document isolation. It is a local tool, not a
  multi-tenant service.

---

## License

MIT.
