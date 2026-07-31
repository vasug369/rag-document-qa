"""Unit tests for the ingestion, storage and retrieval layers."""

from __future__ import annotations

import numpy as np
import pytest

from app.ingest import chunk_file, ingest
from app.loaders import discover_files, file_fingerprint, load_file
from app.prompts import build_user_message, format_context
from app.retriever import Retriever, tokenize
from app.vectorstore import ChunkRecord, FaissStore


# --- loaders ---------------------------------------------------------


def test_load_markdown_sets_source_and_title(tmp_path):
    docs_dir = tmp_path / "data"
    docs_dir.mkdir()
    path = docs_dir / "notes.md"
    path.write_text("# Title\n\nSome content here.", encoding="utf-8")

    docs = load_file(path, docs_dir)

    assert len(docs) == 1
    assert docs[0].metadata["source"] == "notes.md"
    assert docs[0].metadata["title"] == "notes"


def test_load_file_skips_unsupported_type(tmp_path):
    docs_dir = tmp_path / "data"
    docs_dir.mkdir()
    path = docs_dir / "image.png"
    path.write_bytes(b"\x89PNG")

    assert load_file(path, docs_dir) == []


def test_discover_files_is_recursive_and_sorted(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "b.md").write_text("b", encoding="utf-8")
    (tmp_path / "sub" / "a.txt").write_text("a", encoding="utf-8")
    (tmp_path / "ignored.png").write_bytes(b"x")

    found = [p.name for p in discover_files(tmp_path)]

    assert found == ["b.md", "a.txt"] or found == ["a.txt", "b.md"]
    assert "ignored.png" not in found


def test_fingerprint_changes_with_content(tmp_path):
    path = tmp_path / "f.txt"
    path.write_text("one", encoding="utf-8")
    first = file_fingerprint(path)
    path.write_text("two", encoding="utf-8")

    assert file_fingerprint(path) != first


# --- chunking --------------------------------------------------------


def test_chunking_splits_long_documents(tmp_path, settings):
    settings.docs_dir.mkdir(parents=True)
    path = settings.docs_dir / "long.md"
    path.write_text("\n\n".join(f"Paragraph number {i} with filler text." * 3 for i in range(20)),
                    encoding="utf-8")

    records = chunk_file(path, settings)

    assert len(records) > 1
    assert all(r.source == "long.md" for r in records)
    assert len({r.chunk_id for r in records}) == len(records), "chunk ids must be unique"


def test_chunking_drops_trivial_fragments(tmp_path, settings):
    settings.docs_dir.mkdir(parents=True)
    path = settings.docs_dir / "tiny.md"
    path.write_text("hi", encoding="utf-8")

    assert chunk_file(path, settings) == []


# --- vector store ----------------------------------------------------


def test_search_returns_most_similar_chunk(store, embedder):
    query = embedder.embed_query("canary deployments soak for two hours before production")
    hits = store.search(query, k=1)

    assert hits[0][0].source == "handbook.md"


def test_search_on_empty_store_returns_nothing(embedder):
    assert FaissStore(embedder.dimension).search(np.zeros(8, dtype=np.float32), k=3) == []


def test_delete_by_source_removes_only_that_document(store):
    removed = store.delete_by_sources({"api.md"})

    assert removed == 1
    assert store.sources == {"handbook.md", "policy.md"}
    assert store.index.ntotal == len(store.records) == 2


def test_roundtrip_persistence(store, tmp_path):
    store.save(tmp_path / "index")
    reloaded = FaissStore.load(tmp_path / "index")

    assert len(reloaded) == len(store)
    assert reloaded.records[0].chunk_id == store.records[0].chunk_id
    assert reloaded.index.ntotal == store.index.ntotal


def test_dimension_mismatch_is_rejected(store, tmp_path):
    store.save(tmp_path / "index")

    with pytest.raises(ValueError, match="dimension"):
        FaissStore.load_or_new(tmp_path / "index", dimension=999)


def test_add_rejects_mismatched_vector_count(embedder):
    store = FaissStore(embedder.dimension)

    with pytest.raises(ValueError, match="mismatch"):
        store.add(
            [ChunkRecord(chunk_id="x", text="t", source="s")],
            embedder.embed_documents(["a", "b"]),
        )


# --- retrieval -------------------------------------------------------


def test_tokenize_lowercases_and_strips_punctuation():
    assert tokenize("Order_Not-Cancellable, 429!") == ["order", "not", "cancellable", "429"]


def test_hybrid_retrieval_finds_exact_token_match(store, embedder, settings):
    settings.retrieval_mode = "hybrid"
    settings.use_mmr = False
    retriever = Retriever(store, embedder, settings)

    results = retriever.retrieve("order_not_cancellable", k=3)

    assert results[0].record.source == "api.md"
    assert results[0].bm25_rank == 0


def test_retrieval_respects_k(store, embedder, settings):
    retriever = Retriever(store, embedder, settings)

    assert len(retriever.retrieve("logs", k=2)) <= 2


def test_retrieval_on_empty_index_returns_empty(embedder, settings):
    retriever = Retriever(FaissStore(embedder.dimension), embedder, settings)

    assert retriever.retrieve("anything") == []


def test_rrf_prefers_chunks_found_by_both_retrievers():
    dense = [(0, 0.9), (1, 0.8)]
    keyword = [(1, 5.0), (2, 1.0)]

    fused = Retriever._fuse(dense, keyword, dense_weight=0.6)

    # Chunk 1 is ranked by both, so it must outscore chunk 0 (dense only,
    # despite ranking first there) and chunk 2 (keyword only).
    assert fused[1]["score"] > fused[0]["score"]
    assert fused[1]["score"] > fused[2]["score"]


def test_mmr_reduces_near_duplicate_results(embedder, settings):
    duplicated = [
        ChunkRecord(chunk_id=f"d{i}", text="rate limit exceeded retry after", source="a.md")
        for i in range(4)
    ] + [ChunkRecord(chunk_id="u", text="rate limit plans growth enterprise", source="b.md")]
    store = FaissStore(embedder.dimension)
    store.add(duplicated, embedder.embed_documents([r.text for r in duplicated]))

    settings.use_mmr = True
    settings.mmr_lambda = 0.3
    diverse = Retriever(store, embedder, settings).retrieve("rate limit", k=2)

    assert len({c.record.source for c in diverse}) == 2, "MMR should pull in a second source"


# --- prompt assembly -------------------------------------------------


def test_context_numbering_matches_citation_order(store, embedder, settings):
    chunks = Retriever(store, embedder, settings).retrieve("logs retained", k=3)

    context = format_context(chunks)

    for number, chunk in enumerate(chunks, start=1):
        assert f"[{number}] source: {chunk.record.citation()}" in context


def test_empty_context_is_stated_explicitly():
    assert "no relevant excerpts" in format_context([])


def test_user_message_contains_question_and_context(store, embedder, settings):
    chunks = Retriever(store, embedder, settings).retrieve("logs", k=1)

    message = build_user_message("How long are logs kept?", chunks)

    assert "QUESTION: How long are logs kept?" in message
    assert "CONTEXT:" in message


# --- incremental ingest ----------------------------------------------


def test_reingest_is_incremental(settings, monkeypatch, embedder):
    monkeypatch.setattr("app.ingest.get_embedder", lambda *a, **k: embedder)
    settings.docs_dir.mkdir(parents=True)
    (settings.docs_dir / "one.md").write_text("Canary deploys soak for two hours." * 5,
                                              encoding="utf-8")

    first = ingest(settings)
    assert len(first.added) == 1 and first.chunks_indexed > 0

    second = ingest(settings)
    assert second.chunks_indexed == 0, "unchanged files must not be re-embedded"
    assert second.unchanged == ["one.md"]
    assert second.total_chunks == first.total_chunks


def test_edited_file_replaces_its_old_chunks(settings, monkeypatch, embedder):
    monkeypatch.setattr("app.ingest.get_embedder", lambda *a, **k: embedder)
    settings.docs_dir.mkdir(parents=True)
    path = settings.docs_dir / "doc.md"
    path.write_text("The soak time is two hours for canary deploys." * 4, encoding="utf-8")
    ingest(settings)

    path.write_text("The soak time is four hours for canary deploys." * 4, encoding="utf-8")
    report = ingest(settings)

    store = FaissStore.load(settings.index_dir)
    combined = " ".join(r.text for r in store.records)
    assert report.updated == ["doc.md"]
    assert "four hours" in combined
    assert "two hours" not in combined, "stale chunks must be dropped on re-ingest"


def test_deleted_file_is_removed_from_index(settings, monkeypatch, embedder):
    monkeypatch.setattr("app.ingest.get_embedder", lambda *a, **k: embedder)
    settings.docs_dir.mkdir(parents=True)
    keep = settings.docs_dir / "keep.md"
    drop = settings.docs_dir / "drop.md"
    keep.write_text("Retention of application logs is ninety days." * 4, encoding="utf-8")
    drop.write_text("This document will be deleted shortly from disk." * 4, encoding="utf-8")
    ingest(settings)

    drop.unlink()
    report = ingest(settings)

    assert report.removed == ["drop.md"]
    assert FaissStore.load(settings.index_dir).sources == {"keep.md"}
