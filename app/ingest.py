"""Ingestion pipeline: discover → load → chunk → embed → index.

Re-running ingest is cheap. A manifest of content hashes lets the pipeline
re-embed only files that were added or edited, and drop chunks for files that
were deleted — embedding a large corpus from scratch on every run is the thing
that makes people stop re-running it.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import Settings
from .embeddings import get_embedder
from .loaders import discover_files, file_fingerprint, load_file
from .vectorstore import ChunkRecord, FaissStore

log = logging.getLogger(__name__)


@dataclass
class IngestReport:
    added: list[str]
    updated: list[str]
    removed: list[str]
    unchanged: list[str]
    chunks_indexed: int
    total_chunks: int

    def summary(self) -> str:
        return (
            f"+{len(self.added)} new, ~{len(self.updated)} updated, "
            f"-{len(self.removed)} removed, ={len(self.unchanged)} unchanged | "
            f"{self.chunks_indexed} chunks embedded, {self.total_chunks} in index"
        )


def _load_manifest(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        log.warning("manifest at %s is corrupt; treating as empty", path)
        return {}


def _save_manifest(path: Path, manifest: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def _splitter(settings: Settings) -> RecursiveCharacterTextSplitter:
    # The separator order matters: split on paragraph boundaries before
    # sentences, and only fall back to characters when a single "word" is
    # longer than the chunk size. Overlap keeps a sentence that straddles a
    # boundary retrievable from either side.
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )


def chunk_file(path: Path, settings: Settings) -> list[ChunkRecord]:
    """Load one file and split it into embeddable chunk records."""
    docs = load_file(path, settings.docs_dir)
    if not docs:
        return []

    splitter = _splitter(settings)
    records: list[ChunkRecord] = []
    for doc in docs:
        for piece in splitter.split_text(doc.page_content):
            text = piece.strip()
            if len(text) < 20:  # headers/page numbers carry no retrievable signal
                continue
            source = doc.metadata.get("source", path.name)
            page = doc.metadata.get("page")
            records.append(
                ChunkRecord(
                    chunk_id=f"{source}::{page or 0}::{len(records)}",
                    text=text,
                    source=source,
                    title=doc.metadata.get("title", path.stem),
                    page=page,
                )
            )
    return records


def ingest(settings: Settings, rebuild: bool = False) -> IngestReport:
    embedder = get_embedder(settings.embedding_model, settings.embedding_cache_dir)

    if rebuild:
        store = FaissStore(embedder.dimension)
        manifest: dict[str, dict] = {}
    else:
        store = FaissStore.load_or_new(settings.index_dir, embedder.dimension)
        manifest = _load_manifest(settings.manifest_path)

    files = discover_files(settings.docs_dir)
    on_disk: dict[str, Path] = {}
    for path in files:
        try:
            key = str(path.relative_to(settings.docs_dir))
        except ValueError:
            key = path.name
        on_disk[key] = path

    added, updated, unchanged = [], [], []
    to_embed: list[Path] = []

    for source, path in on_disk.items():
        digest = file_fingerprint(path)
        previous = manifest.get(source)
        if previous and previous.get("hash") == digest:
            unchanged.append(source)
            continue
        (updated if previous else added).append(source)
        to_embed.append(path)
        manifest[source] = {
            "hash": digest,
            "ingested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }

    removed = [s for s in manifest if s not in on_disk]
    for source in removed:
        manifest.pop(source, None)

    # Changed files get their old chunks dropped before the new ones land,
    # otherwise retrieval would surface both versions.
    stale = set(removed) | set(updated)
    if stale:
        dropped = store.delete_by_sources(stale)
        log.info("dropped %d chunks from %d changed/removed files", dropped, len(stale))

    chunks_indexed = 0
    for path in to_embed:
        records = chunk_file(path, settings)
        if not records:
            continue
        vectors = embedder.embed_documents([r.text for r in records])
        store.add(records, vectors)
        chunks_indexed += len(records)
        log.info("indexed %-40s %3d chunks", path.name, len(records))

    store.save(settings.index_dir)
    manifest_with_counts = {
        source: {**meta, "chunks": sum(1 for r in store.records if r.source == source)}
        for source, meta in manifest.items()
    }
    _save_manifest(settings.manifest_path, manifest_with_counts)

    return IngestReport(
        added=added,
        updated=updated,
        removed=removed,
        unchanged=unchanged,
        chunks_indexed=chunks_indexed,
        total_chunks=len(store),
    )
