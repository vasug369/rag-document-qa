"""FAISS-backed chunk store with incremental, per-file updates.

The index is a flat inner-product index over L2-normalised vectors, i.e. exact
cosine similarity. Flat is the right default here: it is exact, has no training
step, and stays fast well past the scale a personal document set reaches. The
swap to an approximate index (IVF/HNSW) only pays off in the hundreds of
thousands of chunks.

Chunk records live alongside the index in a JSON sidecar so the store is
inspectable with a text editor, and so a rebuild never depends on unpickling
arbitrary objects.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import faiss
import numpy as np

log = logging.getLogger(__name__)

RECORDS_FILE = "records.json"
INDEX_FILE = "index.faiss"
META_FILE = "meta.json"


@dataclass
class ChunkRecord:
    """One embedded chunk, plus everything needed to cite it."""

    chunk_id: str
    text: str
    source: str
    title: str = ""
    page: int | None = None
    extra: dict = field(default_factory=dict)

    def citation(self) -> str:
        return f"{self.source}, p.{self.page}" if self.page else self.source


class FaissStore:
    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.records: list[ChunkRecord] = []

    # --- mutation -----------------------------------------------------

    def add(self, records: list[ChunkRecord], vectors: np.ndarray) -> None:
        if not records:
            return
        if vectors.shape[0] != len(records):
            raise ValueError(
                f"vector/record count mismatch: {vectors.shape[0]} vs {len(records)}"
            )
        self.index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        self.records.extend(records)

    def delete_by_sources(self, sources: set[str]) -> int:
        """Drop every chunk belonging to the given source files.

        A flat index has no cheap in-place delete that preserves ordering, so
        this rebuilds from the surviving vectors. Reconstruction is exact for
        IndexFlat, so nothing is lost.
        """
        if not sources:
            return 0
        keep = [i for i, r in enumerate(self.records) if r.source not in sources]
        removed = len(self.records) - len(keep)
        if removed == 0:
            return 0

        if keep:
            vectors = np.vstack([self.index.reconstruct(i) for i in keep])
        else:
            vectors = np.zeros((0, self.dimension), dtype=np.float32)

        self.index = faiss.IndexFlatIP(self.dimension)
        if len(keep):
            self.index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        self.records = [self.records[i] for i in keep]
        return removed

    # --- query --------------------------------------------------------

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[ChunkRecord, float]]:
        if len(self.records) == 0:
            return []
        k = min(k, len(self.records))
        scores, indices = self.index.search(
            np.ascontiguousarray(query_vector.reshape(1, -1), dtype=np.float32), k
        )
        hits: list[tuple[ChunkRecord, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx == -1:  # FAISS pads with -1 when fewer than k results exist
                continue
            hits.append((self.records[idx], float(score)))
        return hits

    def vectors_for(self, indices: list[int]) -> np.ndarray:
        if not indices:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return np.vstack([self.index.reconstruct(i) for i in indices])

    def index_of(self, chunk_id: str) -> int | None:
        for i, record in enumerate(self.records):
            if record.chunk_id == chunk_id:
                return i
        return None

    # --- persistence --------------------------------------------------

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / INDEX_FILE))
        (directory / RECORDS_FILE).write_text(
            json.dumps([asdict(r) for r in self.records], ensure_ascii=False),
            encoding="utf-8",
        )
        (directory / META_FILE).write_text(
            json.dumps({"dimension": self.dimension, "count": len(self.records)}),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: Path) -> "FaissStore":
        meta = json.loads((directory / META_FILE).read_text(encoding="utf-8"))
        store = cls(dimension=int(meta["dimension"]))
        store.index = faiss.read_index(str(directory / INDEX_FILE))
        raw = json.loads((directory / RECORDS_FILE).read_text(encoding="utf-8"))
        store.records = [ChunkRecord(**r) for r in raw]
        if store.index.ntotal != len(store.records):
            raise ValueError(
                "index/records out of sync "
                f"({store.index.ntotal} vectors, {len(store.records)} records) — "
                "re-run `ingest --rebuild`"
            )
        return store

    @classmethod
    def load_or_new(cls, directory: Path, dimension: int) -> "FaissStore":
        if (directory / INDEX_FILE).exists() and (directory / META_FILE).exists():
            store = cls.load(directory)
            if store.dimension != dimension:
                raise ValueError(
                    f"existing index has dimension {store.dimension}, embedder "
                    f"produces {dimension}. The embedding model changed — "
                    "re-run `ingest --rebuild`."
                )
            return store
        return cls(dimension)

    @property
    def sources(self) -> set[str]:
        return {r.source for r in self.records}

    def __len__(self) -> int:
        return len(self.records)
