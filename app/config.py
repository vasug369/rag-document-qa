"""Central configuration, loaded from environment / .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- paths ---
    docs_dir: Path = PROJECT_ROOT / "data"
    storage_dir: Path = PROJECT_ROOT / "storage"

    # --- chunking ---
    chunk_size: int = 900
    chunk_overlap: int = 150

    # --- embeddings ---
    # fastembed runs ONNX on CPU: no torch, ~130 MB model, works offline once cached.
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_cache_dir: Path = PROJECT_ROOT / "storage" / "models"

    # --- retrieval ---
    top_k: int = 5
    # Candidates pulled from each retriever before fusion/reranking.
    fetch_k: int = 20
    # "dense" = FAISS only, "hybrid" = FAISS + BM25 keyword fusion.
    retrieval_mode: str = "hybrid"
    # Weight of the dense retriever in hybrid mode (BM25 gets 1 - this).
    dense_weight: float = 0.6
    # Maximal Marginal Relevance trades a little relevance for less redundancy.
    use_mmr: bool = True
    mmr_lambda: float = 0.5

    # --- generation ---
    gemini_api_key: str | None = None
    # Pinned to a concrete model, not the "-latest" alias: reproducible
    # behaviour matters more here than picking up a silent model swap.
    model: str = "gemini-3.6-flash"
    # Gemini's flash-tier models reason internally before emitting visible
    # text (billed as thoughts_token_count) and count that against the same
    # budget as the answer itself — this has to stay generous or a request
    # can exhaust its budget on thinking and return empty text.
    max_tokens: int = 8000
    # Number of previous turns replayed into a chat request.
    history_turns: int = 6

    # --- api ---
    api_host: str = "127.0.0.1"
    api_port: int = 8000

    @property
    def index_dir(self) -> Path:
        return self.storage_dir / "faiss_index"

    @property
    def manifest_path(self) -> Path:
        return self.storage_dir / "manifest.json"


@lru_cache
def get_settings() -> Settings:
    return Settings()
