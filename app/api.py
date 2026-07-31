"""FastAPI service: REST endpoints plus a small single-page chat UI.

Answers stream over Server-Sent Events. Sources are emitted as the first event,
before the first token, so the UI can show what the answer is grounded in while
it is still being written.
"""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Iterator
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from .config import PROJECT_ROOT, get_settings
from .generation import InsufficientCredits, MissingAPIKey
from .ingest import ingest as run_ingest
from .loaders import SUPPORTED_SUFFIXES
from .rag import EmptyIndex, RAGPipeline
from .retriever import RetrievedChunk

log = logging.getLogger(__name__)

api = FastAPI(
    title="AI Document Q&A Assistant",
    description="Retrieval-Augmented Generation over your own documents.",
    version="1.0.0",
)

pipeline = RAGPipeline()
WEB_DIR = PROJECT_ROOT / "web"


# --- schemas ---------------------------------------------------------


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    k: int | None = Field(None, ge=1, le=20)
    history: list[dict] = Field(default_factory=list)


class SourceOut(BaseModel):
    number: int
    source: str
    page: int | None
    score: float
    matched: str
    excerpt: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceOut]
    cited: list[int]
    model: str
    refused: bool
    usage: dict


def _sources_payload(chunks: list[RetrievedChunk]) -> list[SourceOut]:
    return [
        SourceOut(
            number=number,
            source=chunk.record.source,
            page=chunk.record.page,
            score=round(chunk.score, 5),
            matched=chunk.why(),
            excerpt=chunk.record.text[:400],
        )
        for number, chunk in enumerate(chunks, start=1)
    ]


# --- endpoints -------------------------------------------------------


@api.get("/health")
def health() -> dict:
    return {"status": "ok"}


@api.get("/stats")
def stats() -> dict:
    try:
        info = pipeline.stats()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {
        "chunks": info.chunks,
        "documents": info.sources,
        "sources": info.source_names,
        "embedding_model": info.embedding_model,
        "retrieval_mode": info.retrieval_mode,
    }


@api.post("/search")
def search(request: AskRequest) -> dict:
    """Retrieval only — no LLM call, no token spend."""
    try:
        chunks = pipeline.retrieve(request.question, request.k)
    except EmptyIndex as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"results": [s.model_dump() for s in _sources_payload(chunks)]}


@api.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    try:
        answer = pipeline.ask(request.question, request.k, request.history)
    except EmptyIndex as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (MissingAPIKey, InsufficientCredits) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return AskResponse(
        answer=answer.text,
        sources=_sources_payload(answer.chunks),
        cited=[c.number for c in answer.citations],
        model=answer.model,
        refused=answer.refused,
        usage={
            "input_tokens": answer.input_tokens,
            "output_tokens": answer.output_tokens,
        },
    )


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@api.post("/ask/stream")
def ask_stream(request: AskRequest) -> StreamingResponse:
    """Stream an answer as SSE: `sources` first, then `token`s, then `done`."""
    try:
        chunks, deltas = pipeline.ask_stream(request.question, request.k, request.history)
    except EmptyIndex as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (MissingAPIKey, InsufficientCredits) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    def event_stream() -> Iterator[str]:
        yield _sse("sources", {"sources": [s.model_dump() for s in _sources_payload(chunks)]})
        try:
            for delta in deltas:
                yield _sse("token", {"text": delta})
        except Exception as exc:  # surface mid-stream failures to the client
            log.exception("stream failed")
            yield _sse("error", {"detail": str(exc)})
        yield _sse("done", {})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@api.post("/documents")
async def upload(files: list[UploadFile]) -> dict:
    """Upload documents into the corpus and re-index incrementally."""
    settings = get_settings()
    settings.docs_dir.mkdir(parents=True, exist_ok=True)

    saved, rejected = [], []
    for upload_file in files:
        name = Path(upload_file.filename or "").name  # strip any path components
        if not name or Path(name).suffix.lower() not in SUPPORTED_SUFFIXES:
            rejected.append(upload_file.filename)
            continue
        target = settings.docs_dir / name
        with target.open("wb") as fh:
            shutil.copyfileobj(upload_file.file, fh)
        saved.append(name)

    if not saved:
        raise HTTPException(
            status_code=400,
            detail=f"No supported files. Allowed: {sorted(SUPPORTED_SUFFIXES)}",
        )

    report = run_ingest(settings)
    pipeline.reload()
    return {
        "saved": saved,
        "rejected": rejected,
        "indexed_chunks": report.chunks_indexed,
        "total_chunks": report.total_chunks,
    }


@api.post("/reindex")
def reindex(rebuild: bool = False) -> dict:
    report = run_ingest(get_settings(), rebuild=rebuild)
    pipeline.reload()
    return {
        "added": report.added,
        "updated": report.updated,
        "removed": report.removed,
        "total_chunks": report.total_chunks,
    }


@api.get("/")
def index_page() -> FileResponse:
    page = WEB_DIR / "index.html"
    if not page.exists():
        raise HTTPException(status_code=404, detail="UI not found")
    return FileResponse(page)
