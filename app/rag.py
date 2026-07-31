"""Orchestration: retrieve → ground → answer, for both one-shot and chat use."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass

from .config import Settings, get_settings
from .generation import Answer, condense_question, generate_answer, stream_answer
from .retriever import RetrievedChunk, build_retriever

log = logging.getLogger(__name__)


class EmptyIndex(RuntimeError):
    """Raised when a question arrives before anything has been ingested."""


@dataclass
class Stats:
    chunks: int
    sources: int
    source_names: list[str]
    embedding_model: str
    retrieval_mode: str


class RAGPipeline:
    """Holds the loaded index and answers questions against it."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._retriever = None

    @property
    def retriever(self):
        if self._retriever is None:
            self._retriever = build_retriever(self.settings)
        return self._retriever

    def reload(self) -> None:
        """Pick up a freshly written index without restarting the process."""
        self._retriever = None

    def _require_index(self) -> None:
        if len(self.retriever.store) == 0:
            raise EmptyIndex(
                "The index is empty. Add documents to "
                f"{self.settings.docs_dir} and run `rag ingest`."
            )

    def retrieve(self, question: str, k: int | None = None) -> list[RetrievedChunk]:
        self._require_index()
        return self.retriever.retrieve(question, k)

    def ask(
        self,
        question: str,
        k: int | None = None,
        history: list[dict] | None = None,
    ) -> Answer:
        chunks = self.retrieve(question, k)
        return generate_answer(question, chunks, self.settings, history)

    def ask_stream(
        self,
        question: str,
        k: int | None = None,
        history: list[dict] | None = None,
    ) -> tuple[list[RetrievedChunk], Iterator[str]]:
        """Return the retrieved chunks up front, then the answer stream.

        Handing back the sources before the first token lets a UI render
        citations while the answer is still being written.
        """
        chunks = self.retrieve(question, k)
        return chunks, stream_answer(question, chunks, self.settings, history)

    def stats(self) -> Stats:
        store = self.retriever.store
        return Stats(
            chunks=len(store),
            sources=len(store.sources),
            source_names=sorted(store.sources),
            embedding_model=self.settings.embedding_model,
            retrieval_mode=self.settings.retrieval_mode,
        )


class ChatSession:
    """Multi-turn wrapper: rewrites follow-ups, then answers with history."""

    def __init__(self, pipeline: RAGPipeline) -> None:
        self.pipeline = pipeline
        self.history: list[dict] = []

    def search_query_for(self, question: str) -> str:
        if not self.history:
            return question
        return condense_question(question, self.history, self.pipeline.settings)

    def ask(self, question: str, k: int | None = None) -> Answer:
        query = self.search_query_for(question)
        chunks = self.pipeline.retrieve(query, k)
        answer = generate_answer(question, chunks, self.pipeline.settings, self.history)
        self.record(question, answer.text)
        return answer

    def ask_stream(
        self, question: str, k: int | None = None
    ) -> tuple[list[RetrievedChunk], Iterator[str]]:
        query = self.search_query_for(question)
        chunks = self.pipeline.retrieve(query, k)
        stream = stream_answer(question, chunks, self.pipeline.settings, self.history)
        return chunks, stream

    def record(self, question: str, answer: str) -> None:
        self.history.append({"role": "user", "content": question})
        self.history.append({"role": "assistant", "content": answer})

    def reset(self) -> None:
        self.history.clear()
