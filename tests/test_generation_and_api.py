"""Tests for citation handling, history trimming, and the HTTP layer.

No API calls are made: the generation functions are stubbed, so these tests
cover our own logic rather than Gemini's.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.generation import Answer, Citation, _history_contents, extract_citations
from app.retriever import RetrievedChunk
from app.vectorstore import ChunkRecord


def _chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            record=ChunkRecord(chunk_id="1", text="first excerpt", source="a.md", page=3),
            score=0.9,
            dense_rank=0,
        ),
        RetrievedChunk(
            record=ChunkRecord(chunk_id="2", text="second excerpt", source="b.md"),
            score=0.8,
            bm25_rank=1,
        ),
    ]


# --- citations -------------------------------------------------------


def test_extract_citations_maps_markers_to_sources():
    citations = extract_citations("Deploys soak [1] and roll back [2].", _chunks())

    assert [c.number for c in citations] == [1, 2]
    assert citations[0].source == "a.md"
    assert citations[0].page == 3


def test_extract_citations_deduplicates_repeated_markers():
    citations = extract_citations("See [1]. Also [1] and again [1].", _chunks())

    assert len(citations) == 1


def test_extract_citations_ignores_out_of_range_markers():
    """A hallucinated [7] must not resolve to a real source."""
    assert extract_citations("As shown in [7].", _chunks()) == []


def test_extract_citations_returns_sorted_order():
    citations = extract_citations("Later [2] then earlier [1].", _chunks())

    assert [c.number for c in citations] == [1, 2]


# --- history ---------------------------------------------------------


def test_history_is_trimmed_to_recent_turns():
    history = [
        {"role": "user", "content": f"q{i}"} if i % 2 == 0 else {"role": "assistant", "content": f"a{i}"}
        for i in range(10)
    ]

    trimmed = _history_contents(history, turns=2)

    assert len(trimmed) == 4
    assert trimmed[0]["role"] == "user", "history must start on a user turn"


def test_history_dropping_orphan_assistant_turn():
    history = [
        {"role": "assistant", "content": "dangling"},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a"},
    ]

    trimmed = _history_contents(history, turns=1)

    assert trimmed[0]["role"] == "user"


def test_zero_history_turns_disables_replay():
    history = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]

    assert _history_contents(history, turns=0) == []


def test_history_reshapes_to_gemini_contents_format():
    """Gemini's contents use {role, parts} and "model" instead of "assistant"."""
    history = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a"},
    ]

    contents = _history_contents(history, turns=1)

    assert contents == [
        {"role": "user", "parts": [{"text": "q"}]},
        {"role": "model", "parts": [{"text": "a"}]},
    ]


# --- HTTP ------------------------------------------------------------


def test_health_endpoint():
    from app.api import api

    assert TestClient(api).get("/health").json() == {"status": "ok"}


def test_ask_endpoint_returns_answer_and_sources(monkeypatch):
    from app import api as api_module

    chunks = _chunks()
    monkeypatch.setattr(
        api_module.pipeline,
        "ask",
        lambda question, k=None, history=None: Answer(
            text="Canary soaks for two hours [1].",
            citations=[Citation(number=1, source="a.md", page=3, text="first excerpt")],
            chunks=chunks,
            model="gemini-3.6-flash",
            input_tokens=100,
            output_tokens=20,
        ),
    )

    response = TestClient(api_module.api).post("/ask", json={"question": "soak time?"})
    body = response.json()

    assert response.status_code == 200
    assert body["cited"] == [1]
    assert body["sources"][0]["source"] == "a.md"
    assert body["sources"][0]["page"] == 3
    assert body["usage"]["output_tokens"] == 20


def test_ask_endpoint_rejects_empty_question():
    from app.api import api

    assert TestClient(api).post("/ask", json={"question": ""}).status_code == 422


def test_empty_index_returns_conflict(monkeypatch):
    from app import api as api_module
    from app.rag import EmptyIndex

    def _raise(*args, **kwargs):
        raise EmptyIndex("The index is empty.")

    monkeypatch.setattr(api_module.pipeline, "ask", _raise)

    response = TestClient(api_module.api).post("/ask", json={"question": "hello?"})

    assert response.status_code == 409


def test_stream_endpoint_emits_sources_then_tokens(monkeypatch):
    from app import api as api_module

    chunks = _chunks()
    monkeypatch.setattr(
        api_module.pipeline,
        "ask_stream",
        lambda question, k=None, history=None: (chunks, iter(["Two ", "hours [1]."])),
    )

    with TestClient(api_module.api) as client:
        response = client.post("/ask/stream", json={"question": "soak time?"})
        body = response.text

    assert response.status_code == 200
    assert body.index("event: sources") < body.index("event: token")
    assert "Two " in body
    assert body.rstrip().endswith("data: {}")
