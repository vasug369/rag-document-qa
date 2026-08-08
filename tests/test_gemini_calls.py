"""Generation-path tests against a stubbed google-genai SDK.

These do not hit the network. They pin down the things that are ours to get
right: the request we build, how we parse the response into citations, that a
safety block is handled before content is read, and the credential/quota
error paths.

This replaces test_claude_calls.py — the project's answer generation moved
from the Anthropic API to Gemini. Three tests from that file had no port:
Anthropic's server-side model-fallback beta (retry on another model when a
safety classifier declines) and its bare-TypeError-on-missing-credentials
quirk are both SDK-specific behaviours with no Gemini equivalent, not gaps in
this file's coverage of Gemini itself.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from google.genai.errors import ClientError

from app import generation
from app.config import Settings
from app.generation import Answer, generate_answer, stream_answer
from app.retriever import RetrievedChunk
from app.vectorstore import ChunkRecord


def _chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            record=ChunkRecord(
                chunk_id="1",
                text="Canary soaks for 2 hours before production.",
                source="handbook.md",
                page=2,
            ),
            score=0.9,
        )
    ]


def make_response(
    text: str = "Canary soaks two hours [1].",
    finish_reason: str = "STOP",
    model_version: str = "gemini-3.6-flash",
    prompt_tokens: int = 120,
    output_tokens: int = 25,
):
    return SimpleNamespace(
        text=text,
        candidates=[SimpleNamespace(finish_reason=finish_reason)],
        model_version=model_version,
        usage_metadata=SimpleNamespace(
            prompt_token_count=prompt_tokens, candidates_token_count=output_tokens
        ),
    )


def make_stream_chunks(words: list[str], finish_reason: str = "STOP"):
    """Mirrors the SDK: text arrives across chunks, finish_reason on the last."""
    chunks = [
        SimpleNamespace(text=w, candidates=[SimpleNamespace(finish_reason=None)])
        for w in words
    ]
    chunks.append(SimpleNamespace(text="", candidates=[SimpleNamespace(finish_reason=finish_reason)]))
    return chunks


class FakeClient:
    """Stands in for genai.Client."""

    def __init__(self, response=None, stream_chunks=None, error: Exception | None = None):
        self._response = response
        self._stream_chunks = stream_chunks
        self._error = error
        self.captured: dict = {}
        self.calls = 0
        self.models = SimpleNamespace(
            generate_content=self._generate_content,
            generate_content_stream=self._generate_content_stream,
        )

    def _generate_content(self, model, contents, config):
        self.calls += 1
        self.captured.update(model=model, contents=contents, config=config)
        if self._error is not None:
            raise self._error
        return self._response

    def _generate_content_stream(self, model, contents, config):
        self.calls += 1
        self.captured.update(model=model, contents=contents, config=config)
        if self._error is not None:
            raise self._error
        return iter(self._stream_chunks)


@pytest.fixture
def settings() -> Settings:
    return Settings(gemini_api_key="test-key", model="gemini-3.6-flash")


def _install(monkeypatch, **kwargs) -> FakeClient:
    client = FakeClient(**kwargs)
    monkeypatch.setattr(generation, "_client", lambda settings: client)
    return client


# --- request shape ---------------------------------------------------


def test_request_uses_configured_model(monkeypatch, settings):
    client = _install(monkeypatch, response=make_response())

    generate_answer("How long is the soak?", _chunks(), settings)

    assert client.captured["model"] == "gemini-3.6-flash"
    assert client.captured["config"].max_output_tokens == settings.max_tokens


def test_retrieved_context_and_question_reach_the_prompt(monkeypatch, settings):
    client = _install(monkeypatch, response=make_response())

    generate_answer("How long is the soak?", _chunks(), settings)

    user_message = client.captured["contents"][-1]["parts"][0]["text"]
    assert "Canary soaks for 2 hours" in user_message
    assert "QUESTION: How long is the soak?" in user_message
    assert "strictly from the excerpts" in client.captured["config"].system_instruction


def test_history_is_replayed_before_the_new_question(monkeypatch, settings):
    client = _install(monkeypatch, response=make_response())
    history = [
        {"role": "user", "content": "earlier question"},
        {"role": "assistant", "content": "earlier answer"},
    ]

    generate_answer("follow-up", _chunks(), settings, history)

    contents = client.captured["contents"]
    roles = [c["role"] for c in contents]
    # Gemini uses "model" where our stored history uses "assistant".
    assert roles == ["user", "model", "user"]
    assert contents[0]["parts"][0]["text"] == "earlier question"


# --- response handling -----------------------------------------------


def test_answer_text_and_citations_are_parsed(monkeypatch, settings):
    _install(monkeypatch, response=make_response())

    answer = generate_answer("How long is the soak?", _chunks(), settings)

    assert answer.text == "Canary soaks two hours [1]."
    assert [c.source for c in answer.citations] == ["handbook.md"]
    assert answer.citations[0].page == 2
    assert answer.input_tokens == 120 and answer.output_tokens == 25


def test_safety_block_is_detected_before_reading_content(monkeypatch, settings):
    """A block still returns a response object — it must not be treated as
    a normal answer just because there was no exception."""
    _install(monkeypatch, response=make_response(text="", finish_reason="SAFETY"))

    answer = generate_answer("anything", _chunks(), settings)

    assert answer.refused is True
    assert isinstance(answer, Answer)


def test_streaming_yields_incremental_text(monkeypatch, settings):
    _install(
        monkeypatch,
        stream_chunks=make_stream_chunks(["Canary ", "soaks ", "two ", "hours ", "[1]."]),
    )

    deltas = list(stream_answer("How long is the soak?", _chunks(), settings))

    assert len(deltas) > 1, "streaming should emit more than one chunk"
    assert "".join(deltas).strip() == "Canary soaks two hours [1]."


def test_streaming_appends_notice_on_safety_block(monkeypatch, settings):
    _install(
        monkeypatch,
        stream_chunks=make_stream_chunks(["Partial answer "], finish_reason="SAFETY"),
    )

    text = "".join(stream_answer("anything", _chunks(), settings))

    assert "blocked by a safety filter" in text


# --- credentials and quota --------------------------------------------


def test_missing_key_raises_before_any_request(settings):
    settings = Settings(gemini_api_key=None)

    with pytest.raises(generation.MissingAPIKey, match="GEMINI_API_KEY"):
        generate_answer("q", _chunks(), settings)


def test_invalid_key_is_reported_clearly(monkeypatch, settings):
    _install(
        monkeypatch,
        error=ClientError(401, {"error": {"message": "invalid api key"}}),
    )

    with pytest.raises(generation.MissingAPIKey, match="GEMINI_API_KEY"):
        generate_answer("q", _chunks(), settings)


def test_quota_failure_is_reported_clearly(monkeypatch, settings):
    _install(
        monkeypatch,
        error=ClientError(429, {"error": {"message": "quota exceeded"}}),
    )

    with pytest.raises(generation.InsufficientCredits, match="quota"):
        generate_answer("q", _chunks(), settings)


def test_unrelated_client_error_propagates(monkeypatch, settings):
    """A 400 (e.g. malformed request) is ours to fix, not to hide."""
    _install(
        monkeypatch,
        error=ClientError(400, {"error": {"message": "contents: too long"}}),
    )

    with pytest.raises(ClientError, match="too long"):
        generate_answer("q", _chunks(), settings)
