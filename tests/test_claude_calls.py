"""Generation-path tests against a stubbed Anthropic SDK.

These do not hit the network. They pin down the things that are ours to get
right: the request we build, how we parse the response into citations, that a
refusal is handled before content is read, and that a missing fallback beta
degrades instead of breaking every subsequent question.
"""

from __future__ import annotations

from types import SimpleNamespace

import anthropic
import httpx
import pytest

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


class FakeStream:
    """Mirrors the SDK: no request is sent until ``__enter__``.

    Raising from the constructor instead would let an error escape any handler
    that wraps only ``__enter__`` — which is exactly the bug this shape caught.
    """

    def __init__(self, message, captured: dict, kwargs: dict, error: Exception | None = None):
        self._message = message
        self._error = error
        captured.update(kwargs)

    def __enter__(self):
        if self._error is not None:
            raise self._error
        return self

    def __exit__(self, *exc):
        return False

    @property
    def text_stream(self):
        for block in self._message.content:
            if block.type == "text":
                for word in block.text.split(" "):
                    yield word + " "

    def get_final_message(self):
        return self._message


def make_message(text: str = "Canary soaks two hours [1].", stop_reason: str = "end_turn"):
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        stop_reason=stop_reason,
        model="claude-opus-5",
        usage=SimpleNamespace(input_tokens=120, output_tokens=25),
    )


def bad_request(message: str) -> anthropic.BadRequestError:
    return anthropic.BadRequestError(
        message,
        response=httpx.Response(
            400, request=httpx.Request("POST", "https://api.anthropic.com")
        ),
        body=None,
    )


class FakeClient:
    """Stands in for anthropic.Anthropic.

    ``beta_error`` is raised when the beta stream is entered, simulating an
    account that cannot use the server-side fallback beta — or any other 400.
    """

    def __init__(self, message, captured: dict, beta_error: Exception | None = None):
        self._message = message
        self.captured = captured
        self.calls = {"beta": 0, "standard": 0}

        def standard_stream(**kwargs):
            self.calls["standard"] += 1
            return FakeStream(self._message, captured, kwargs)

        def beta_stream(**kwargs):
            self.calls["beta"] += 1
            return FakeStream(self._message, captured, kwargs, error=beta_error)

        self.messages = SimpleNamespace(stream=standard_stream)
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=beta_stream))


@pytest.fixture(autouse=True)
def reset_fallback_flag():
    """The downgrade is process-wide, so tests must not leak it into each other."""
    generation._fallbacks_supported = True
    yield
    generation._fallbacks_supported = True


@pytest.fixture
def settings() -> Settings:
    return Settings(anthropic_api_key="test-key", effort="medium", model="claude-opus-5")


def _install(
    monkeypatch, message, beta_error: Exception | None = None
) -> tuple[FakeClient, dict]:
    captured: dict = {}
    client = FakeClient(message, captured, beta_error=beta_error)
    monkeypatch.setattr(generation, "_client", lambda settings: client)
    return client, captured


# --- request shape ---------------------------------------------------


def test_request_uses_configured_model_and_effort(monkeypatch, settings):
    _, captured = _install(monkeypatch, make_message())

    generate_answer("How long is the soak?", _chunks(), settings)

    assert captured["model"] == "claude-opus-5"
    assert captured["thinking"] == {"type": "adaptive"}
    assert captured["output_config"] == {"effort": "medium"}
    assert captured["max_tokens"] == settings.max_tokens


def test_retrieved_context_and_question_reach_the_prompt(monkeypatch, settings):
    _, captured = _install(monkeypatch, make_message())

    generate_answer("How long is the soak?", _chunks(), settings)

    user_message = captured["messages"][-1]["content"]
    assert "Canary soaks for 2 hours" in user_message
    assert "QUESTION: How long is the soak?" in user_message
    assert "strictly from the excerpts" in captured["system"]


def test_history_is_replayed_before_the_new_question(monkeypatch, settings):
    _, captured = _install(monkeypatch, make_message())
    history = [
        {"role": "user", "content": "earlier question"},
        {"role": "assistant", "content": "earlier answer"},
    ]

    generate_answer("follow-up", _chunks(), settings, history)

    roles = [m["role"] for m in captured["messages"]]
    assert roles == ["user", "assistant", "user"]
    assert captured["messages"][0]["content"] == "earlier question"


# --- response handling -----------------------------------------------


def test_answer_text_and_citations_are_parsed(monkeypatch, settings):
    _install(monkeypatch, make_message())

    answer = generate_answer("How long is the soak?", _chunks(), settings)

    assert answer.text == "Canary soaks two hours [1]."
    assert [c.source for c in answer.citations] == ["handbook.md"]
    assert answer.citations[0].page == 2
    assert answer.input_tokens == 120 and answer.output_tokens == 25


def test_refusal_is_detected_before_reading_content(monkeypatch, settings):
    """A refusal returns HTTP 200 with empty content — it must not be treated
    as a normal answer."""
    refused = SimpleNamespace(
        content=[],
        stop_reason="refusal",
        model="claude-opus-5",
        usage=SimpleNamespace(input_tokens=10, output_tokens=0),
    )
    _install(monkeypatch, refused)

    answer = generate_answer("anything", _chunks(), settings)

    assert answer.refused is True
    assert isinstance(answer, Answer)


def test_streaming_yields_incremental_text(monkeypatch, settings):
    _install(monkeypatch, make_message())

    deltas = list(stream_answer("How long is the soak?", _chunks(), settings))

    assert len(deltas) > 1, "streaming should emit more than one chunk"
    assert "".join(deltas).strip() == "Canary soaks two hours [1]."


# --- fallback degradation --------------------------------------------


def test_fallbacks_are_requested_when_enabled(monkeypatch, settings):
    client, captured = _install(monkeypatch, make_message())

    generate_answer("q", _chunks(), settings)

    assert client.calls["beta"] == 1
    assert captured["fallbacks"] == "default"


def test_unsupported_fallback_beta_degrades_once(monkeypatch, settings):
    """The 400 arrives on __enter__, not on the call that builds the stream."""
    client, _ = _install(
        monkeypatch, make_message(), beta_error=bad_request("unsupported beta: fallbacks")
    )

    first = generate_answer("q", _chunks(), settings)
    second = generate_answer("q again", _chunks(), settings)

    assert first.text and second.text, "answers must still be produced"
    assert client.calls["beta"] == 1, "the beta must not be retried on every call"
    assert client.calls["standard"] == 2


def test_billing_failure_is_reported_clearly(monkeypatch, settings):
    """A no-credit 400 must not be mistaken for a missing beta."""
    client, _ = _install(
        monkeypatch,
        make_message(),
        beta_error=bad_request(
            "Your credit balance is too low to access the Anthropic API."
        ),
    )

    with pytest.raises(generation.InsufficientCredits, match="credit"):
        generate_answer("q", _chunks(), settings)

    assert client.calls["standard"] == 0, "a billing error must not silently retry"
    assert generation._fallbacks_supported is True, "fallbacks must stay enabled"


def test_unrelated_bad_request_propagates(monkeypatch, settings):
    _install(monkeypatch, make_message(), beta_error=bad_request("messages: too long"))

    with pytest.raises(anthropic.BadRequestError, match="too long"):
        generate_answer("q", _chunks(), settings)


def test_fallbacks_can_be_disabled_by_config(monkeypatch):
    settings = Settings(anthropic_api_key="k", enable_fallbacks=False)
    client, _ = _install(monkeypatch, make_message())

    generate_answer("q", _chunks(), settings)

    assert client.calls["beta"] == 0
    assert client.calls["standard"] == 1


# --- credentials ------------------------------------------------------


def test_missing_credentials_raise_a_clear_error(monkeypatch, settings):
    def _raise(**kwargs):
        raise anthropic.AuthenticationError(
            "no key",
            response=httpx.Response(
                401, request=httpx.Request("POST", "https://api.anthropic.com")
            ),
            body=None,
        )

    client = SimpleNamespace(
        messages=SimpleNamespace(stream=_raise),
        beta=SimpleNamespace(messages=SimpleNamespace(stream=_raise)),
    )
    monkeypatch.setattr(generation, "_client", lambda settings: client)

    with pytest.raises(generation.MissingAPIKey, match="ANTHROPIC_API_KEY"):
        generate_answer("q", _chunks(), settings)


def test_unresolvable_credentials_typeerror_is_translated(monkeypatch, settings):
    """With no key at all the SDK raises a bare TypeError at request time.

    Left unhandled that surfaces as an opaque 500; it must become the same
    actionable message as a rejected key.
    """

    def _raise(**kwargs):
        raise TypeError(
            "Could not resolve authentication method. Expected one of api_key, "
            "auth_token, or credentials to be set."
        )

    client = SimpleNamespace(
        messages=SimpleNamespace(stream=_raise),
        beta=SimpleNamespace(messages=SimpleNamespace(stream=_raise)),
    )
    monkeypatch.setattr(generation, "_client", lambda settings: client)

    with pytest.raises(generation.MissingAPIKey, match="ANTHROPIC_API_KEY"):
        generate_answer("q", _chunks(), settings)


def test_unrelated_typeerror_is_not_swallowed(monkeypatch, settings):
    """Only the credential TypeError is translated — real bugs must surface."""

    def _raise(**kwargs):
        raise TypeError("stream() got an unexpected keyword argument 'foo'")

    client = SimpleNamespace(
        messages=SimpleNamespace(stream=_raise),
        beta=SimpleNamespace(messages=SimpleNamespace(stream=_raise)),
    )
    monkeypatch.setattr(generation, "_client", lambda settings: client)

    with pytest.raises(TypeError, match="unexpected keyword"):
        generate_answer("q", _chunks(), settings)
