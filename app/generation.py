"""Answer generation via the Anthropic Messages API.

Retrieval is handled by LangChain + FAISS; generation talks to Claude through
the official SDK directly, which keeps prompt shape, streaming, citations and
refusal handling explicit rather than buried in a chain abstraction.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field

import anthropic

from .config import Settings
from .prompts import CONDENSE_PROMPT, SYSTEM_PROMPT, build_user_message, format_history
from .retriever import RetrievedChunk

log = logging.getLogger(__name__)

CITATION_RE = re.compile(r"\[(\d+)\]")

# Server-side fallbacks re-run a request on another model if a safety
# classifier declines it. If the account lacks the beta we disable it once for
# the process rather than failing every subsequent question.
FALLBACK_BETA = "server-side-fallback-2026-07-01"
_fallbacks_supported = True


class MissingAPIKey(RuntimeError):
    pass


class InsufficientCredits(RuntimeError):
    """The key is valid but the account cannot be billed for the request."""


CREDIT_HELP = (
    "The Anthropic account has no API credit. Add credits under Plans & Billing "
    "at console.anthropic.com. Indexing and search still work without it."
)

CREDENTIAL_HELP = (
    "Anthropic credentials missing or invalid. Set ANTHROPIC_API_KEY in .env, "
    "or run `ant auth login`."
)
# With no resolvable credential the SDK raises a bare TypeError at request
# time — not AuthenticationError — which would otherwise surface as an opaque
# 500 instead of an actionable message.
_AUTH_TYPEERROR = "Could not resolve authentication method"


def _as_friendly_error(exc: Exception) -> RuntimeError | None:
    """Translate the API failures a user can actually act on.

    Anything else is left alone — masking real errors behind a friendly
    message makes the next bug much harder to find.
    """
    if isinstance(exc, anthropic.AuthenticationError):
        return MissingAPIKey(CREDENTIAL_HELP)
    if isinstance(exc, TypeError) and _AUTH_TYPEERROR in str(exc):
        return MissingAPIKey(CREDENTIAL_HELP)
    if isinstance(exc, anthropic.BadRequestError) and "credit balance" in str(exc).lower():
        return InsufficientCredits(CREDIT_HELP)
    return None


def _is_unsupported_beta(exc: anthropic.BadRequestError) -> bool:
    """Distinguish "this account lacks the beta" from every other 400.

    A billing or validation 400 must not be misread as a missing beta, or the
    fallback path gets disabled for the wrong reason and the real cause is
    swallowed.
    """
    text = str(exc).lower()
    return "beta" in text or "fallback" in text


@dataclass
class Citation:
    number: int
    source: str
    page: int | None
    text: str


@dataclass
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    chunks: list[RetrievedChunk] = field(default_factory=list)
    model: str = ""
    refused: bool = False
    input_tokens: int = 0
    output_tokens: int = 0


def _client(settings: Settings) -> anthropic.Anthropic:
    # An unset ANTHROPIC_API_KEY is not necessarily fatal: the SDK also picks up
    # ANTHROPIC_AUTH_TOKEN or an `ant auth login` profile.
    if settings.anthropic_api_key:
        return anthropic.Anthropic(api_key=settings.anthropic_api_key)
    return anthropic.Anthropic()


def _request_kwargs(settings: Settings, effort: str | None = None) -> dict:
    return {
        "model": settings.model,
        "max_tokens": settings.max_tokens,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": effort or settings.effort},
    }


@contextmanager
def _open_stream(client: anthropic.Anthropic, settings: Settings, **kwargs):
    """Open a streaming request, with server-side fallbacks when available.

    ``messages.stream(...)`` only builds a context manager — the HTTP request
    is not sent until ``__enter__``. Entering inside the ``try`` is therefore
    load-bearing: wrapping only the constructor would leave the beta-unsupported
    error to escape, which is exactly what happened before this was fixed.
    """
    global _fallbacks_supported
    with ExitStack() as stack:
        stream = None
        if settings.enable_fallbacks and _fallbacks_supported:
            try:
                stream = stack.enter_context(
                    client.beta.messages.stream(
                        betas=[FALLBACK_BETA], fallbacks="default", **kwargs
                    )
                )
            except anthropic.BadRequestError as exc:
                if not _is_unsupported_beta(exc):
                    raise
                log.warning("server-side fallbacks unavailable, continuing without: %s", exc)
                _fallbacks_supported = False
        if stream is None:
            stream = stack.enter_context(client.messages.stream(**kwargs))
        yield stream


def extract_citations(text: str, chunks: list[RetrievedChunk]) -> list[Citation]:
    """Map the [n] markers the model actually used back to their chunks."""
    citations: list[Citation] = []
    seen: set[int] = set()
    for match in CITATION_RE.finditer(text):
        number = int(match.group(1))
        if number in seen or not (1 <= number <= len(chunks)):
            continue
        seen.add(number)
        record = chunks[number - 1].record
        citations.append(
            Citation(
                number=number,
                source=record.source,
                page=record.page,
                text=record.text[:300],
            )
        )
    return sorted(citations, key=lambda c: c.number)


def _history_messages(history: list[dict], turns: int) -> list[dict]:
    """Recent turns, trimmed to whole user/assistant pairs starting with user."""
    recent = history[-(turns * 2) :] if turns > 0 else []
    while recent and recent[0]["role"] != "user":
        recent = recent[1:]
    return [{"role": t["role"], "content": t["content"]} for t in recent]


def stream_answer(
    question: str,
    chunks: list[RetrievedChunk],
    settings: Settings,
    history: list[dict] | None = None,
) -> Iterator[str]:
    """Yield answer text deltas as they arrive."""
    client = _client(settings)
    messages = _history_messages(history or [], settings.history_turns)
    messages.append({"role": "user", "content": build_user_message(question, chunks)})

    try:
        with _open_stream(
            client,
            settings,
            system=SYSTEM_PROMPT,
            messages=messages,
            **_request_kwargs(settings),
        ) as stream:
            for text in stream.text_stream:
                yield text
            final = stream.get_final_message()
        if final.stop_reason == "refusal":
            yield (
                "\n\n[The request was declined by a safety classifier. "
                "Rephrasing the question usually resolves it.]"
            )
    except (anthropic.APIStatusError, TypeError) as exc:
        friendly = _as_friendly_error(exc)
        if friendly is None:
            raise
        raise friendly from exc


def generate_answer(
    question: str,
    chunks: list[RetrievedChunk],
    settings: Settings,
    history: list[dict] | None = None,
) -> Answer:
    """Non-streaming answer, with citations resolved."""
    client = _client(settings)
    messages = _history_messages(history or [], settings.history_turns)
    messages.append({"role": "user", "content": build_user_message(question, chunks)})

    try:
        with _open_stream(
            client,
            settings,
            system=SYSTEM_PROMPT,
            messages=messages,
            **_request_kwargs(settings),
        ) as stream:
            message = stream.get_final_message()
    except (anthropic.APIStatusError, TypeError) as exc:
        friendly = _as_friendly_error(exc)
        if friendly is None:
            raise
        raise friendly from exc

    # stop_reason must be checked before reading content: a refusal returns
    # HTTP 200 with empty or partial content.
    if message.stop_reason == "refusal":
        return Answer(
            text="The request was declined by a safety classifier.",
            chunks=chunks,
            model=message.model,
            refused=True,
        )

    text = "".join(block.text for block in message.content if block.type == "text")
    return Answer(
        text=text.strip(),
        citations=extract_citations(text, chunks),
        chunks=chunks,
        model=message.model,
        input_tokens=message.usage.input_tokens,
        output_tokens=message.usage.output_tokens,
    )


def condense_question(question: str, history: list[dict], settings: Settings) -> str:
    """Rewrite a follow-up into a standalone query for retrieval.

    "What about the second one?" retrieves nothing useful on its own — the
    search query has to carry the context the pronoun refers to.
    """
    if not history:
        return question

    client = _client(settings)
    prompt = CONDENSE_PROMPT.format(
        history=format_history(history, settings.history_turns), question=question
    )
    try:
        with client.messages.stream(
            model=settings.model,
            max_tokens=2000,
            thinking={"type": "adaptive"},
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            message = stream.get_final_message()
        if message.stop_reason == "refusal":
            return question
        rewritten = "".join(
            block.text for block in message.content if block.type == "text"
        ).strip()
        return rewritten or question
    except Exception as exc:  # never let query rewriting break the question
        log.warning("condense failed, using raw question: %s", exc)
        return question
