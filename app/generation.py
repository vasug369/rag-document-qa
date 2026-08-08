"""Answer generation via the Gemini API.

Retrieval is handled by LangChain + FAISS; generation talks to Gemini through
the official google-genai SDK directly, which keeps prompt shape, streaming,
citations and safety-block handling explicit rather than buried in a chain
abstraction.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass, field

from google import genai
from google.genai import types
from google.genai.errors import APIError, ClientError

from .config import Settings
from .prompts import CONDENSE_PROMPT, SYSTEM_PROMPT, build_user_message, format_history
from .retriever import RetrievedChunk

log = logging.getLogger(__name__)

CITATION_RE = re.compile(r"\[(\d+)\]")

# finish_reason values Gemini returns when a response was blocked rather than
# completed normally. Anthropic calls this a "refusal"; Gemini calls it a
# safety/policy block, surfaced via finish_reason instead of a distinct field.
_BLOCKED_FINISH_REASONS = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "RECITATION"}


class MissingAPIKey(RuntimeError):
    pass


class InsufficientCredits(RuntimeError):
    """The key is valid but the account has hit its quota/billing limit."""


CREDIT_HELP = (
    "The Gemini API key has hit its quota or billing limit. Check usage at "
    "aistudio.google.com. Indexing and search still work without it."
)

CREDENTIAL_HELP = (
    "Gemini credentials missing or invalid. Set GEMINI_API_KEY in .env."
)


def _as_friendly_error(exc: Exception) -> RuntimeError | None:
    """Translate the API failures a user can actually act on.

    Anything else is left alone — masking real errors behind a friendly
    message makes the next bug much harder to find.
    """
    if isinstance(exc, ClientError):
        if exc.code in (401, 403):
            return MissingAPIKey(CREDENTIAL_HELP)
        if exc.code == 429:
            return InsufficientCredits(CREDIT_HELP)
    return None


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


def _client(settings: Settings) -> genai.Client:
    if not settings.gemini_api_key:
        raise MissingAPIKey(CREDENTIAL_HELP)
    return genai.Client(api_key=settings.gemini_api_key)


def _config(settings: Settings) -> types.GenerateContentConfig:
    return types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        max_output_tokens=settings.max_tokens,
    )


def _history_contents(history: list[dict], turns: int) -> list[dict]:
    """Recent turns, trimmed to whole user/assistant pairs starting with user.

    Reshaped into Gemini's {role, parts} contents format — Gemini uses
    "model" where Anthropic (and our own stored history) uses "assistant".
    """
    recent = history[-(turns * 2) :] if turns > 0 else []
    while recent and recent[0]["role"] != "user":
        recent = recent[1:]
    return [
        {
            "role": "model" if turn["role"] == "assistant" else "user",
            "parts": [{"text": turn["content"]}],
        }
        for turn in recent
    ]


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


def stream_answer(
    question: str,
    chunks: list[RetrievedChunk],
    settings: Settings,
    history: list[dict] | None = None,
) -> Iterator[str]:
    """Yield answer text deltas as they arrive."""
    client = _client(settings)
    contents = _history_contents(history or [], settings.history_turns)
    contents.append(
        {"role": "user", "parts": [{"text": build_user_message(question, chunks)}]}
    )

    try:
        stream = client.models.generate_content_stream(
            model=settings.model, contents=contents, config=_config(settings)
        )
        last_chunk = None
        for chunk in stream:
            if chunk.text:
                yield chunk.text
            last_chunk = chunk
    except (APIError, TypeError) as exc:
        friendly = _as_friendly_error(exc)
        if friendly is None:
            raise
        raise friendly from exc

    finish_reason = _finish_reason(last_chunk)
    if finish_reason in _BLOCKED_FINISH_REASONS:
        yield (
            "\n\n[The request was blocked by a safety filter. "
            "Rephrasing the question usually resolves it.]"
        )


def generate_answer(
    question: str,
    chunks: list[RetrievedChunk],
    settings: Settings,
    history: list[dict] | None = None,
) -> Answer:
    """Non-streaming answer, with citations resolved."""
    client = _client(settings)
    contents = _history_contents(history or [], settings.history_turns)
    contents.append(
        {"role": "user", "parts": [{"text": build_user_message(question, chunks)}]}
    )

    try:
        response = client.models.generate_content(
            model=settings.model, contents=contents, config=_config(settings)
        )
    except (APIError, TypeError) as exc:
        friendly = _as_friendly_error(exc)
        if friendly is None:
            raise
        raise friendly from exc

    # finish_reason must be checked before reading text: a block returns
    # HTTP 200 with empty or partial content, same trap as an Anthropic
    # refusal.
    if _finish_reason(response) in _BLOCKED_FINISH_REASONS:
        return Answer(
            text="The request was blocked by a safety filter.",
            chunks=chunks,
            model=response.model_version or settings.model,
            refused=True,
        )

    text = (response.text or "").strip()
    usage = response.usage_metadata
    return Answer(
        text=text,
        citations=extract_citations(text, chunks),
        chunks=chunks,
        model=response.model_version or settings.model,
        input_tokens=usage.prompt_token_count if usage else 0,
        output_tokens=(usage.candidates_token_count or 0) if usage else 0,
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
        response = client.models.generate_content(
            model=settings.model,
            contents=[{"role": "user", "parts": [{"text": prompt}]}],
            config=types.GenerateContentConfig(max_output_tokens=2000),
        )
        if _finish_reason(response) in _BLOCKED_FINISH_REASONS:
            return question
        return (response.text or "").strip() or question
    except Exception as exc:  # never let query rewriting break the question
        log.warning("condense failed, using raw question: %s", exc)
        return question


def _finish_reason(response) -> str | None:
    """Pull the first candidate's finish_reason as a plain string, if present."""
    if response is None or not getattr(response, "candidates", None):
        return None
    reason = response.candidates[0].finish_reason
    return reason.name if hasattr(reason, "name") else reason
