"""Prompt construction for grounded answering.

Two rules drive everything here: the model answers *from the supplied context
only*, and every claim carries a citation. A RAG assistant that quietly falls
back on parametric knowledge is worse than useless — it is confidently wrong in
exactly the cases the user cannot check.
"""

from __future__ import annotations

from .retriever import RetrievedChunk

SYSTEM_PROMPT = """You are a document question-answering assistant. You answer \
strictly from the excerpts supplied in the CONTEXT block.

Rules:
1. Use only the context. Do not use outside knowledge, and do not guess.
2. Cite every factual claim with the bracketed number of the excerpt it came \
from, like [2]. Cite multiple sources as [1][3] when a claim draws on several.
3. If the context does not contain the answer, say so plainly: state what is \
missing and, if the context is close, what it does cover. Do not pad the \
response with a partial guess.
4. If excerpts contradict each other, surface the disagreement and cite both \
sides rather than silently picking one.
5. Quote short exact phrases when precise wording matters (definitions, \
figures, clauses). Paraphrase otherwise.

Keep answers focused and concise: lead with the direct answer, then supporting \
detail. Do not restate the question, and do not describe your own process."""


CONDENSE_PROMPT = """Rewrite the user's follow-up into a standalone search query.

Resolve pronouns and implicit references against the conversation, and keep \
every distinguishing term — names, numbers, error codes — since the query feeds \
a keyword-and-vector search. If the follow-up already stands alone, return it \
unchanged.

Return only the rewritten query, with no preamble or quotation marks.

Conversation:
{history}

Follow-up: {question}"""


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Render retrieved chunks as a numbered CONTEXT block.

    The numbering is what the model cites, so it must stay stable between the
    prompt and the citation map built by the caller.
    """
    if not chunks:
        return "CONTEXT:\n(no relevant excerpts were found in the indexed documents)"

    blocks = ["CONTEXT:"]
    for number, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"[{number}] source: {chunk.record.citation()}\n{chunk.record.text}"
        )
    return "\n\n".join(blocks)


def build_user_message(question: str, chunks: list[RetrievedChunk]) -> str:
    return f"{format_context(chunks)}\n\nQUESTION: {question}"


def format_history(history: list[dict], limit: int = 6) -> str:
    """Flatten recent turns for the condensing prompt."""
    recent = history[-limit:]
    lines = [
        f"{'User' if turn['role'] == 'user' else 'Assistant'}: {turn['content']}"
        for turn in recent
    ]
    return "\n".join(lines) if lines else "(no previous turns)"
