"""Measure retrieval quality, and optionally answer quality.

Any claim about a RAG system "improving relevance by N%" is only worth as much
as the harness behind it. This one compares retrieval configurations on the same
question set and reports the delta, so the number is reproducible rather than
asserted.

    python -m eval.run_eval                 # retrieval metrics only (no API calls)
    python -m eval.run_eval --answers       # also generate + judge answers

Metrics
    hit@k    fraction of questions where the correct document appears in top-k
    MRR      mean reciprocal rank of the first chunk from the correct document
    keyword  fraction of expected answer keywords present in retrieved text —
             the closest cheap proxy for "could the model actually answer?"
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import dataclass
from pathlib import Path

import yaml
from rich.console import Console
from rich.table import Table

from app.config import get_settings
from app.embeddings import get_embedder
from app.retriever import Retriever
from app.vectorstore import FaissStore

console = Console()
EVAL_DIR = Path(__file__).resolve().parent


@dataclass
class Result:
    name: str
    # keyed by k
    hit: dict[int, float]
    keyword_recall: dict[int, float]
    mrr: float
    per_kind: dict[str, float]


def load_questions(path: Path) -> list[dict]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _score_question(chunks, item: dict) -> tuple[float, float, float, dict]:
    """Return (hit, reciprocal rank, keyword recall, detail row) for one question."""
    sources = [c.record.source for c in chunks]
    expected = item["expected_source"]

    hit = expected in sources
    rank = sources.index(expected) + 1 if hit else 0

    haystack = " ".join(c.record.text for c in chunks).lower()
    wanted = [w.lower() for w in item.get("expected_keywords", [])]
    found = [w for w in wanted if w in haystack]
    keyword = len(found) / len(wanted) if wanted else 1.0

    detail = {
        "question": item["question"],
        "expected": expected,
        "hit": hit,
        "rank": rank,
        "keyword_recall": round(keyword, 3),
        "missing_keywords": [w for w in wanted if w not in found],
        "retrieved": sources,
    }
    return (1.0 if hit else 0.0), (1.0 / rank if rank else 0.0), keyword, detail


def evaluate_config(
    name: str,
    settings,
    store: FaissStore,
    embedder,
    questions: list[dict],
    k_values: list[int],
) -> tuple[Result, list[dict]]:
    """Evaluate one configuration at every k.

    Each k is retrieved separately rather than sliced from the largest run:
    MMR selects a different set for k=3 than the first three of a k=5 run, so
    slicing would quietly measure the wrong thing.
    """
    retriever = Retriever(store, embedder, settings)
    hits: dict[int, list[float]] = {k: [] for k in k_values}
    keywords: dict[int, list[float]] = {k: [] for k in k_values}
    reciprocal_ranks: list[float] = []
    by_kind: dict[str, list[float]] = {}
    # Rows are kept per k: the interesting failures happen at small k, so
    # recording only the largest k would hide every case worth debugging.
    rows: dict[int, list[dict]] = {k: [] for k in k_values}
    primary = max(k_values)

    for item in questions:
        for k in k_values:
            chunks = retriever.retrieve(item["question"], k)
            hit, reciprocal, keyword, detail = _score_question(chunks, item)
            hits[k].append(hit)
            keywords[k].append(keyword)
            rows[k].append(detail)
            if k == primary:
                reciprocal_ranks.append(reciprocal)
                by_kind.setdefault(item.get("kind", "unspecified"), []).append(hit)

    result = Result(
        name=name,
        hit={k: statistics.mean(v) for k, v in hits.items()},
        keyword_recall={k: statistics.mean(v) for k, v in keywords.items()},
        mrr=statistics.mean(reciprocal_ranks),
        per_kind={kind: statistics.mean(v) for kind, v in sorted(by_kind.items())},
    )
    return result, rows


def judge_answers(questions: list[dict], settings, k: int) -> dict:
    """Generate answers and have Claude grade them against the retrieved context.

    A separate judging call is not a rigorous benchmark, but it catches the
    failures that retrieval metrics miss: correct chunks retrieved, wrong answer
    written; answers with no citations; hallucinated specifics.
    """
    import anthropic

    from app.generation import generate_answer
    from app.rag import RAGPipeline

    pipeline = RAGPipeline(settings)
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key or None)

    rubric = (
        "You are grading a document question-answering system.\n"
        "Given the CONTEXT the system retrieved, the QUESTION, and its ANSWER, "
        "score 1-5 on each axis and reply with JSON only:\n"
        '{"groundedness": n, "relevance": n, "note": "one short sentence"}\n'
        "groundedness: 5 = every claim is supported by the context, "
        "1 = mostly unsupported or invented.\n"
        "relevance: 5 = directly answers the question, 1 = does not address it.\n"
        "An answer that correctly says the context lacks the information scores "
        "5 on both."
    )

    scores = {"groundedness": [], "relevance": []}
    cited = 0
    details = []

    for item in questions:
        chunks = pipeline.retrieve(item["question"], k)
        answer = generate_answer(item["question"], chunks, settings)
        if answer.citations:
            cited += 1

        context = "\n\n".join(
            f"[{i}] {c.record.citation()}\n{c.record.text}"
            for i, c in enumerate(chunks, start=1)
        )
        with client.messages.stream(
            model=settings.model,
            max_tokens=2000,
            thinking={"type": "adaptive"},
            output_config={"effort": "low"},
            system=rubric,
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"CONTEXT:\n{context}\n\nQUESTION: {item['question']}\n\n"
                        f"ANSWER: {answer.text}"
                    ),
                }
            ],
        ) as stream:
            verdict = stream.get_final_message()

        text = "".join(b.text for b in verdict.content if b.type == "text")
        try:
            start, end = text.find("{"), text.rfind("}") + 1
            parsed = json.loads(text[start:end])
            scores["groundedness"].append(float(parsed["groundedness"]))
            scores["relevance"].append(float(parsed["relevance"]))
            details.append({"question": item["question"], **parsed})
        except (ValueError, KeyError):
            console.print(f"[yellow]unparseable judgement for: {item['question']}[/yellow]")

    return {
        "groundedness": statistics.mean(scores["groundedness"]) if scores["groundedness"] else 0,
        "relevance": statistics.mean(scores["relevance"]) if scores["relevance"] else 0,
        "citation_rate": cited / len(questions) if questions else 0,
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline.")
    parser.add_argument("--questions", type=Path, default=EVAL_DIR / "questions.yaml")
    parser.add_argument("--k", type=int, default=5, help="Primary k (used for MRR and answers).")
    parser.add_argument(
        "--k-values",
        type=int,
        nargs="+",
        default=None,
        help="k values to report (default: 1 3 and the primary k).",
    )
    parser.add_argument("--answers", action="store_true", help="Also grade answers (uses the API).")
    parser.add_argument("--out", type=Path, default=EVAL_DIR / "results.json")
    args = parser.parse_args()

    k_values = sorted(set(args.k_values or [1, 3, args.k]))

    settings = get_settings()
    questions = load_questions(args.questions)
    embedder = get_embedder(settings.embedding_model, settings.embedding_cache_dir)
    store = FaissStore.load_or_new(settings.index_dir, embedder.dimension)

    if len(store) == 0:
        console.print("[red]Index is empty — run `rag ingest` first.[/red]")
        raise SystemExit(1)

    configurations = {
        "dense only": {"retrieval_mode": "dense", "use_mmr": False},
        "dense + MMR": {"retrieval_mode": "dense", "use_mmr": True},
        "hybrid": {"retrieval_mode": "hybrid", "use_mmr": False},
        "hybrid + MMR": {"retrieval_mode": "hybrid", "use_mmr": True},
    }

    results: list[Result] = []
    detail_rows: dict[str, dict[int, list[dict]]] = {}
    for name, overrides in configurations.items():
        variant = settings.model_copy(update=overrides)
        result, rows = evaluate_config(name, variant, store, embedder, questions, k_values)
        results.append(result)
        detail_rows[name] = rows

    table = Table(
        title=f"Retrieval quality — {len(questions)} questions over {len(store)} chunks"
    )
    table.add_column("configuration", no_wrap=True)
    for k in k_values:
        table.add_column(f"hit@{k}", justify="right")
    for k in k_values:
        table.add_column(f"keyword@{k}", justify="right")
    table.add_column("MRR", justify="right")
    for result in results:
        table.add_row(
            result.name,
            *[f"{result.hit[k]:.0%}" for k in k_values],
            *[f"{result.keyword_recall[k]:.1%}" for k in k_values],
            f"{result.mrr:.3f}",
        )
    console.print(table)

    # The headline comparison is keyword recall at the tightest k: that is where
    # ranking quality actually shows. At a generous k on a small corpus every
    # configuration retrieves the answer and the metric says nothing.
    focus = k_values[0]
    baseline = results[0]
    contenders = [r for r in results[1:]]
    best = max(contenders, key=lambda r: (r.keyword_recall[focus], r.mrr), default=None)

    if best and baseline.keyword_recall[focus] > 0:
        delta = (
            best.keyword_recall[focus] - baseline.keyword_recall[focus]
        ) / baseline.keyword_recall[focus]
        if delta > 0:
            console.print(
                f"\n[bold]{best.name}[/bold] vs [bold]{baseline.name}[/bold] at k={focus}: "
                f"keyword recall {delta:+.1%}"
            )
        else:
            console.print(
                f"\n[yellow]No configuration beats '{baseline.name}' at k={focus} "
                "on this question set.[/yellow]"
            )

    if len({round(r.keyword_recall[max(k_values)], 4) for r in results}) == 1:
        console.print(
            "[dim]All configurations tie at the largest k — the corpus is small "
            "enough that retrieval is not discriminating. Compare at k=1, or "
            "evaluate on a larger document set.[/dim]"
        )

    kinds = Table(title=f"hit rate by question type (k={max(k_values)})")
    kinds.add_column("configuration")
    for kind in sorted(results[0].per_kind):
        kinds.add_column(kind, justify="right")
    for result in results:
        kinds.add_row(
            result.name, *[f"{result.per_kind.get(k, 0):.0%}" for k in sorted(result.per_kind)]
        )
    console.print(kinds)

    payload = {
        "k_values": k_values,
        "questions": len(questions),
        "chunks_indexed": len(store),
        "retrieval": [
            {
                "configuration": r.name,
                "hit": r.hit,
                "keyword_recall": r.keyword_recall,
                "mrr": r.mrr,
                "by_kind": r.per_kind,
            }
            for r in results
        ],
        "per_question": detail_rows,
    }

    if args.answers:
        console.print("\n[dim]generating and grading answers…[/dim]")
        payload["answers"] = judge_answers(questions, settings, args.k)
        console.print(
            f"groundedness {payload['answers']['groundedness']:.2f}/5 · "
            f"relevance {payload['answers']['relevance']:.2f}/5 · "
            f"citation rate {payload['answers']['citation_rate']:.0%}"
        )

    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    console.print(f"\n[dim]full results → {args.out}[/dim]")


if __name__ == "__main__":
    main()
