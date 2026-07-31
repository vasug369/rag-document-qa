"""Command-line interface: ingest, ask, chat, search, stats."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from .config import get_settings
from .generation import InsufficientCredits, MissingAPIKey, extract_citations
from .ingest import ingest as run_ingest
from .rag import ChatSession, EmptyIndex, RAGPipeline

app = typer.Typer(
    add_completion=False,
    help="AI Document Q&A Assistant — a RAG chatbot over your own documents.",
)
console = Console()


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(levelname)-7s %(message)s",
    )


def _print_sources(chunks) -> None:
    if not chunks:
        return
    table = Table(title="Retrieved context", show_lines=False, title_justify="left")
    table.add_column("#", width=3)
    table.add_column("Source")
    table.add_column("Score", width=7)
    table.add_column("Matched", width=16)
    for number, chunk in enumerate(chunks, start=1):
        table.add_row(
            str(number), chunk.record.citation(), f"{chunk.score:.4f}", chunk.why()
        )
    console.print(table)


@app.command()
def ingest(
    docs: Path = typer.Option(None, "--docs", "-d", help="Directory of documents."),
    rebuild: bool = typer.Option(
        False, "--rebuild", help="Discard the existing index and re-embed everything."
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Index documents (only new or changed files are re-embedded)."""
    _setup_logging(verbose)
    settings = get_settings()
    if docs:
        settings.docs_dir = docs

    if not settings.docs_dir.exists():
        console.print(f"[red]No such directory:[/red] {settings.docs_dir}")
        raise typer.Exit(1)

    with console.status("Embedding documents…"):
        report = run_ingest(settings, rebuild=rebuild)

    for source in report.added:
        console.print(f"  [green]+[/green] {source}")
    for source in report.updated:
        console.print(f"  [yellow]~[/yellow] {source}")
    for source in report.removed:
        console.print(f"  [red]-[/red] {source}")
    if report.unchanged:
        console.print(f"  [dim]= {len(report.unchanged)} unchanged[/dim]")

    console.print(f"\n[bold]{report.summary()}[/bold]")
    if report.total_chunks == 0:
        console.print(
            f"[yellow]Nothing indexed.[/yellow] Put .pdf/.txt/.md/.docx files in "
            f"{settings.docs_dir} and run again."
        )


@app.command()
def ask(
    question: str = typer.Argument(..., help="The question to answer."),
    k: int = typer.Option(None, "--k", help="Number of chunks to retrieve."),
    show_sources: bool = typer.Option(True, "--sources/--no-sources"),
    stream: bool = typer.Option(True, "--stream/--no-stream"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Ask a single question against the indexed documents."""
    _setup_logging(verbose)
    pipeline = RAGPipeline()

    try:
        if stream:
            chunks, deltas = pipeline.ask_stream(question, k)
            if show_sources:
                _print_sources(chunks)
            console.print()
            parts: list[str] = []
            for delta in deltas:
                parts.append(delta)
                sys.stdout.write(delta)
                sys.stdout.flush()
            console.print("\n")
            citations = extract_citations("".join(parts), chunks)
        else:
            answer = pipeline.ask(question, k)
            if show_sources:
                _print_sources(answer.chunks)
            console.print()
            console.print(Markdown(answer.text))
            citations = answer.citations

        if citations:
            console.print("[dim]Cited:[/dim]")
            for citation in citations:
                location = f", p.{citation.page}" if citation.page else ""
                console.print(f"  [dim][{citation.number}] {citation.source}{location}[/dim]")
    except EmptyIndex as exc:
        console.print(f"[yellow]{exc}[/yellow]")
        raise typer.Exit(1)
    except (MissingAPIKey, InsufficientCredits) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(2)


@app.command()
def chat(
    k: int = typer.Option(None, "--k", help="Number of chunks to retrieve."),
    show_sources: bool = typer.Option(True, "--sources/--no-sources"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Interactive multi-turn chat (follow-up questions keep their context)."""
    _setup_logging(verbose)
    session = ChatSession(RAGPipeline())

    try:
        stats = session.pipeline.stats()
    except Exception as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)

    console.print(
        f"[bold]Document Q&A[/bold] — {stats.chunks} chunks from "
        f"{stats.sources} documents. /reset clears history, /exit quits.\n"
    )

    while True:
        try:
            question = console.input("[bold cyan]you ›[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nbye")
            return

        if not question:
            continue
        if question in {"/exit", "/quit"}:
            console.print("bye")
            return
        if question == "/reset":
            session.reset()
            console.print("[dim]history cleared[/dim]\n")
            continue

        try:
            chunks, deltas = session.ask_stream(question, k)
            if show_sources:
                _print_sources(chunks)
            console.print("[bold green]claude ›[/bold green] ", end="")
            parts: list[str] = []
            for delta in deltas:
                parts.append(delta)
                sys.stdout.write(delta)
                sys.stdout.flush()
            console.print("\n")
            session.record(question, "".join(parts))
        except EmptyIndex as exc:
            console.print(f"[yellow]{exc}[/yellow]\n")
        except (MissingAPIKey, InsufficientCredits) as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(2)


@app.command()
def search(
    query: str = typer.Argument(..., help="Query to run through retrieval only."),
    k: int = typer.Option(None, "--k"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Retrieval only — no LLM call. Useful for debugging relevance."""
    _setup_logging(verbose)
    try:
        chunks = RAGPipeline().retrieve(query, k)
    except EmptyIndex as exc:
        console.print(f"[yellow]{exc}[/yellow]")
        raise typer.Exit(1)

    _print_sources(chunks)
    for number, chunk in enumerate(chunks, start=1):
        preview = chunk.record.text[:400].replace("\n", " ")
        console.print(f"\n[bold][{number}][/bold] {preview}…")


@app.command()
def stats() -> None:
    """Show what is currently indexed."""
    try:
        info = RAGPipeline().stats()
    except Exception as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)

    console.print(f"chunks          : {info.chunks}")
    console.print(f"documents       : {info.sources}")
    console.print(f"embedding model : {info.embedding_model}")
    console.print(f"retrieval mode  : {info.retrieval_mode}")
    if info.source_names:
        console.print("\nindexed documents:")
        for name in info.source_names:
            console.print(f"  • {name}")


@app.command()
def serve(
    host: str = typer.Option(None, "--host"),
    port: int = typer.Option(None, "--port"),
    reload: bool = typer.Option(False, "--reload"),
) -> None:
    """Run the web UI and REST API."""
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "app.api:api",
        host=host or settings.api_host,
        port=port or settings.api_port,
        reload=reload,
    )


def main() -> None:
    app()


if __name__ == "__main__":
    main()
