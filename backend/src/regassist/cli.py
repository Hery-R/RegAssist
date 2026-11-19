"""`regassist` command-line entry point. Commands are added phase by phase."""

from __future__ import annotations

import time
from collections import Counter
from typing import Annotated

import typer

from regassist import __version__
from regassist.agent.graph import ask as run_agent
from regassist.agent.graph import build_graph
from regassist.agent.llm import build_llm
from regassist.agent.tracing import init_tracing
from regassist.config import get_settings
from regassist.ingestion.pipeline import ingest as run_ingest
from regassist.ingestion.pipeline import load_chunks
from regassist.retrieval import factory
from regassist.retrieval.retriever import Mode

app = typer.Typer(no_args_is_help=True)


@app.callback()
def main() -> None:
    """RegAssist — agentic RAG over EU regulation."""


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@app.command()
def ingest(
    force: Annotated[bool, typer.Option(help="Re-download even if files exist.")] = False,
) -> None:
    """Download the regulations from EUR-Lex and write data/processed/chunks.jsonl."""
    data = get_settings().data_dir
    out = data / "processed" / "chunks.jsonl"
    chunks = run_ingest(data / "raw", out, force)
    for (reg, kind), n in sorted(Counter((c.regulation, c.kind) for c in chunks).items()):
        typer.echo(f"{reg:6} {kind:8} {n:5}")
    typer.echo(f"{len(chunks)} chunks -> {out}")


@app.command()
def index() -> None:
    """Embed every chunk (dense + BM25) and (re)build the Qdrant collection."""
    s = get_settings()
    chunks = load_chunks(s.data_dir / "processed" / "chunks.jsonl")
    dense = factory.build_dense(s)
    store = factory.build_store(s)
    store.recreate(dense.dim)
    typer.echo(f"Indexing {len(chunks)} chunks into '{s.qdrant_collection}' ({s.embedding_model})…")
    start = time.perf_counter()
    store.index(chunks, dense, factory.build_sparse(s))
    typer.echo(f"{store.count()} points indexed in {time.perf_counter() - start:.0f}s")


@app.command()
def search(
    query: str,
    top_k: Annotated[int, typer.Option("--top-k")] = 5,
    mode: Annotated[Mode, typer.Option()] = Mode.HYBRID,
    regulation: Annotated[
        list[str] | None, typer.Option(help="Filter: aiact, gdpr, dora (repeatable).")
    ] = None,
) -> None:
    """Search the regulations and print the best chunks."""
    retriever = factory.build_retriever(get_settings(), rerank=mode is Mode.HYBRID)
    start = time.perf_counter()
    results = retriever.search(query, top_k, mode, regulation or None)
    typer.echo(f"{len(results)} results in {time.perf_counter() - start:.2f}s\n")
    for i, chunk in enumerate(results, start=1):
        typer.echo(f"{i}. [{chunk.id}] {chunk.citation} — {chunk.title or ''}")
        typer.echo(f"   {chunk.text[:200].replace(chr(10), ' ')}…\n")


@app.command()
def ask(question: str) -> None:
    """Answer a question with cited articles, or refuse explicitly."""
    s = get_settings()
    langfuse = init_tracing(s)
    graph = build_graph(build_llm(s), factory.build_retriever(s))
    start = time.perf_counter()
    answer = run_agent(graph, question)
    langfuse.flush()  # traces are sent in the background: send them before the process exits
    typer.echo(f"{answer.text}\n")
    for c in answer.citations:
        typer.echo(f"[{c.number}] {c.citation} — {c.url}")
    typer.echo(f"\n({time.perf_counter() - start:.1f}s)")
