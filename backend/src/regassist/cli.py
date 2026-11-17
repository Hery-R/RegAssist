"""`regassist` command-line entry point. Commands are added phase by phase."""

from __future__ import annotations

from collections import Counter

import typer

from regassist import __version__
from regassist.config import get_settings
from regassist.ingestion.pipeline import ingest as run_ingest

app = typer.Typer(no_args_is_help=True)


@app.callback()
def main() -> None:
    """RegAssist — agentic RAG over EU regulation."""


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@app.command()
def ingest(force: bool = typer.Option(False, help="Re-download even if files exist.")) -> None:
    """Download the regulations from EUR-Lex and write data/processed/chunks.jsonl."""
    data = get_settings().data_dir
    out = data / "processed" / "chunks.jsonl"
    chunks = run_ingest(data / "raw", out, force)
    for (reg, kind), n in sorted(Counter((c.regulation, c.kind) for c in chunks).items()):
        typer.echo(f"{reg:6} {kind:8} {n:5}")
    typer.echo(f"{len(chunks)} chunks -> {out}")
