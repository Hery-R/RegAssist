"""`regassist` command-line entry point. Commands are added phase by phase."""

from __future__ import annotations

import typer

from regassist import __version__

app = typer.Typer(no_args_is_help=True)


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@app.callback()
def main() -> None:
    """RegAssist — agentic RAG over EU regulation."""
