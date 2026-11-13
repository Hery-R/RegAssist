"""`regassist` command-line entry point. Sub-commands are added phase by phase."""

from __future__ import annotations

import typer

from regassist import __version__
from regassist.config import get_settings

app = typer.Typer(help="RegAssist — agentic RAG over EU regulation.", no_args_is_help=True)


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@app.command()
def info() -> None:
    """Show the effective (non-secret) configuration."""
    s = get_settings()
    typer.echo(f"qdrant_url        = {s.qdrant_url}")
    typer.echo(f"qdrant_collection = {s.qdrant_collection}")
    typer.echo(f"embedding         = {s.embedding_provider.value}")
    typer.echo(f"llm (fast/strong) = {s.llm_model_fast} / {s.llm_model_strong}")
    typer.echo(f"mistral key set   = {s.mistral_api_key is not None}")
    typer.echo(f"langfuse enabled  = {s.langfuse_enabled}")


if __name__ == "__main__":  # pragma: no cover
    app()
