"""Tests de la commande `regassist version`."""

from typer.testing import CliRunner

from regassist import __version__
from regassist.cli import app


def test_version() -> None:
    """La commande version affiche la version du paquet."""
    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout
