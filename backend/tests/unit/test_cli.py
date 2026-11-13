from __future__ import annotations

import pytest
from typer.testing import CliRunner

from regassist import __version__
from regassist.cli import app

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout


def test_info_hides_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MISTRAL_API_KEY", "sk-hidden")
    result = runner.invoke(app, ["info"])
    assert result.exit_code == 0
    assert "mistral key set   = True" in result.stdout
    assert "sk-hidden" not in result.stdout
