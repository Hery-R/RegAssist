"""Tests de l'ingestion : téléchargement, contrôle des doublons, CLI."""

import json
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from regassist.cli import app
from regassist.ingestion import pipeline
from regassist.ingestion.models import REGULATIONS
from tests.unit.eurlex_sample import HTML


def test_download_saves_file_and_skips_existing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Le téléchargement écrit le fichier, puis n'est pas refait."""
    calls: list[str] = []

    def fake_get(url: str, **_: object) -> httpx.Response:
        """Remplace httpx.get : note l'URL, renvoie une page factice."""
        calls.append(url)
        return httpx.Response(200, text="<html/>", request=httpx.Request("GET", url))

    monkeypatch.setattr(pipeline.httpx, "get", fake_get)
    reg = REGULATIONS[0]

    path = pipeline.download(reg, tmp_path)
    pipeline.download(reg, tmp_path)  # 2e appel : le fichier existe, pas de requête

    assert path.read_text(encoding="utf-8") == "<html/>"
    assert calls == [reg.url]


def test_ingest_rejects_duplicate_ids(tmp_path: Path) -> None:
    """Deux morceaux avec le même id : erreur."""
    duplicated = HTML.replace("</body>", '<div id="rct_1"><p>Encore.</p></div></body>')
    for reg in REGULATIONS:
        (tmp_path / f"{reg.celex}.html").write_text(duplicated, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate chunk ids"):
        pipeline.ingest(tmp_path, tmp_path / "out.jsonl")


def test_cli_ingest_writes_jsonl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """ingest écrit un JSONL avec tous les morceaux."""
    raw = tmp_path / "raw"
    raw.mkdir()
    for reg in REGULATIONS:
        (raw / f"{reg.celex}.html").write_text(HTML, encoding="utf-8")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))

    result = CliRunner().invoke(app, ["ingest"])

    assert result.exit_code == 0, result.output
    lines = (tmp_path / "processed" / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3 * 17  # 17 morceaux dans l'exemple, une fois par règlement
    assert json.loads(lines[0])["regulation"] == "aiact"
