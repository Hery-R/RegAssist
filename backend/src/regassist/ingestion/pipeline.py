"""Télécharge les règlements sur EUR-Lex, les découpe et écrit `chunks.jsonl`."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

import httpx

from regassist.ingestion.models import REGULATIONS, Chunk, Regulation
from regassist.ingestion.parser import parse_regulation

if TYPE_CHECKING:  # import utile seulement à mypy, pas à l'exécution
    from pathlib import Path


def download(reg: Regulation, raw_dir: Path, force: bool = False) -> Path:
    """Enregistre le HTML français de `reg` dans `raw_dir/<celex>.html` (sauf s'il existe déjà).

    Si EUR-Lex est injoignable, enregistrer la page à la main depuis un navigateur.
    """
    path = raw_dir / f"{reg.celex}.html"
    if path.exists() and not force:  # cache : pas de re-téléchargement inutile
        return path
    response = httpx.get(reg.url, follow_redirects=True, timeout=60)
    response.raise_for_status()  # erreur HTTP (404, 500…) -> exception
    raw_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(response.text, encoding="utf-8")
    return path


def ingest(raw_dir: Path, out_file: Path, force: bool = False) -> list[Chunk]:
    """Pipeline complet : téléchargement -> découpage -> contrôle -> fichier JSONL."""
    chunks: list[Chunk] = []
    for reg in REGULATIONS:
        html = download(reg, raw_dir, force).read_text(encoding="utf-8")
        chunks.extend(parse_regulation(html, reg))

    # Deux morceaux avec le même id s'écraseraient dans Qdrant : on bloque tout de suite.
    duplicates = [cid for cid, n in Counter(c.id for c in chunks).items() if n > 1]
    if duplicates:
        raise ValueError(f"Duplicate chunk ids: {duplicates[:5]}")

    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(chunk.model_dump_json() + "\n")  # une ligne JSON par morceau
    return chunks


def load_chunks(path: Path) -> list[Chunk]:
    """Relit `chunks.jsonl` (pour l'indexation)."""
    with path.open(encoding="utf-8") as f:
        return [Chunk.model_validate_json(line) for line in f]
