"""Download the regulations from EUR-Lex, parse them and write `chunks.jsonl`."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

import httpx

from regassist.ingestion.models import REGULATIONS, Chunk, Regulation
from regassist.ingestion.parser import parse_regulation

if TYPE_CHECKING:
    from pathlib import Path


def download(reg: Regulation, raw_dir: Path, force: bool = False) -> Path:
    """Save the French HTML of `reg` to `raw_dir/<celex>.html` (skipped if already there).

    If EUR-Lex is unreachable, save the page manually from a browser at that path.
    """
    path = raw_dir / f"{reg.celex}.html"
    if path.exists() and not force:
        return path
    response = httpx.get(reg.url, follow_redirects=True, timeout=60)
    response.raise_for_status()
    raw_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(response.text, encoding="utf-8")
    return path


def ingest(raw_dir: Path, out_file: Path, force: bool = False) -> list[Chunk]:
    chunks: list[Chunk] = []
    for reg in REGULATIONS:
        html = download(reg, raw_dir, force).read_text(encoding="utf-8")
        chunks.extend(parse_regulation(html, reg))

    duplicates = [cid for cid, n in Counter(c.id for c in chunks).items() if n > 1]
    if duplicates:
        raise ValueError(f"Duplicate chunk ids: {duplicates[:5]}")

    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(chunk.model_dump_json() + "\n")
    return chunks


def load_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk.model_validate_json(line) for line in f]
