"""Cross-encoder reranking: reads (query, passage) together and scores their relevance.

More accurate than comparing two independent embeddings, but too slow to run on
the whole corpus, so it only reorders the ~20 candidates from hybrid search.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from pathlib import Path

    from regassist.ingestion.models import Chunk


class Reranker(Protocol):
    def rerank(self, query: str, chunks: list[Chunk], top_k: int) -> list[Chunk]: ...


class CrossEncoderReranker:
    def __init__(self, model: str, cache_dir: Path | None = None) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder  # heavy import

        self.model = TextCrossEncoder(model, cache_dir=str(cache_dir) if cache_dir else None)

    def rerank(self, query: str, chunks: list[Chunk], top_k: int) -> list[Chunk]:
        scores = list(self.model.rerank(query, [c.embedding_text for c in chunks]))
        ranked = sorted(zip(chunks, scores, strict=True), key=lambda cs: cs[1], reverse=True)
        return [c for c, _ in ranked[:top_k]]
