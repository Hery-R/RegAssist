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
    """Measured on CPU: 20 full chunks take ~9 s; cut to 600 chars, one at a time, ~3.5 s.

    The citation and title sit at the start of `embedding_text`, so the cut keeps them.
    Batching pads every text to the longest one, hence `batch_size=1`.
    """

    MAX_CHARS = 600

    def __init__(self, model: str, cache_dir: Path | None = None) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder  # heavy import

        self.model = TextCrossEncoder(model, cache_dir=str(cache_dir) if cache_dir else None)

    def rerank(self, query: str, chunks: list[Chunk], top_k: int) -> list[Chunk]:
        texts = [c.embedding_text[: self.MAX_CHARS] for c in chunks]
        scores = list(self.model.rerank(query, texts, batch_size=1))
        ranked = sorted(zip(chunks, scores, strict=True), key=lambda cs: cs[1], reverse=True)
        return [c for c, _ in ranked[:top_k]]
