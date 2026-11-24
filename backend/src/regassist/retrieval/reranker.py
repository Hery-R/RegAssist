"""Reranking par cross-encoder : lit la question et le passage ensemble et note leur pertinence.

Plus précis que comparer deux embeddings calculés séparément, mais trop lent pour tout
le corpus : il ne classe que les ~20 candidats de la recherche hybride.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from pathlib import Path

    from regassist.ingestion.models import Chunk


class Reranker(Protocol):
    def rerank(self, query: str, chunks: list[Chunk], top_k: int) -> list[Chunk]: ...


class CrossEncoderReranker:
    """Mesuré sur CPU : 20 morceaux complets ~9 s ; coupés à 600 caractères, un par un, ~3,5 s.

    La citation et le titre sont au début de `embedding_text` : la coupe les garde.
    Traiter par lots aligne chaque texte sur le plus long, d'où `batch_size=1`.
    """

    MAX_CHARS = 600

    def __init__(self, model: str, cache_dir: Path | None = None) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder  # import lourd

        self.model = TextCrossEncoder(model, cache_dir=str(cache_dir) if cache_dir else None)

    def rerank(self, query: str, chunks: list[Chunk], top_k: int) -> list[Chunk]:
        texts = [c.embedding_text[: self.MAX_CHARS] for c in chunks]
        scores = list(self.model.rerank(query, texts, batch_size=1))  # un score par passage
        ranked = sorted(zip(chunks, scores, strict=True), key=lambda cs: cs[1], reverse=True)
        return [c for c, _ in ranked[:top_k]]
