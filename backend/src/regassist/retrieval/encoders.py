"""Text -> vectors, computed locally with fastembed (ONNX, no API key, no PyTorch).

Dense: a multilingual embedding model. Sparse: BM25 with French stemming.
Each encoder is defined by a small Protocol so tests can swap in fakes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from qdrant_client import models

if TYPE_CHECKING:
    from pathlib import Path


class DenseEncoder(Protocol):
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class SparseEncoder(Protocol):
    def encode_documents(self, texts: list[str]) -> list[models.SparseVector]: ...
    def encode_query(self, text: str) -> models.SparseVector: ...


class LocalDenseEncoder:
    """Multilingual sentence embeddings run on CPU.

    Documents and queries go through different methods because some models
    (E5, Qwen3…) expect a different prefix or instruction for each side.
    """

    def __init__(self, model: str, cache_dir: Path | None = None) -> None:
        from fastembed import TextEmbedding  # heavy import, only when used

        self.model = TextEmbedding(model, cache_dir=str(cache_dir) if cache_dir else None)
        self.dim = len(self.embed_query("dimension probe"))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self.model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return [float(x) for x in next(iter(self.model.query_embed(text)))]


class Bm25Encoder:
    """BM25 term weights with French stemming and stopwords.

    Qdrant applies the IDF part at query time (sparse vector `modifier=IDF`),
    so documents only carry term-frequency weights.
    """

    def __init__(self, cache_dir: Path | None = None) -> None:
        from fastembed import SparseTextEmbedding

        self.model = SparseTextEmbedding(
            "Qdrant/bm25", language="french", cache_dir=str(cache_dir) if cache_dir else None
        )

    def encode_documents(self, texts: list[str]) -> list[models.SparseVector]:
        return [_to_qdrant(e) for e in self.model.embed(texts)]

    def encode_query(self, text: str) -> models.SparseVector:
        return _to_qdrant(next(iter(self.model.query_embed(text))))


def _to_qdrant(embedding: object) -> models.SparseVector:
    return models.SparseVector(
        indices=embedding.indices.tolist(),  # type: ignore[attr-defined]
        values=embedding.values.tolist(),  # type: ignore[attr-defined]
    )
