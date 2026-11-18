"""Text -> vectors. Dense: Mistral embeddings API. Sparse: BM25 (fastembed).

Each encoder is defined by a small Protocol so tests can swap in fakes.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Protocol

import httpx
from qdrant_client import models

if TYPE_CHECKING:
    from pathlib import Path

MISTRAL_EMBEDDINGS_URL = "https://api.mistral.ai/v1/embeddings"
DENSE_DIM = 1024  # mistral-embed output size


class DenseEncoder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class SparseEncoder(Protocol):
    def encode_documents(self, texts: list[str]) -> list[models.SparseVector]: ...
    def encode_query(self, text: str) -> models.SparseVector: ...


class MistralEmbedder:
    """Calls the Mistral embeddings API in batches, respecting the rate limit."""

    MAX_BATCH_TEXTS = 32
    MAX_BATCH_CHARS = 24_000  # ~8k tokens, well under the per-request limit
    MAX_RETRIES = 5

    def __init__(
        self,
        api_key: str,
        model: str = "mistral-embed",
        requests_per_second: float = 1.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self.min_interval = 1.0 / requests_per_second
        self.client = client or httpx.Client(timeout=60)
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self._last_call = 0.0

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for batch in _batches(texts, self.MAX_BATCH_TEXTS, self.MAX_BATCH_CHARS):
            vectors.extend(self._embed_batch(batch))
        return vectors

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        for attempt in range(self.MAX_RETRIES):
            self._wait_for_rate_limit()
            response = self.client.post(
                MISTRAL_EMBEDDINGS_URL,
                headers=self.headers,
                json={"model": self.model, "input": batch},
            )
            if response.status_code == 429 or response.status_code >= 500:
                time.sleep(2**attempt)  # exponential backoff: 1, 2, 4, 8 s…
                continue
            response.raise_for_status()
            data = sorted(response.json()["data"], key=lambda d: d["index"])
            return [d["embedding"] for d in data]
        raise RuntimeError(f"Mistral embeddings failed after {self.MAX_RETRIES} attempts")

    def _wait_for_rate_limit(self) -> None:
        wait = self._last_call + self.min_interval - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()


def _batches(texts: list[str], max_texts: int, max_chars: int) -> list[list[str]]:
    """Group texts so each batch has at most `max_texts` items and `max_chars` characters."""
    batches: list[list[str]] = []
    current: list[str] = []
    size = 0
    for text in texts:
        if current and (len(current) == max_texts or size + len(text) > max_chars):
            batches.append(current)
            current, size = [], 0
        current.append(text)
        size += len(text)
    if current:
        batches.append(current)
    return batches


class Bm25Encoder:
    """BM25 term weights with French stemming and stopwords, computed locally.

    Qdrant applies the IDF part at query time (sparse vector `modifier=IDF`),
    so documents only carry term-frequency weights.
    """

    def __init__(self, cache_dir: Path | None = None) -> None:
        from fastembed import SparseTextEmbedding  # heavy import, only when used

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
