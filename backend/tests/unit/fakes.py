"""Deterministic stand-ins for the network/model-backed retrieval components."""

import math
import re
import zlib
from typing import Any

from qdrant_client import models

from regassist.ingestion.models import Chunk


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _hash(word: str, size: int) -> int:
    return zlib.crc32(word.encode()) % size


class FakeDense:
    """Bag-of-words hashed into a normalised vector: shared words -> high cosine."""

    dim = 64

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for w in _words(text):
            v[_hash(w, self.dim)] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]


class FakeSparse:
    """Term counts keyed by hashed word ids."""

    def _vector(self, text: str) -> models.SparseVector:
        counts: dict[int, float] = {}
        for w in _words(text):
            i = _hash(w, 100_000)
            counts[i] = counts.get(i, 0.0) + 1.0
        return models.SparseVector(indices=list(counts), values=list(counts.values()))

    def encode_documents(self, texts: list[str]) -> list[models.SparseVector]:
        return [self._vector(t) for t in texts]

    def encode_query(self, text: str) -> models.SparseVector:
        return self._vector(text)


class ReverseReranker:
    """Records its input and returns it reversed, to prove the reranker is applied."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def rerank(self, query: str, chunks: list[Chunk], top_k: int) -> list[Chunk]:
        self.seen = [c.id for c in chunks]
        return list(reversed(chunks))[:top_k]


def chunk(cid: str, text: str, regulation: str = "gdpr") -> Chunk:
    return Chunk(
        id=cid,
        regulation=regulation,
        kind="article",
        number=cid.split("-")[-1],
        text=text,
        url="https://example.test",
    )


CORPUS = [
    chunk("gdpr:art-17", "droit à l'effacement des données personnelles"),
    chunk("gdpr:art-20", "droit à la portabilité des données"),
    chunk("gdpr:art-33", "notification d'une violation de données à l'autorité de contrôle"),
    chunk(
        "aiact:art-5", "pratiques d'intelligence artificielle interdites notation sociale", "aiact"
    ),
    chunk("dora:art-19", "notification des incidents majeurs liés aux TIC", "dora"),
]


class ScriptedLLM:
    """Returns pre-written replies in order and records every prompt it receives."""

    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.calls: list[str] = []
        self.strong: list[bool] = []  # model choice of each JSON call

    def complete(self, system: str, user: str) -> str:
        self.calls.append(user)
        reply: str = self.replies.pop(0)
        return reply

    def complete_json(self, system: str, user: str, *, strong: bool = False) -> dict[str, Any]:
        self.calls.append(user)
        self.strong.append(strong)
        reply: dict[str, Any] = self.replies.pop(0)
        return reply
