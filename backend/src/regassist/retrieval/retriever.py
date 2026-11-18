"""Retrieval strategies compared in the evaluation.

naive   dense search only
hybrid  dense ∥ BM25 -> RRF fusion -> cross-encoder rerank
"""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING

from regassist.retrieval.rrf import rrf

if TYPE_CHECKING:
    from regassist.ingestion.models import Chunk
    from regassist.retrieval.encoders import DenseEncoder, SparseEncoder
    from regassist.retrieval.reranker import Reranker
    from regassist.retrieval.store import ChunkStore


class Mode(StrEnum):
    NAIVE = "naive"
    HYBRID = "hybrid"


class Retriever:
    CANDIDATES = 20  # per search, and how many fused results go to the reranker

    def __init__(
        self,
        store: ChunkStore,
        dense: DenseEncoder,
        sparse: SparseEncoder,
        reranker: Reranker | None = None,
    ) -> None:
        self.store = store
        self.dense = dense
        self.sparse = sparse
        self.reranker = reranker

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: Mode = Mode.HYBRID,
        regulations: list[str] | None = None,
    ) -> list[Chunk]:
        query_vector = self.dense.embed_query(query)
        if mode is Mode.NAIVE:
            return self.store.search(query_vector, top_k, regulations)

        dense_hits = self.store.search(query_vector, self.CANDIDATES, regulations)
        sparse_hits = self.store.search(
            self.sparse.encode_query(query), self.CANDIDATES, regulations
        )
        by_id = {c.id: c for c in dense_hits + sparse_hits}
        fused = rrf([[c.id for c in dense_hits], [c.id for c in sparse_hits]])
        candidates = [by_id[cid] for cid, _ in fused[: self.CANDIDATES]]

        if self.reranker is None:
            return candidates[:top_k]
        return self.reranker.rerank(query, candidates, top_k)
