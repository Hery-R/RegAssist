"""Retrieval strategies compared in the evaluation.

naive   dense search only
hybrid  dense ∥ BM25 -> RRF -> 20 candidates -> cross-encoder -> RRF of the three rankings

The cross-encoder votes instead of having the last word: on the golden set, letting it
reorder alone dropped hit@5 from 85% to 81% (it reads 600 chars, long articles lose their
point), while fusing its ranking with dense and BM25 raised it to 87%.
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
        rankings = [[c.id for c in dense_hits], [c.id for c in sparse_hits]]
        if self.reranker is not None:
            candidates = [by_id[cid] for cid, _ in rrf(rankings)[: self.CANDIDATES]]
            reranked = self.reranker.rerank(query, candidates, self.CANDIDATES)
            rankings.append([c.id for c in reranked])  # third vote
        return [by_id[cid] for cid, _ in rrf(rankings)[:top_k]]
