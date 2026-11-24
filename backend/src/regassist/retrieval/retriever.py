"""Stratégies de recherche comparées dans l'évaluation.

naive   recherche dense seule
hybrid  dense ∥ BM25 -> RRF -> 20 candidats -> cross-encoder -> RRF des trois classements

Le cross-encoder vote au lieu d'avoir le dernier mot : sur le golden set, le laisser
reclasser seul faisait tomber le hit@5 de 85 % à 81 % (il ne lit que 600 caractères),
alors que fusionner son classement avec dense et BM25 l'a porté à 87 %.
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
    """Les deux stratégies de recherche."""

    NAIVE = "naive"
    HYBRID = "hybrid"


class Retriever:
    """Point d'entrée unique de la recherche : encodeurs + Qdrant + reranker optionnel."""

    CANDIDATES = 20  # résultats par recherche, et nombre de candidats donnés au reranker

    def __init__(
        self,
        store: ChunkStore,
        dense: DenseEncoder,
        sparse: SparseEncoder,
        reranker: Reranker | None = None,
    ) -> None:
        """Les briques sont injectées : les tests passent des faux."""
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
        """Les `top_k` meilleurs morceaux pour `query`, filtrés par règlement si demandé."""
        query_vector = self.dense.embed_query(query)
        if mode is Mode.NAIVE:
            return self.store.search(query_vector, top_k, regulations)

        # 1) Deux recherches indépendantes : le sens (dense) et les mots exacts (BM25).
        dense_hits = self.store.search(query_vector, self.CANDIDATES, regulations)
        sparse_hits = self.store.search(
            self.sparse.encode_query(query), self.CANDIDATES, regulations
        )
        by_id = {c.id: c for c in dense_hits + sparse_hits}  # pour retrouver un morceau par id
        rankings = [[c.id for c in dense_hits], [c.id for c in sparse_hits]]
        if self.reranker is not None:
            # 2) Le reranker relit les 20 meilleurs de la fusion dense + BM25…
            candidates = [by_id[cid] for cid, _ in rrf(rankings)[: self.CANDIDATES]]
            reranked = self.reranker.rerank(query, candidates, self.CANDIDATES)
            rankings.append([c.id for c in reranked])  # … et son classement devient un 3e vote
        # 3) Fusion finale de tous les classements.
        return [by_id[cid] for cid, _ in rrf(rankings)[:top_k]]
