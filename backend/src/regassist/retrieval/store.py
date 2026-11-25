"""Collection Qdrant : chaque morceau y a un vecteur dense et un vecteur sparse (BM25)."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from qdrant_client import QdrantClient, models

from regassist.ingestion.models import Chunk

if TYPE_CHECKING:
    from regassist.retrieval.encoders import DenseEncoder, SparseEncoder

# Noms des deux vecteurs stockés dans chaque point Qdrant.
DENSE = "dense"
SPARSE = "bm25"


def point_id(chunk_id: str) -> str:
    """Qdrant exige un entier ou un UUID : on dérive un UUID stable de « gdpr:art-17:1 »."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))  # même id -> toujours le même UUID


class ChunkStore:
    """Écriture et recherche dans la collection Qdrant."""

    def __init__(self, client: QdrantClient, collection: str) -> None:
        """Client Qdrant (Docker, Cloud ou :memory:) et nom de la collection."""
        self.client = client
        self.collection = collection

    def recreate(self, dense_dim: int) -> None:
        """Supprime puis crée la collection : un vecteur dense nommé + un vecteur BM25."""
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection,
            vectors_config={
                DENSE: models.VectorParams(size=dense_dim, distance=models.Distance.COSINE)
            },
            # IDF calculé par Qdrant : un mot rare (« TLPT ») pèse plus qu'un mot courant.
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        # Index sur le champ « regulation » : filtre rapide par règlement.
        self.client.create_payload_index(
            self.collection, "regulation", models.PayloadSchemaType.KEYWORD
        )

    def index(
        self,
        chunks: list[Chunk],
        dense: DenseEncoder,
        sparse: SparseEncoder,
        batch_size: int = 64,
    ) -> None:
        """Calcule les deux vecteurs et envoie les morceaux à Qdrant, par lots."""
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            texts = [c.embedding_text for c in batch]
            dense_vectors = dense.embed_documents(texts)
            sparse_vectors = sparse.encode_documents(texts)
            self.client.upsert(  # upsert = insère, ou remplace si l'id existe déjà
                self.collection,
                points=[
                    models.PointStruct(
                        id=point_id(c.id),
                        vector={DENSE: d, SPARSE: s},
                        payload=c.model_dump(),  # le morceau complet : de quoi citer directement
                    )
                    for c, d, s in zip(batch, dense_vectors, sparse_vectors, strict=True)
                ],
            )

    def search(
        self,
        vector: list[float] | models.SparseVector,
        limit: int,
        regulations: list[str] | None = None,
    ) -> list[Chunk]:
        """Morceaux les plus proches d'un vecteur dense ou BM25, meilleur d'abord."""
        response = self.client.query_points(
            self.collection,
            query=vector,
            # Le type du vecteur choisit l'index : sparse -> BM25, liste -> dense.
            using=SPARSE if isinstance(vector, models.SparseVector) else DENSE,
            limit=limit,
            query_filter=_regulation_filter(regulations),
            with_payload=True,
        )
        return [Chunk.model_validate(p.payload) for p in response.points]

    def get(self, chunk_ids: list[str]) -> list[Chunk]:
        """Morceaux lus directement par leur id, dans l'ordre demandé (absents ignorés)."""
        records = self.client.retrieve(
            self.collection, ids=[point_id(cid) for cid in chunk_ids], with_payload=True
        )
        by_id = {c.id: c for c in (Chunk.model_validate(r.payload) for r in records)}
        return [by_id[cid] for cid in chunk_ids if cid in by_id]

    def count(self) -> int:
        """Nombre de points dans la collection."""
        return self.client.count(self.collection).count


def _regulation_filter(regulations: list[str] | None) -> models.Filter | None:
    """Filtre « regulation ∈ liste » ; None = pas de filtre (tout le corpus)."""
    if not regulations:
        return None
    return models.Filter(
        must=[models.FieldCondition(key="regulation", match=models.MatchAny(any=regulations))]
    )
