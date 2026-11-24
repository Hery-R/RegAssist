"""Construit les briques de recherche depuis la config (partagé par CLI, API et évaluation)."""

from __future__ import annotations

from qdrant_client import QdrantClient

from regassist.config import Settings
from regassist.retrieval.encoders import Bm25Encoder, LocalDenseEncoder
from regassist.retrieval.reranker import CrossEncoderReranker
from regassist.retrieval.retriever import Retriever
from regassist.retrieval.store import ChunkStore


def build_store(s: Settings) -> ChunkStore:
    """Client Qdrant + nom de la collection."""
    # Pas de clé en local (Docker) ; une clé pour Qdrant Cloud.
    api_key = s.qdrant_api_key.get_secret_value() if s.qdrant_api_key else None
    return ChunkStore(QdrantClient(url=s.qdrant_url, api_key=api_key), s.qdrant_collection)


def build_dense(s: Settings) -> LocalDenseEncoder:
    """Encodeur dense local."""
    return LocalDenseEncoder(s.embedding_model, s.models_dir)


def build_sparse(s: Settings) -> Bm25Encoder:
    """Encodeur BM25 local."""
    return Bm25Encoder(s.models_dir)


def build_retriever(s: Settings, rerank: bool = True) -> Retriever:
    """Le moteur de recherche complet ; `rerank=False` évite de charger le reranker."""
    return Retriever(
        store=build_store(s),
        dense=build_dense(s),
        sparse=build_sparse(s),
        reranker=CrossEncoderReranker(s.reranker_model, s.models_dir) if rerank else None,
    )
