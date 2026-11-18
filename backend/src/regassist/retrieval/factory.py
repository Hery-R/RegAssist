"""Build the retrieval components from settings (shared by the CLI, the API and the eval)."""

from __future__ import annotations

from qdrant_client import QdrantClient

from regassist.config import Settings
from regassist.retrieval.encoders import Bm25Encoder, LocalDenseEncoder
from regassist.retrieval.reranker import CrossEncoderReranker
from regassist.retrieval.retriever import Retriever
from regassist.retrieval.store import ChunkStore


def build_store(s: Settings) -> ChunkStore:
    api_key = s.qdrant_api_key.get_secret_value() if s.qdrant_api_key else None
    return ChunkStore(QdrantClient(url=s.qdrant_url, api_key=api_key), s.qdrant_collection)


def build_dense(s: Settings) -> LocalDenseEncoder:
    return LocalDenseEncoder(s.embedding_model, s.models_dir)


def build_sparse(s: Settings) -> Bm25Encoder:
    return Bm25Encoder(s.models_dir)


def build_retriever(s: Settings, rerank: bool = True) -> Retriever:
    return Retriever(
        store=build_store(s),
        dense=build_dense(s),
        sparse=build_sparse(s),
        reranker=CrossEncoderReranker(s.reranker_model, s.models_dir) if rerank else None,
    )
