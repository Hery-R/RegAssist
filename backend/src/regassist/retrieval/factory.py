"""Build the retrieval components from settings (shared by the CLI, the API and the eval)."""

from __future__ import annotations

from qdrant_client import QdrantClient

from regassist.config import Settings
from regassist.retrieval.encoders import Bm25Encoder, MistralEmbedder
from regassist.retrieval.reranker import CrossEncoderReranker
from regassist.retrieval.retriever import Retriever
from regassist.retrieval.store import ChunkStore


def build_store(s: Settings) -> ChunkStore:
    api_key = s.qdrant_api_key.get_secret_value() if s.qdrant_api_key else None
    return ChunkStore(QdrantClient(url=s.qdrant_url, api_key=api_key), s.qdrant_collection)


def build_embedder(s: Settings) -> MistralEmbedder:
    if s.mistral_api_key is None:
        raise RuntimeError("MISTRAL_API_KEY is not set (see .env.example)")
    return MistralEmbedder(
        s.mistral_api_key.get_secret_value(), s.embedding_model, s.mistral_requests_per_second
    )


def build_retriever(s: Settings, rerank: bool = True) -> Retriever:
    models_dir = s.data_dir / "models"
    return Retriever(
        store=build_store(s),
        dense=build_embedder(s),
        sparse=Bm25Encoder(models_dir),
        reranker=CrossEncoderReranker(s.reranker_model, models_dir) if rerank else None,
    )
