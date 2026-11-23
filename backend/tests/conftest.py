"""Fixtures partagées par tous les tests (chargées automatiquement par pytest)."""

from collections.abc import Iterator

import pytest
from qdrant_client import QdrantClient

from regassist.config import get_settings
from regassist.retrieval.retriever import Retriever
from regassist.retrieval.store import ChunkStore
from tests.unit.fakes import CORPUS, FakeDense, FakeSparse


@pytest.fixture(autouse=True)
def _fresh_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Vide le cache de config (chaque test voit ses variables) ; jamais de vraie trace."""
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "")  # une variable d'env l'emporte sur le .env
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def retriever() -> Retriever:
    """Recherche hybride sur le faux corpus de 5 morceaux, dans un Qdrant en mémoire."""
    store = ChunkStore(QdrantClient(":memory:"), "test")
    store.recreate(FakeDense.dim)
    store.index(CORPUS, FakeDense(), FakeSparse())
    return Retriever(store, FakeDense(), FakeSparse())
