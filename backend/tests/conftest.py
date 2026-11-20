from collections.abc import Iterator

import pytest
from qdrant_client import QdrantClient

from regassist.config import get_settings
from regassist.retrieval.retriever import Retriever
from regassist.retrieval.store import ChunkStore
from tests.unit.fakes import CORPUS, FakeDense, FakeSparse


@pytest.fixture(autouse=True)
def _fresh_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Clear the settings cache so each test sees its own env vars; never send real traces."""
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "")  # env vars win over the developer's .env
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def retriever() -> Retriever:
    """Hybrid retriever over the 5-chunk fake corpus, in an in-memory Qdrant."""
    store = ChunkStore(QdrantClient(":memory:"), "test")
    store.recreate(FakeDense.dim)
    store.index(CORPUS, FakeDense(), FakeSparse())
    return Retriever(store, FakeDense(), FakeSparse())
