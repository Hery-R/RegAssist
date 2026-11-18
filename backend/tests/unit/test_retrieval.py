from pathlib import Path

import pytest
from qdrant_client import QdrantClient
from typer.testing import CliRunner

from regassist.cli import app
from regassist.retrieval import factory
from regassist.retrieval.retriever import Mode, Retriever
from regassist.retrieval.store import ChunkStore, point_id
from tests.unit.fakes import CORPUS, FakeDense, FakeSparse, ReverseReranker


@pytest.fixture
def store() -> ChunkStore:
    s = ChunkStore(QdrantClient(":memory:"), "test")
    s.recreate()
    s.index(CORPUS, FakeDense(), FakeSparse(), batch_size=2)
    return s


def test_point_id_is_stable_uuid() -> None:
    assert point_id("gdpr:art-17") == point_id("gdpr:art-17")
    assert point_id("gdpr:art-17") != point_id("gdpr:art-20")


def test_index_stores_every_chunk_with_payload(store: ChunkStore) -> None:
    assert store.count() == len(CORPUS)
    store.recreate()  # recreate drops the old data
    assert store.count() == 0


def test_naive_search_finds_matching_article(store: ChunkStore) -> None:
    retriever = Retriever(store, FakeDense(), FakeSparse())
    results = retriever.search("droit à l'effacement", top_k=1, mode=Mode.NAIVE)
    assert [c.id for c in results] == ["gdpr:art-17"]
    assert results[0].url == "https://example.test"  # full chunk rebuilt from the payload


def test_hybrid_search_fuses_and_filters(store: ChunkStore) -> None:
    retriever = Retriever(store, FakeDense(), FakeSparse())
    results = retriever.search("notification", top_k=5, regulations=["dora"])
    assert [c.id for c in results] == ["dora:art-19"]


def test_hybrid_search_applies_reranker(store: ChunkStore) -> None:
    reranker = ReverseReranker()
    retriever = Retriever(store, FakeDense(), FakeSparse(), reranker)
    results = retriever.search("notification d'une violation", top_k=2)
    assert reranker.seen[0] == "gdpr:art-33"  # best fused candidate goes in first…
    assert [c.id for c in results] == list(reversed(reranker.seen))[:2]  # …reranker decides


def test_cli_index_and_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: ChunkStore
) -> None:
    processed = tmp_path / "processed"
    processed.mkdir()
    (processed / "chunks.jsonl").write_text(
        "".join(c.model_dump_json() + "\n" for c in CORPUS), encoding="utf-8"
    )
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setattr(factory, "build_store", lambda _: store)
    monkeypatch.setattr(factory, "build_embedder", lambda _: FakeDense())
    monkeypatch.setattr("regassist.cli.Bm25Encoder", lambda _: FakeSparse())
    monkeypatch.setattr(
        factory, "build_retriever", lambda _s, rerank: Retriever(store, FakeDense(), FakeSparse())
    )

    indexed = CliRunner().invoke(app, ["index"])
    assert indexed.exit_code == 0, indexed.output
    assert "5 points indexed" in indexed.output

    found = CliRunner().invoke(app, ["search", "portabilité des données", "--top-k", "1"])
    assert found.exit_code == 0, found.output
    assert "[gdpr:art-20]" in found.output


def test_build_embedder_requires_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    from regassist.config import Settings

    with pytest.raises(RuntimeError, match="MISTRAL_API_KEY"):
        factory.build_embedder(Settings(_env_file=None))  # type: ignore[call-arg]
