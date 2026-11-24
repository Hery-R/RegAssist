"""Tests de la recherche (Qdrant en mémoire, encodeurs factices)."""

from pathlib import Path

import pytest
from qdrant_client import QdrantClient
from typer.testing import CliRunner

from regassist.cli import app
from regassist.retrieval import factory
from regassist.retrieval.retriever import Mode, Retriever
from regassist.retrieval.rrf import rrf
from regassist.retrieval.store import ChunkStore, point_id
from tests.unit.fakes import CORPUS, FakeDense, FakeSparse, ReverseReranker


@pytest.fixture
def store() -> ChunkStore:
    """Collection en mémoire remplie avec le faux corpus."""
    s = ChunkStore(QdrantClient(":memory:"), "test")
    s.recreate(FakeDense.dim)
    s.index(CORPUS, FakeDense(), FakeSparse(), batch_size=2)
    return s


def test_point_id_is_stable_uuid() -> None:
    """Même id -> même UUID ; ids différents -> UUID différents."""
    assert point_id("gdpr:art-17") == point_id("gdpr:art-17")
    assert point_id("gdpr:art-17") != point_id("gdpr:art-20")


def test_index_stores_every_chunk_with_payload(store: ChunkStore) -> None:
    """Tous les morceaux sont indexés ; recreate vide la collection."""
    assert store.count() == len(CORPUS)
    store.recreate(FakeDense.dim)  # recreate efface les anciennes données
    assert store.count() == 0


def test_naive_search_finds_matching_article(store: ChunkStore) -> None:
    """naive trouve le bon article et rend le morceau complet."""
    retriever = Retriever(store, FakeDense(), FakeSparse())
    results = retriever.search("droit à l'effacement", top_k=1, mode=Mode.NAIVE)
    assert [c.id for c in results] == ["gdpr:art-17"]
    assert results[0].url == "https://example.test"  # morceau complet reconstruit depuis le payload


def test_hybrid_search_fuses_and_filters(store: ChunkStore) -> None:
    """hybrid fusionne et respecte le filtre par règlement."""
    retriever = Retriever(store, FakeDense(), FakeSparse())
    results = retriever.search("notification", top_k=5, regulations=["dora"])
    assert [c.id for c in results] == ["dora:art-19"]


def test_hybrid_search_fuses_the_reranker_as_a_third_vote(store: ChunkStore) -> None:
    """Le reranker est fusionné comme 3e vote RRF."""
    query = "notification d'une violation"
    reranker = ReverseReranker()
    results = Retriever(store, FakeDense(), FakeSparse(), reranker).search(query, top_k=5)
    dense = [c.id for c in store.search(FakeDense().embed_query(query), 20)]
    bm25 = [c.id for c in store.search(FakeSparse().encode_query(query), 20)]

    assert reranker.seen == [
        cid for cid, _ in rrf([dense, bm25])
    ]  # candidats : fusion dense + BM25
    expected = [cid for cid, _ in rrf([dense, bm25, list(reversed(reranker.seen))])]
    assert [c.id for c in results] == expected[:5]
    # 1er pour dense et BM25 : un seul vote contraire ne suffit pas à le faire descendre
    assert results[0].id == "gdpr:art-33"


def test_cli_index_and_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: ChunkStore
) -> None:
    """Les commandes index et search fonctionnent de bout en bout."""
    processed = tmp_path / "processed"
    processed.mkdir()
    (processed / "chunks.jsonl").write_text(
        "".join(c.model_dump_json() + "\n" for c in CORPUS), encoding="utf-8"
    )
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setattr(factory, "build_store", lambda _: store)
    monkeypatch.setattr(factory, "build_dense", lambda _: FakeDense())
    monkeypatch.setattr(factory, "build_sparse", lambda _: FakeSparse())
    monkeypatch.setattr(
        factory, "build_retriever", lambda _s, rerank: Retriever(store, FakeDense(), FakeSparse())
    )

    indexed = CliRunner().invoke(app, ["index"])
    assert indexed.exit_code == 0, indexed.output
    assert "5 points indexed" in indexed.output

    found = CliRunner().invoke(app, ["search", "portabilité des données", "--top-k", "1"])
    assert found.exit_code == 0, found.output
    assert "[gdpr:art-20]" in found.output
