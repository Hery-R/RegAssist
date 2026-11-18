import pytest

from regassist.retrieval.encoders import Bm25Encoder


def test_bm25_french_stemming_matches_inflections(tmp_path_factory: pytest.TempPathFactory) -> None:
    """Real fastembed BM25 (small download, cached): 'notifie' and 'notification' share a stem."""
    bm25 = Bm25Encoder(tmp_path_factory.getbasetemp() / "models")
    doc = bm25.encode_documents(["Le responsable notifie la violation à l'autorité."])[0]
    query = bm25.encode_query("notification des violations")
    assert set(doc.indices) & set(query.indices)
    assert not set(bm25.encode_query("le la les de des").indices)  # stopwords removed
