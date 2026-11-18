import fastembed
import numpy as np
import pytest

from regassist.retrieval.encoders import Bm25Encoder, LocalDenseEncoder


class _RecordingModel:
    """Stands in for fastembed.TextEmbedding: records inputs, returns 3-d vectors."""

    inputs: list[str] = []

    def __init__(self, model: str, cache_dir: str | None = None) -> None:
        pass

    def embed(self, texts: list[str], **_: object) -> list[np.ndarray]:
        _RecordingModel.inputs.extend(texts)
        return [np.array([1.0, 0.0, 0.0]) for _ in texts]


def test_dense_encoder_adds_model_prefixes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fastembed, "TextEmbedding", _RecordingModel)
    _RecordingModel.inputs = []
    encoder = LocalDenseEncoder("google/embeddinggemma-300m")

    assert encoder.dim == 3
    assert encoder.embed_query("droit à l'oubli") == [1.0, 0.0, 0.0]
    encoder.embed_documents(["Article 17"])
    assert _RecordingModel.inputs[-2:] == [
        "task: search result | query: droit à l'oubli",
        "title: none | text: Article 17",
    ]


def test_dense_encoder_without_known_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fastembed, "TextEmbedding", _RecordingModel)
    _RecordingModel.inputs = []
    LocalDenseEncoder("some/other-model").embed_documents(["Article 17"])
    assert _RecordingModel.inputs[-1] == "Article 17"


def test_bm25_french_stemming_matches_inflections(tmp_path_factory: pytest.TempPathFactory) -> None:
    """Real fastembed BM25 (small download, cached): 'notifie' and 'notification' share a stem."""
    bm25 = Bm25Encoder(tmp_path_factory.getbasetemp() / "models")
    doc = bm25.encode_documents(["Le responsable notifie la violation à l'autorité."])[0]
    query = bm25.encode_query("notification des violations")
    assert set(doc.indices) & set(query.indices)
    assert not set(bm25.encode_query("le la les de des").indices)  # stopwords removed
