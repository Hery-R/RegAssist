"""Tests des encodeurs : préfixes du modèle dense et racinisation BM25."""

import fastembed
import numpy as np
import pytest

from regassist.retrieval.encoders import Bm25Encoder, LocalDenseEncoder


class _RecordingModel:
    """Remplace fastembed.TextEmbedding : note les entrées, renvoie des vecteurs de taille 3."""

    inputs: list[str] = []

    def __init__(self, model: str, cache_dir: str | None = None) -> None:
        """Ignore le modèle demandé."""
        pass

    def embed(self, texts: list[str], **_: object) -> list[np.ndarray]:
        """Note les textes reçus et renvoie un vecteur fixe."""
        _RecordingModel.inputs.extend(texts)
        return [np.array([1.0, 0.0, 0.0]) for _ in texts]


def test_dense_encoder_adds_model_prefixes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Les préfixes requête/document d'embeddinggemma sont ajoutés."""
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
    """Modèle inconnu : texte envoyé sans préfixe."""
    monkeypatch.setattr(fastembed, "TextEmbedding", _RecordingModel)
    _RecordingModel.inputs = []
    LocalDenseEncoder("some/other-model").embed_documents(["Article 17"])
    assert _RecordingModel.inputs[-1] == "Article 17"


def test_bm25_french_stemming_matches_inflections(tmp_path_factory: pytest.TempPathFactory) -> None:
    """Vrai BM25 fastembed (petit téléchargement) : « notifie » et « notification » ont la même racine."""
    bm25 = Bm25Encoder(tmp_path_factory.getbasetemp() / "models")
    doc = bm25.encode_documents(["Le responsable notifie la violation à l'autorité."])[0]
    query = bm25.encode_query("notification des violations")
    assert set(doc.indices) & set(query.indices)
    assert not set(bm25.encode_query("le la les de des").indices)  # mots vides retirés
