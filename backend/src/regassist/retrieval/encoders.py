"""Texte -> vecteurs, calculés en local avec fastembed (ONNX : ni clé API, ni PyTorch).

Dense : un modèle d'embedding multilingue (le sens). Sparse : BM25 avec racinisation
française (les mots exacts). Chaque encodeur est décrit par un Protocol : les tests
le remplacent par un faux.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from qdrant_client import models

if TYPE_CHECKING:
    from pathlib import Path


class DenseEncoder(Protocol):
    """Ce qu'on attend d'un encodeur dense, quel que soit le modèle."""

    dim: int  # taille des vecteurs (768 pour embeddinggemma)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Vecteurs des morceaux à indexer."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Vecteur d'une question."""
        ...


class SparseEncoder(Protocol):
    """Ce qu'on attend d'un encodeur sparse (BM25)."""

    def encode_documents(self, texts: list[str]) -> list[models.SparseVector]:
        """Vecteurs BM25 des morceaux à indexer."""
        ...

    def encode_query(self, text: str) -> models.SparseVector:
        """Vecteur BM25 d'une question."""
        ...


# Les modèles de recherche sont entraînés avec un préfixe qui distingue requête et
# document ; fastembed les documente sans les ajouter : on le fait nous-mêmes.
PREFIXES: dict[str, tuple[str, str]] = {  # modèle : (préfixe requête, préfixe document)
    "google/embeddinggemma-300m": ("task: search result | query: ", "title: none | text: "),
    "intfloat/multilingual-e5-large": ("query: ", "passage: "),
}


class LocalDenseEncoder:
    """Embeddings multilingues sur CPU, avec les préfixes requête/document du modèle."""

    def __init__(self, model: str, cache_dir: Path | None = None) -> None:
        """Charge le modèle (téléchargé au 1er usage) et mesure sa dimension."""
        from fastembed import TextEmbedding  # import lourd : seulement si on s'en sert

        self.model = TextEmbedding(model, cache_dir=str(cache_dir) if cache_dir else None)
        self.query_prefix, self.document_prefix = PREFIXES.get(model, ("", ""))
        self.dim = len(self.embed_query("dimension probe"))  # on mesure la taille réelle

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Ajoute le préfixe document, puis encode par lots de 16."""
        prefixed = [self.document_prefix + t for t in texts]
        return [v.tolist() for v in self.model.embed(prefixed, batch_size=16)]

    def embed_query(self, text: str) -> list[float]:
        """Ajoute le préfixe requête, puis encode."""
        return [float(x) for x in next(iter(self.model.embed([self.query_prefix + text])))]


class Bm25Encoder:
    """Poids BM25 des mots, avec racinisation et mots vides français.

    Qdrant applique la partie IDF au moment de la requête (`modifier=IDF`) :
    les documents ne portent que la fréquence de chaque mot.
    """

    def __init__(self, cache_dir: Path | None = None) -> None:
        """Charge le modèle BM25 français (téléchargé au 1er usage)."""
        from fastembed import SparseTextEmbedding

        self.model = SparseTextEmbedding(
            "Qdrant/bm25", language="french", cache_dir=str(cache_dir) if cache_dir else None
        )

    def encode_documents(self, texts: list[str]) -> list[models.SparseVector]:
        """Poids BM25 de chaque morceau."""
        return [_to_qdrant(e) for e in self.model.embed(texts)]

    def encode_query(self, text: str) -> models.SparseVector:
        """Mots de la question (query_embed : chaque mot compte une fois)."""
        return _to_qdrant(next(iter(self.model.query_embed(text))))


def _to_qdrant(embedding: object) -> models.SparseVector:
    """Format fastembed (tableaux numpy) -> format Qdrant (listes d'indices et de poids)."""
    return models.SparseVector(
        indices=embedding.indices.tolist(),  # type: ignore[attr-defined]
        values=embedding.values.tolist(),  # type: ignore[attr-defined]
    )
