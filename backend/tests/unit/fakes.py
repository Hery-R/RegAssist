"""Faux déterministes qui remplacent les modèles et le réseau dans les tests."""

import math
import re
import zlib
from typing import Any

from qdrant_client import models

from regassist.ingestion.models import Chunk


def _words(text: str) -> list[str]:
    """Mots en minuscules."""
    return re.findall(r"\w+", text.lower())


def _hash(word: str, size: int) -> int:
    """Numéro stable d'un mot (crc32), entre 0 et size - 1."""
    return zlib.crc32(word.encode()) % size


class FakeDense:
    """Sac de mots haché en vecteur normalisé : mots communs -> cosinus élevé."""

    dim = 64

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Même calcul que pour une question."""
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        """Compte les mots hachés, puis normalise le vecteur (longueur 1)."""
        v = [0.0] * self.dim
        for w in _words(text):
            v[_hash(w, self.dim)] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]


class FakeSparse:
    """Nombre d'occurrences de chaque mot, indexé par son numéro haché."""

    def _vector(self, text: str) -> models.SparseVector:
        """Compte chaque mot haché."""
        counts: dict[int, float] = {}
        for w in _words(text):
            i = _hash(w, 100_000)
            counts[i] = counts.get(i, 0.0) + 1.0
        return models.SparseVector(indices=list(counts), values=list(counts.values()))

    def encode_documents(self, texts: list[str]) -> list[models.SparseVector]:
        """Vecteurs sparse des morceaux."""
        return [self._vector(t) for t in texts]

    def encode_query(self, text: str) -> models.SparseVector:
        """Vecteur sparse de la question."""
        return self._vector(text)


class ReverseReranker:
    """Note ce qu'il reçoit et le renvoie à l'envers : prouve que le reranker est utilisé."""

    def __init__(self) -> None:
        """Rien vu au départ."""
        self.seen: list[str] = []

    def rerank(self, query: str, chunks: list[Chunk], top_k: int) -> list[Chunk]:
        """Note les ids reçus et renvoie la liste à l'envers."""
        self.seen = [c.id for c in chunks]
        return list(reversed(chunks))[:top_k]


def chunk(cid: str, text: str, regulation: str = "gdpr") -> Chunk:
    """Un morceau minimal pour les tests."""
    return Chunk(
        id=cid,
        regulation=regulation,
        kind="article",
        number=cid.split("-")[-1],
        text=text,
        url="https://example.test",
    )


# Faux corpus : 5 morceaux sur 3 règlements.
CORPUS = [
    chunk("gdpr:art-17", "droit à l'effacement des données personnelles"),
    chunk("gdpr:art-20", "droit à la portabilité des données"),
    chunk("gdpr:art-33", "notification d'une violation de données à l'autorité de contrôle"),
    chunk(
        "aiact:art-5", "pratiques d'intelligence artificielle interdites notation sociale", "aiact"
    ),
    chunk("dora:art-19", "notification des incidents majeurs liés aux TIC", "dora"),
]


class ScriptedLLM:
    """Renvoie des réponses écrites à l'avance, dans l'ordre, et note chaque prompt reçu."""

    def __init__(self, *replies: Any) -> None:
        """Réponses à renvoyer, dans l'ordre."""
        self.replies = list(replies)
        self.calls: list[str] = []
        self.strong: list[bool] = []  # choix du modèle de chaque appel JSON

    def complete(self, system: str, user: str) -> str:
        """Renvoie la réponse suivante (texte)."""
        self.calls.append(user)
        reply: str = self.replies.pop(0)
        return reply

    def complete_json(self, system: str, user: str, *, strong: bool = False) -> dict[str, Any]:
        """Renvoie la réponse suivante (dict) et note le choix du modèle."""
        self.calls.append(user)
        self.strong.append(strong)
        reply: dict[str, Any] = self.replies.pop(0)
        return reply
