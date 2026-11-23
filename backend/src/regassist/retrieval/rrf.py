"""Reciprocal Rank Fusion, ou RRF (Cormack et al., 2009).

Fusionne plusieurs classements en n'utilisant que les rangs, jamais les scores bruts :
on combine ainsi un cosinus (0..1) et un score BM25 (0..∞) sans les calibrer.

    score(doc) = Σ sur les classements  1 / (k + rang)      (le rang commence à 1)

k = 60 atténue l'avantage des tout premiers rangs ; c'est la valeur de l'article.
"""

from __future__ import annotations


def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Fusionne des listes d'ids classées en une liste (id, score), meilleur d'abord."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            # Un document présent dans plusieurs classements cumule ses points.
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)
