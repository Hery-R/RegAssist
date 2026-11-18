"""Reciprocal Rank Fusion (Cormack et al., 2009).

Merges several ranked lists using only ranks, never raw scores, so a cosine
similarity (0..1) and a BM25 score (0..∞) can be combined without calibration:

    score(doc) = Σ over lists  1 / (k + rank_in_list)      (rank starts at 1)

k = 60 dampens the advantage of the very first ranks; it is the value from the paper.
"""

from __future__ import annotations


def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Fuse ranked lists of ids into one list of (id, score), best first."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)
