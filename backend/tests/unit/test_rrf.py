"""Tests de la fusion RRF."""

import pytest

from regassist.retrieval.rrf import rrf


def test_document_ranked_well_in_both_lists_wins() -> None:
    """Un document bien classé dans les deux listes passe devant."""
    dense = ["a", "b", "c"]
    sparse = ["b", "d", "a"]
    fused = [doc for doc, _ in rrf([dense, sparse])]
    assert fused[:2] == ["b", "a"]  # b : rangs 2+1, a : rangs 1+3
    assert set(fused) == {"a", "b", "c", "d"}


def test_scores_follow_the_formula() -> None:
    """Les scores suivent 1 / (k + rang)."""
    scores = dict(rrf([["a", "b"], ["a"]], k=60))
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 61)
    assert scores["b"] == pytest.approx(1 / 62)


def test_empty_input() -> None:
    """Entrée vide -> sortie vide."""
    assert rrf([]) == []
    assert rrf([[], []]) == []
