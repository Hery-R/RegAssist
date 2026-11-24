"""Tests du découpage HTML EUR-Lex, sur le mini-règlement d'eurlex_sample."""

import pytest

from regassist.ingestion.models import Chunk, Regulation
from regassist.ingestion.parser import parse_regulation
from tests.unit.eurlex_sample import HTML

REG = Regulation(code="gdpr", celex="32016R0679", name="RGPD")


@pytest.fixture(scope="module")
def chunks() -> dict[str, Chunk]:
    """Morceaux du mini-règlement, par id (calculés une fois pour le fichier)."""
    return {c.id: c for c in parse_regulation(HTML, REG)}


def test_article_paragraphs_with_points(chunks: dict[str, Chunk]) -> None:
    """Article à paragraphes : points a) b) inclus, titre, chapitre et section."""
    c = chunks["gdpr:art-17:1"]
    assert c.title == "Droit à l'effacement"
    assert c.chapter == "Chapitre III — Droits"
    assert c.section == "Section 3 — Effacement"
    assert c.text.splitlines() == [
        "1. La personne a le droit d'obtenir l'effacement lorsque:",
        "a) les données ne sont plus nécessaires;",
        "b) la personne retire son consentement.",
    ]
    assert c.citation == "RGPD, art. 17, §1"
    assert c.url.endswith("CELEX:32016R0679#art_17")
    assert "gdpr:art-17:2" in chunks


def test_short_article_without_paragraphs_is_one_chunk(chunks: dict[str, Chunk]) -> None:
    """Article court sans paragraphes : un seul morceau."""
    c = chunks["gdpr:art-1"]
    assert c.paragraph is None
    assert c.section is None
    assert c.text == "Le présent règlement fixe des règles."  # appel de note retiré


def test_long_article_is_split_by_point(chunks: dict[str, Chunk]) -> None:
    """Long article sans paragraphes : un morceau par point."""
    points = [c for c in chunks.values() if c.number == "2"]
    assert [c.paragraph for c in points] == [str(i) for i in range(1, 11)]
    assert points[0].text.startswith("Aux fins du présent règlement")  # l'introduction est gardée
    assert chunks["gdpr:art-2:3"].citation == "RGPD, art. 2, §3"


def test_annex_points_are_grouped_by_section(chunks: dict[str, Chunk]) -> None:
    """Annexe : points numérotés par section (A.1, A.2, B.1)."""
    annex = [c for c in chunks.values() if c.kind == "annex"]
    assert [c.id for c in annex] == ["gdpr:anx-VIII:A.1", "gdpr:anx-VIII:A.2", "gdpr:anx-VIII:B.1"]
    assert annex[0].title == "Informations à fournir"
    assert annex[0].citation == "RGPD, annexe VIII, point A.1"


def test_recital(chunks: dict[str, Chunk]) -> None:
    """Considérant : un morceau, cité « considérant 1 »."""
    c = chunks["gdpr:rct-1"]
    assert c.text == "Considérant un."
    assert c.citation == "RGPD, considérant 1"
