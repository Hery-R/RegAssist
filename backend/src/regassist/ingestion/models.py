"""Modèle de données : un morceau de règlement qu'on peut citer."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

# Les trois types de texte qu'on découpe dans un règlement.
Kind = Literal["article", "annex", "recital"]


class Regulation(BaseModel):
    """Un règlement européen du corpus."""

    code: str  # identifiant court, utilisé dans les ids : "gdpr"
    celex: str  # identifiant EUR-Lex : "32016R0679"
    name: str  # nom affiché : "RGPD"

    @property
    def url(self) -> str:
        """Page HTML en français du règlement sur EUR-Lex."""
        return f"https://eur-lex.europa.eu/legal-content/FR/TXT/HTML/?uri=CELEX:{self.celex}"


# Le corpus : les trois règlements couverts par l'assistant.
REGULATIONS = [
    Regulation(code="aiact", celex="32024R1689", name="AI Act"),
    Regulation(code="gdpr", celex="32016R0679", name="RGPD"),
    Regulation(code="dora", celex="32022R2554", name="DORA"),
]


class Chunk(BaseModel):
    """Plus petite unité recherchée : paragraphe d'article, point d'annexe ou considérant."""

    id: str  # ex. "gdpr:art-17:1", "aiact:anx-III:5", "gdpr:rct-42"
    regulation: str  # Regulation.code
    kind: Kind
    number: str  # numéro d'article / d'annexe / de considérant : "17", "III", "42"
    title: str | None = None  # titre de l'article ou de l'annexe
    paragraph: str | None = None  # numéro du paragraphe ou du point
    chapter: str | None = None  # ex. "Chapitre III — Droits de la personne concernée"
    section: str | None = None
    text: str
    url: str  # lien EUR-Lex avec ancre vers l'article

    @property
    def embedding_text(self) -> str:
        """Texte envoyé à l'embedder : un en-tête de contexte, puis le texte du morceau.

        Sans l'en-tête, « 1. La personne concernée a le droit… » ne dit pas de quel
        article il s'agit ; avec, la recherche « article 17 RGPD » le retrouve.
        """
        header = " | ".join(
            p
            for p in (
                f"{self.citation} — {self.title}" if self.title else self.citation,
                self.chapter,
                self.section,
            )
            if p  # on saute les parties absentes (None)
        )
        return f"{header}\n{self.text}"

    @property
    def citation(self) -> str:
        """Référence lisible, ex. « RGPD, art. 17, §1 »."""
        name = next(r.name for r in REGULATIONS if r.code == self.regulation)
        label = {"article": "art.", "annex": "annexe", "recital": "considérant"}[self.kind]
        ref = f"{name}, {label} {self.number}"
        if self.paragraph:
            # « §1 » pour un article, « point 5 » pour une annexe
            ref += f", §{self.paragraph}" if self.kind == "article" else f", point {self.paragraph}"
        return ref
