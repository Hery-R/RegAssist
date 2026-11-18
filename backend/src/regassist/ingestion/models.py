"""Data model for a citable piece of regulation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

Kind = Literal["article", "annex", "recital"]


class Regulation(BaseModel):
    code: str  # short id used in chunk ids, e.g. "gdpr"
    celex: str  # EUR-Lex identifier, e.g. "32016R0679"
    name: str  # display name, e.g. "RGPD"

    @property
    def url(self) -> str:
        return f"https://eur-lex.europa.eu/legal-content/FR/TXT/HTML/?uri=CELEX:{self.celex}"


REGULATIONS = [
    Regulation(code="aiact", celex="32024R1689", name="AI Act"),
    Regulation(code="gdpr", celex="32016R0679", name="RGPD"),
    Regulation(code="dora", celex="32022R2554", name="DORA"),
]


class Chunk(BaseModel):
    """Smallest retrievable unit: an article paragraph, an annex point or a recital."""

    id: str  # e.g. "gdpr:art-17:1", "aiact:anx-III:5", "gdpr:rct-42"
    regulation: str  # Regulation.code
    kind: Kind
    number: str  # article / annex / recital number: "17", "III", "42"
    title: str | None = None  # article or annex title
    paragraph: str | None = None  # paragraph or point number inside the article / annex
    chapter: str | None = None  # e.g. "Chapitre III — Droits de la personne concernée"
    section: str | None = None
    text: str
    url: str  # EUR-Lex link with anchor to the article

    @property
    def embedding_text(self) -> str:
        """Text sent to the embedder: a context header, then the chunk text.

        'RGPD, art. 17, §1 — Droit à l'effacement | Chapitre III — … | Section 3 — …'
        lets a paragraph like "1. La personne concernée a le droit…" be found by
        queries that mention the regulation, the article or its title.
        """
        header = " | ".join(
            p
            for p in (
                f"{self.citation} — {self.title}" if self.title else self.citation,
                self.chapter,
                self.section,
            )
            if p
        )
        return f"{header}\n{self.text}"

    @property
    def citation(self) -> str:
        """Human-readable reference, e.g. 'RGPD, art. 17, §1'."""
        name = next(r.name for r in REGULATIONS if r.code == self.regulation)
        label = {"article": "art.", "annex": "annexe", "recital": "considérant"}[self.kind]
        ref = f"{name}, {label} {self.number}"
        if self.paragraph:
            ref += f", §{self.paragraph}" if self.kind == "article" else f", point {self.paragraph}"
        return ref
