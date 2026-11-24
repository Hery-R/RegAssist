"""Découpe le HTML d'un règlement EUR-Lex en morceaux citables.

Le HTML d'EUR-Lex expose la structure juridique dans les attributs id :
  cpt_III          chapitre III (son titre est dans `cpt_III.tit_1`)
  cpt_III.sct_2    section 2 du chapitre III
  art_17           article 17 (son titre est dans `p.oj-sti-art`)
  017.001          paragraphe 1 de l'article 17
  anx_III          annexe III
  rct_42           considérant 42
Les points comme « a) » sont des tableaux à deux cellules : étiquette | texte.
"""

from __future__ import annotations

import re
import warnings

from bs4 import BeautifulSoup, Tag, XMLParsedAsHTMLWarning

from regassist.ingestion.models import Chunk, Regulation

# EUR-Lex sert du XHTML : l'avertissement « XML lu comme HTML » est sans objet ici.
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

# Au-delà de cette taille, un article ou une annexe sans paragraphes numérotés est
# découpé par point (a, b, c…) ; sinon il resterait un seul morceau trop long.
MAX_UNSPLIT_CHARS = 2000

# Motifs des attributs id d'EUR-Lex (voir l'en-tête du fichier).
ARTICLE_ID = re.compile(r"art_(\d+[a-z]*)")
PARAGRAPH_ID = re.compile(r"\d{3}\.(\d{3})")
ANNEX_ID = re.compile(r"anx_([IVXLC]+)")
RECITAL_ID = re.compile(r"rct_(\d+)")
CHAPTER_ID = re.compile(r"cpt_[^.]+")
SECTION_ID = re.compile(r"cpt_[^.]+\.sct_[^.]+")


def parse_regulation(html: str, reg: Regulation) -> list[Chunk]:
    """Point d'entrée : tous les morceaux (considérants, articles, annexes) d'un règlement."""
    soup = BeautifulSoup(html, "lxml")
    for marker in soup.select(".oj-note-tag"):  # appels de note « (1) » : du bruit
        marker.decompose()

    chunks: list[Chunk] = []
    # Chaque <div> qui a un id : son id dit ce qu'il contient.
    for div in soup.find_all("div", id=True):
        div_id = _id(div)
        if m := RECITAL_ID.fullmatch(div_id):
            chunks.append(_recital(div, m.group(1), reg))
        elif m := ARTICLE_ID.fullmatch(div_id):
            chunks.extend(_article(div, m.group(1), reg))
        elif m := ANNEX_ID.fullmatch(div_id):
            chunks.extend(_annex(div, m.group(1), reg))
    return chunks


def _recital(div: Tag, number: str, reg: Regulation) -> Chunk:
    """Un considérant = un seul morceau."""
    cells = div.find_all("td")  # cellule 1 = « (42) », cellule 2 = le texte
    return Chunk(
        id=f"{reg.code}:rct-{number}",
        regulation=reg.code,
        kind="recital",
        number=number,
        text=_text(cells[-1] if cells else div),
        url=f"{reg.url}#{div['id']}",
    )


def _article(div: Tag, number: str, reg: Regulation) -> list[Chunk]:
    """Un morceau par paragraphe numéroté ; sinon, découpage par point."""
    title = div.find("p", class_="oj-sti-art")
    common = {  # champs communs à tous les morceaux de l'article
        "regulation": reg.code,
        "kind": "article",
        "number": number,
        "title": _text(title) if title else None,
        "chapter": _ancestor_heading(div, CHAPTER_ID),
        "section": _ancestor_heading(div, SECTION_ID),
        "url": f"{reg.url}#{div['id']}",
    }
    prefix = f"{reg.code}:art-{number}"

    children = div.find_all(recursive=False)
    paragraphs = [c for c in children if PARAGRAPH_ID.fullmatch(_id(c))]
    if paragraphs:
        chunks = []
        for p in paragraphs:
            n = str(int(_id(p).split(".")[1]))  # « 017.001 » -> « 1 »
            chunks.append(Chunk(id=f"{prefix}:{n}", paragraph=n, text=_text(p), **common))
        return chunks

    # Pas de paragraphes numérotés (ex. article de définitions) : découpage par point.
    body = [c for c in children if not _is_heading(c)]
    return [
        Chunk(id=f"{prefix}:{point}" if point else prefix, paragraph=point, text=text, **common)
        for point, text in _split_points(body)
    ]


def _annex(div: Tag, number: str, reg: Regulation) -> list[Chunk]:
    """Annexe : découpée par point si elle est longue (ex. annexe III, point 5 = crédit)."""
    headings = div.find_all("p", class_="oj-doc-ti", recursive=False)  # « ANNEXE III », titre
    body = [c for c in div.find_all(recursive=False) if c not in headings]
    prefix = f"{reg.code}:anx-{number}"
    return [
        Chunk(
            id=f"{prefix}:{point}" if point else prefix,
            regulation=reg.code,
            kind="annex",
            number=number,
            title=_text(headings[1]) if len(headings) > 1 else None,
            paragraph=point,
            text=text,
            url=f"{reg.url}#{div['id']}",
        )
        for point, text in _split_points(body)
    ]


def _split_points(elements: list[Tag]) -> list[tuple[str | None, str]]:
    """Renvoie [(point, texte)] : tout le corps s'il est court, sinon une entrée par point.

    Les annexes regroupent des points sous des titres (« Section A », « 1. Schengen ») :
    leurs points deviennent « A.1 », « 1.a »… Le texte libre est rattaché au point
    qu'il introduit ou qu'il suit : rien n'est perdu.
    """
    texts = [(e, t) for e in elements if (t := _text(e))]
    full = "\n".join(t for _, t in texts)
    if not full:
        return []
    # Court, ou sans aucun point repérable : un seul morceau.
    if len(full) <= MAX_UNSPLIT_CHARS or not any(_point_label(e) or _group(e) for e, _ in texts):
        return [(None, full)]

    points: list[tuple[str | None, str]] = []
    group: str | None = None
    pending = ""  # texte en attente du prochain point (introduction ou titre de groupe)

    def flush() -> None:
        """Enregistre le texte en attente comme une entrée à part."""
        nonlocal pending
        if pending:
            points.append((group, pending))
            pending = ""

    for e, text in texts:
        if new_group := _group(e):  # nouveau titre de groupe
            flush()
            group, pending = new_group, text
        elif label := _point_label(e):  # nouveau point : il emporte le texte en attente
            points.append((f"{group}.{label}" if group else label, f"{pending}\n{text}".strip()))
            pending = ""
        elif pending or not points:  # texte d'introduction
            pending = f"{pending}\n{text}".strip()
        else:  # texte qui suit un point : il appartient à ce point
            last_label, last_text = points[-1]
            points[-1] = (last_label, f"{last_text}\n{text}")
    flush()
    return points


def _group(e: Tag) -> str | None:
    """Titre de groupe d'annexe « Section A - … » / « 1. Schengen » -> « A » / « 1 »."""
    if "oj-ti-grseq-1" not in _classes(e):
        return None
    m = re.match(r"(?:Section\s+)?([A-Z]|\d+)\b", _clean(e.get_text()))
    return m.group(1) if m else None


def _point_label(e: Tag) -> str | None:
    """Étiquette « 12) » / « 5. » / « a) » en 1re cellule d'un point -> « 12 » / « 5 » / « a »."""
    first_cell = e.find("td") if e.name == "table" else None
    if first_cell is None:
        return None
    m = re.fullmatch(r"\(?([0-9a-z]+)[).]?", _clean(first_cell.get_text()))
    return m.group(1) if m else None


def _ancestor_heading(div: Tag, pattern: re.Pattern[str]) -> str | None:
    """« Chapitre III — Droits de la personne concernée » : titre du parent le plus proche."""
    for parent in div.parents:
        if pattern.fullmatch(_id(parent)):
            label = parent.find("p", recursive=False)  # « CHAPITRE III »
            title = parent.find("div", class_="eli-title", recursive=False)
            parts = [_text(t) for t in (label, title) if t]
            if parts:  # « CHAPITRE III » -> « Chapitre III »
                word, _, rest = parts[0].partition(" ")
                parts[0] = f"{word.capitalize()} {rest}".strip()
            return " — ".join(parts)
    return None


def _is_heading(e: Tag) -> bool:
    """Titre d'article : déjà dans `title`, donc exclu du texte."""
    return bool({"eli-title", "oj-ti-art"} & set(_classes(e)))


def _id(e: Tag) -> str:
    """Attribut id, ou chaîne vide."""
    return str(e.get("id") or "")


def _classes(e: Tag) -> list[str]:
    """Classes CSS de l'élément."""
    return list(e.get_attribute_list("class"))


def _text(e: Tag) -> str:
    """Une ligne par paragraphe ou point ; l'étiquette « a) » est collée au texte qui suit."""
    paragraphs = e.find_all("p") or [e]
    lines: list[str] = []
    label = ""
    for p in paragraphs:
        text = _clean(p.get_text(" "))
        if not text:
            continue
        cell = p.find_parent("td")
        if cell is not None and cell.find_next_sibling("td") is not None:  # cellule étiquette
            label = f"{label} {text}".strip()
            continue
        lines.append(f"{label} {text}".strip())
        label = ""
    return "\n".join(lines)


def _clean(s: str) -> str:
    """Espaces normalisés (y compris insécables)."""
    s = re.sub(r"\s+", " ", s.replace("\xa0", " ")).strip()
    return re.sub(r"\s+([,.;:)])", r"\1", s)  # « point a ) » -> « point a) »
