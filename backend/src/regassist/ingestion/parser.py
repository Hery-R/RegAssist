"""Parse an EUR-Lex HTML regulation into citable chunks.

EUR-Lex HTML exposes the legal structure through element ids:
  cpt_III          chapter III (its title is in `cpt_III.tit_1`)
  cpt_III.sct_2    section 2 of chapter III
  art_17           article 17 (its title is in `p.oj-sti-art`)
  017.001          paragraph 1 of article 17
  anx_III          annex III
  rct_42           recital 42
Points such as "a)" are two-cell tables: label | text.
"""

from __future__ import annotations

import re
import warnings

from bs4 import BeautifulSoup, Tag, XMLParsedAsHTMLWarning

from regassist.ingestion.models import Chunk, Regulation

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

# Articles/annexes without numbered paragraphs are split by point above this size.
MAX_UNSPLIT_CHARS = 2000

ARTICLE_ID = re.compile(r"art_(\d+[a-z]*)")
PARAGRAPH_ID = re.compile(r"\d{3}\.(\d{3})")
ANNEX_ID = re.compile(r"anx_([IVXLC]+)")
RECITAL_ID = re.compile(r"rct_(\d+)")
CHAPTER_ID = re.compile(r"cpt_[^.]+")
SECTION_ID = re.compile(r"cpt_[^.]+\.sct_[^.]+")


def parse_regulation(html: str, reg: Regulation) -> list[Chunk]:
    soup = BeautifulSoup(html, "lxml")
    for marker in soup.select(".oj-note-tag"):  # footnote markers like "(1)"
        marker.decompose()

    chunks: list[Chunk] = []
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
    cells = div.find_all("td")  # cell 1 = "(42)", cell 2 = text
    return Chunk(
        id=f"{reg.code}:rct-{number}",
        regulation=reg.code,
        kind="recital",
        number=number,
        text=_text(cells[-1] if cells else div),
        url=f"{reg.url}#{div['id']}",
    )


def _article(div: Tag, number: str, reg: Regulation) -> list[Chunk]:
    title = div.find("p", class_="oj-sti-art")
    common = {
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
            n = str(int(_id(p).split(".")[1]))  # "017.001" -> "1"
            chunks.append(Chunk(id=f"{prefix}:{n}", paragraph=n, text=_text(p), **common))
        return chunks

    body = [c for c in children if not _is_heading(c)]
    return [
        Chunk(id=f"{prefix}:{point}" if point else prefix, paragraph=point, text=text, **common)
        for point, text in _split_points(body)
    ]


def _annex(div: Tag, number: str, reg: Regulation) -> list[Chunk]:
    headings = div.find_all("p", class_="oj-doc-ti", recursive=False)  # "ANNEXE III", title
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
    """Return [(point, text)]: the whole body if short, else one entry per top-level point.

    Annexes group points under numbered headings ("Section A", "1. Schengen"):
    their points become "A.1", "1.a"… Free text is kept with the point it
    introduces or follows, so nothing is dropped.
    """
    texts = [(e, t) for e in elements if (t := _text(e))]
    full = "\n".join(t for _, t in texts)
    if not full:
        return []
    if len(full) <= MAX_UNSPLIT_CHARS or not any(_point_label(e) or _group(e) for e, _ in texts):
        return [(None, full)]

    points: list[tuple[str | None, str]] = []
    group: str | None = None
    pending = ""  # text waiting for the next point (intro or group heading)

    def flush() -> None:
        nonlocal pending
        if pending:
            points.append((group, pending))
            pending = ""

    for e, text in texts:
        if new_group := _group(e):
            flush()
            group, pending = new_group, text
        elif label := _point_label(e):
            points.append((f"{group}.{label}" if group else label, f"{pending}\n{text}".strip()))
            pending = ""
        elif pending or not points:
            pending = f"{pending}\n{text}".strip()
        else:  # text after a point belongs to that point
            last_label, last_text = points[-1]
            points[-1] = (last_label, f"{last_text}\n{text}")
    flush()
    return points


def _group(e: Tag) -> str | None:
    """'Section A - …' / '1.   Schengen' / 'Section 1' annex heading -> 'A' / '1' / '1'."""
    if "oj-ti-grseq-1" not in _classes(e):
        return None
    m = re.match(r"(?:Section\s+)?([A-Z]|\d+)\b", _clean(e.get_text()))
    return m.group(1) if m else None


def _point_label(e: Tag) -> str | None:
    """'12)' / '5.' / 'a)' in the first cell of a point table -> '12' / '5' / 'a'."""
    first_cell = e.find("td") if e.name == "table" else None
    if first_cell is None:
        return None
    m = re.fullmatch(r"\(?([0-9a-z]+)[).]?", _clean(first_cell.get_text()))
    return m.group(1) if m else None


def _ancestor_heading(div: Tag, pattern: re.Pattern[str]) -> str | None:
    """'Chapitre III — Droits de la personne concernée' for the closest matching ancestor."""
    for parent in div.parents:
        if pattern.fullmatch(_id(parent)):
            label = parent.find("p", recursive=False)  # "CHAPITRE III"
            title = parent.find("div", class_="eli-title", recursive=False)
            parts = [_text(t) for t in (label, title) if t]
            if parts:  # "CHAPITRE III" -> "Chapitre III"
                word, _, rest = parts[0].partition(" ")
                parts[0] = f"{word.capitalize()} {rest}".strip()
            return " — ".join(parts)
    return None


def _is_heading(e: Tag) -> bool:
    return bool({"eli-title", "oj-ti-art"} & set(_classes(e)))


def _id(e: Tag) -> str:
    return str(e.get("id") or "")


def _classes(e: Tag) -> list[str]:
    return list(e.get_attribute_list("class"))


def _text(e: Tag) -> str:
    """One line per paragraph or point; a label cell like 'a)' is joined to the text after it."""
    paragraphs = e.find_all("p") or [e]
    lines: list[str] = []
    label = ""
    for p in paragraphs:
        text = _clean(p.get_text(" "))
        if not text:
            continue
        cell = p.find_parent("td")
        if cell is not None and cell.find_next_sibling("td") is not None:  # label cell
            label = f"{label} {text}".strip()
            continue
        lines.append(f"{label} {text}".strip())
        label = ""
    return "\n".join(lines)


def _clean(s: str) -> str:
    s = re.sub(r"\s+", " ", s.replace("\xa0", " ")).strip()
    return re.sub(r"\s+([,.;:)])", r"\1", s)  # "point a )" -> "point a)"
