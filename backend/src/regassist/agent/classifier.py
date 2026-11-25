"""Classification d'un système d'IA selon les niveaux de risque de l'AI Act.

    grille fixe (art. 5, 6, 50, annexe III) + recherche sur la description
        -> grand modèle en JSON -> validation Pydantic -> citations vérifiées en code

L'AI Act énumère lui-même ses catégories : on donne toujours cette grille au modèle,
au lieu d'espérer qu'une recherche la retrouve. La recherche ajoute le contexte propre
au cas (exceptions, secteur, définitions).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from langfuse import get_client, observe
from pydantic import BaseModel, Field, ValidationError

from regassist.agent.graph import Citation, citations, normalize_citations, passages
from regassist.config import REPO_ROOT

if TYPE_CHECKING:
    from pathlib import Path

    from regassist.agent.llm import LLM
    from regassist.ingestion.models import Chunk
    from regassist.retrieval.retriever import Retriever

RiskLevel = Literal["prohibited", "high", "limited", "minimal"]

# La grille : pratiques interdites, règles du haut risque, liste de l'annexe III, transparence.
GRID = [
    "aiact:art-5:1",
    *[f"aiact:art-6:{i}" for i in (1, 2, 3)],
    *[f"aiact:anx-III:{i}" for i in range(1, 9)],
    *[f"aiact:art-50:{i}" for i in range(1, 5)],
]
CONTEXT_K = 4  # passages ajoutés par la recherche sur la description

CLASSIFY_PROMPT = """Tu classes un système d'IA selon l'AI Act, UNIQUEMENT à partir des \
extraits numérotés fournis.
Applique les niveaux dans cet ordre et retiens le premier qui s'applique :
1. "prohibited" : pratique interdite par l'article 5.
2. "high" : système à haut risque (article 6, annexe III ou produit de l'annexe I), sauf \
exception prévue par le texte (ex. détection de fraude financière, article 6 §3).
3. "limited" : seulement des obligations de transparence (article 50 : dialogue avec des \
personnes, contenu généré, hypertrucage, reconnaissance des émotions).
4. "minimal" : aucune de ces catégories.
Réponds en JSON :
{"risk_level": "prohibited|high|limited|minimal",
 "justification": "2 à 4 phrases ; cite chaque règle avec son numéro d'extrait : [1]",
 "obligations": ["principale obligation qui en découle, citée [n]", "..."]}
"obligations" : 3 au plus ; [] pour "prohibited" (le système est interdit) et "minimal".
Ce n'est pas un avis juridique : décris la règle, ne conseille pas."""


class _Draft(BaseModel):
    """Ce que le modèle doit renvoyer ; Pydantic refuse tout autre format."""

    risk_level: RiskLevel
    justification: str = Field(min_length=1)
    obligations: list[str] = Field(default_factory=list, max_length=3)


class Classification(BaseModel):
    """Résultat public : niveau, justification, obligations et sources vérifiées."""

    risk_level: RiskLevel
    justification: str
    obligations: list[str]
    citations: list[Citation]  # seulement les [n] qui renvoient à un extrait fourni
    grounded: bool  # False : niveau non minimal sans aucune source valide -> à revoir


def sources_for(retriever: Retriever, description: str) -> list[Chunk]:
    """La grille fixe, puis les passages de l'AI Act les plus proches de la description."""
    grid = retriever.store.get(GRID)
    found = retriever.search(description, CONTEXT_K + len(GRID), regulations=["aiact"])
    known = {c.id for c in grid}
    return grid + [c for c in found if c.id not in known][:CONTEXT_K]


def draft(llm: LLM, user: str) -> _Draft:
    """Demande le JSON au grand modèle ; s'il ne respecte pas le format, une seule relance."""
    reply = llm.complete_json(CLASSIFY_PROMPT, user, strong=True)
    try:
        return _Draft.model_validate(reply)
    except ValidationError as e:  # on montre l'erreur au modèle pour qu'il corrige
        retry = f"{user}\n\nTa réponse précédente était invalide :\n{e}\nCorrige-la."
        return _Draft.model_validate(llm.complete_json(CLASSIFY_PROMPT, retry, strong=True))


@observe(name="classify", as_type="agent", capture_input=False, capture_output=False)
def classify(llm: LLM, retriever: Retriever, description: str) -> Classification:
    """Classe le système décrit ; la trace Langfuse garde la description et le résultat."""
    chunks = sources_for(retriever, description)
    user = f"Extraits :\n\n{passages(chunks)}\n\nSystème d'IA à classer :\n{description}"
    d = draft(llm, user)
    justification = normalize_citations(d.justification)  # 【1】 -> [1]
    obligations = [normalize_citations(o) for o in d.obligations]
    cited = citations(" ".join([justification, *obligations]), chunks)  # [n] inventés ignorés
    result = Classification(
        risk_level=d.risk_level,
        justification=justification,
        obligations=obligations,
        citations=cited,
        grounded=bool(cited) or d.risk_level == "minimal",
    )
    get_client().update_current_span(input=description, output=result.model_dump())
    return result


# --- Jeu de cas pour mesurer le classifieur --------------------------------------------

CASES_PATH = REPO_ROOT / "eval" / "classification.jsonl"


class Case(BaseModel):
    """Un système décrit, avec le niveau attendu et l'article qui le justifie."""

    id: str
    description: str
    expected: RiskLevel
    basis: str  # ex. « annexe III, point 5 b) » : pour relire le cas


def load_cases(path: Path) -> list[Case]:
    """Lit les cas de test du classifieur."""
    with path.open(encoding="utf-8") as f:
        return [Case.model_validate_json(line) for line in f if line.strip()]
