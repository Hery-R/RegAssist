"""L'agent questions-réponses, sous forme de machine à états LangGraph.

    route ──► retrieve ──► grade ──► generate ──► check ──► END
      │                      │                      │
      └── hors périmètre ────┴── rien d'utile ──────┴── non appuyée ──► END (refus)

`route` reformule aussi la question dans le vocabulaire du règlement, pour la recherche
(« scoring de crédit » -> « évaluer la solvabilité … note de crédit »).

Chaque étape qui peut échouer termine le graphe par un refus explicite, plutôt qu'une supposition.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, TypedDict, cast

from langfuse import get_client, observe
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from regassist.ingestion.models import REGULATIONS, Chunk

if TYPE_CHECKING:
    from collections.abc import Callable

    from langgraph.graph.state import CompiledStateGraph

    from regassist.agent.llm import LLM
    from regassist.retrieval.retriever import Retriever

TOP_K = 5  # nombre d'extraits cherchés pour chaque question

# --- Prompts (en français : le corpus et les utilisateurs le sont) ---------------------

# Étape route : dans le périmètre ? quels règlements ? quelle requête de recherche ?
ROUTE_PROMPT = """Tu tries les questions posées à un assistant qui connaît UNIQUEMENT trois \
règlements européens : l'AI Act (code "aiact"), le RGPD (code "gdpr") et DORA (code "dora").
Réponds en JSON : {"in_scope": true|false, "regulations": [codes], "query": "..."}
- in_scope = true si la question porte sur l'un de ces règlements ou sur un sujet qu'ils encadrent \
(IA, données personnelles, résilience numérique du secteur financier).
- regulations = les codes explicitement visés par la question, [] si elle ne précise pas.
- query = une phrase affirmative (pas une question, sans le nom du règlement) qui reprend les \
termes exacts qu'emploie le texte officiel sur ce sujet, pour un moteur de recherche. \
Exemple : « Le scoring de crédit par IA est-il à haut risque ? » → « systèmes d'IA destinés à \
évaluer la solvabilité des personnes physiques ou à établir leur note de crédit »."""

# Étape grade : quels extraits trouvés servent vraiment à répondre ?
GRADE_PROMPT = """On te donne une question et des extraits numérotés de règlements européens.
Réponds en JSON : {"relevant": [numéros des extraits utiles pour répondre]}
Un extrait est utile s'il contient une partie de la réponse, ou une règle, une définition ou une \
liste nécessaire pour y répondre. [] seulement si aucun extrait n'aide à répondre."""

# Étape generate : rédiger en citant [n] (réutilisé tel quel par naive/hybrid dans l'éval).
GENERATE_PROMPT = """Tu es RegAssist, assistant en réglementation européenne.
Réponds en français, de façon précise et concise, UNIQUEMENT à partir des extraits fournis.
- Après chaque affirmation, cite l'extrait qui la justifie avec son numéro entre crochets : [1].
- N'invente aucune référence. Si les extraits ne suffisent pas, dis ce qui manque.
- Ce n'est pas un avis juridique : ne donne pas de conseil personnalisé."""

# Étape check : la réponse rédigée est-elle entièrement appuyée par les extraits ?
CHECK_PROMPT = """On te donne des extraits numérotés et une réponse qui les cite.
Vérifie que chaque affirmation de la réponse est appuyée par les extraits.
Réponds en JSON : {"grounded": true|false}"""

# --- Les trois refus possibles, affichés tels quels à l'utilisateur ---------------------
OUT_OF_SCOPE = (
    "Je ne peux répondre qu'aux questions sur l'AI Act, le RGPD et DORA. "
    "Votre question semble sortir de ce périmètre."
)
NO_SOURCE = (
    "Je n'ai trouvé aucun passage de l'AI Act, du RGPD ou de DORA qui réponde à cette question. "
    "Je préfère ne pas répondre plutôt que de risquer une information inexacte."
)
UNGROUNDED = (
    "La réponse générée n'était pas entièrement appuyée par les textes : je préfère ne pas la "
    "donner. Essayez de reformuler la question de façon plus précise."
)


class Citation(BaseModel):
    """Une source citée dans la réponse."""

    number: int  # le [n] utilisé dans le texte de la réponse
    id: str
    citation: str  # « RGPD, art. 17, §1 »
    url: str


class Answer(BaseModel):
    """Ce que l'agent renvoie : un texte cité, ou un refus."""

    text: str
    citations: list[Citation]
    refused: bool


class State(TypedDict, total=False):
    """L'état qui circule d'une étape à l'autre ; chaque étape n'en renvoie qu'une partie.

    total=False : toutes les clés sont optionnelles (elles se remplissent au fil du graphe).
    """

    question: str
    search_query: str  # la question reformulée dans le vocabulaire du règlement
    regulations: list[str]
    chunks: list[Chunk]
    answer: str
    refusal: str  # présent = le graphe s'arrête et renvoie ce refus


def passages(chunks: list[Chunk]) -> str:
    """Extraits numérotés pour le prompt : « [1] RGPD, art. 17, §1 — Titre \\n texte »."""
    return "\n\n".join(
        f"[{i}] {c.citation}{f' — {c.title}' if c.title else ''}\n{c.text}"
        for i, c in enumerate(chunks, start=1)
    )


def normalize_citations(text: str) -> str:
    """Certains modèles (gpt-oss) citent 【1】 au lieu de [1] : on unifie en [1]."""
    return re.sub(r"【\s*(\d+)\s*】", r"[\1]", text)


def cited_numbers(text: str) -> set[int]:
    """Les numéros [n] présents dans le texte."""
    return {int(n) for n in re.findall(r"\[(\d+)\]", text)}


def build_graph(llm: LLM, retriever: Retriever) -> CompiledStateGraph[State, None, State, State]:
    """Assemble les 5 étapes ; `llm` et `retriever` sont injectés (de faux dans les tests)."""

    def route(state: State) -> State:
        """Étape 1 : dans le périmètre ? quels règlements ? puis reformule la question."""
        decision = llm.complete_json(ROUTE_PROMPT, state["question"])
        if not decision.get("in_scope", False):
            return {"refusal": OUT_OF_SCOPE}
        known = {r.code for r in REGULATIONS}
        codes = [r for r in decision.get("regulations", []) if r in known]  # codes inventés ignorés
        # Pas de reformulation ? On cherche avec la question d'origine.
        return {"regulations": codes, "search_query": decision.get("query") or state["question"]}

    def retrieve(state: State) -> State:
        """Étape 2 : recherche hybride avec la question reformulée."""
        chunks = retriever.search(
            state["search_query"], TOP_K, regulations=state["regulations"] or None
        )
        return {"chunks": chunks}

    def grade(state: State) -> State:
        """Étape 3 : garde les extraits utiles ; aucun -> refus NO_SOURCE."""
        chunks = state["chunks"]
        user = f"Question : {state['question']}\n\n{passages(chunks)}"
        reply = llm.complete_json(GRADE_PROMPT, user).get("relevant", [])
        # Le modèle répond 1, "1" ou "[1]" selon les cas : on lit les numéros dans le texte.
        keep = {int(n) for n in re.findall(r"\d+", str(reply))}
        relevant = [c for i, c in enumerate(chunks, start=1) if i in keep]
        return {"chunks": relevant} if relevant else {"chunks": [], "refusal": NO_SOURCE}

    def generate(state: State) -> State:
        """Étape 4 : rédige la réponse en citant les extraits [n]."""
        user = f"Extraits :\n\n{passages(state['chunks'])}\n\nQuestion : {state['question']}"
        return {"answer": normalize_citations(llm.complete(GENERATE_PROMPT, user))}

    def check(state: State) -> State:
        """Étape 5 : réponse appuyée par les extraits ? sinon refus UNGROUNDED."""
        # 1) Contrôle en code, gratuit : au moins un [n] qui renvoie à un vrai extrait.
        valid = cited_numbers(state["answer"]) & set(range(1, len(state["chunks"]) + 1))
        if not valid:  # aucune citation (ou seulement des numéros inventés) : non appuyée
            return {"refusal": UNGROUNDED}
        # 2) Contrôle par le LLM : chaque affirmation est-elle appuyée ?
        user = f"Extraits :\n\n{passages(state['chunks'])}\n\nRéponse :\n{state['answer']}"
        # Le grand modèle vérifie : le rapide changeait d'avis sur la même réponse (phase 4).
        grounded = llm.complete_json(CHECK_PROMPT, user, strong=True).get("grounded", False)
        return {} if grounded else {"refusal": UNGROUNDED}

    def stop_if_refused(next_node: str) -> Callable[[State], str]:
        """Arête conditionnelle : aller à `next_node`, ou finir le graphe s'il y a un refus."""
        return lambda state: END if state.get("refusal") else next_node

    graph = StateGraph(State)
    for name, node in [
        ("route", route),
        ("retrieve", retrieve),
        ("grade", grade),
        ("generate", generate),
        ("check", check),
    ]:
        graph.add_node(name, observe(name=name)(node))  # un span Langfuse par étape
    # Les arêtes : le chemin normal, avec une sortie possible après route et grade.
    graph.add_edge(START, "route")
    graph.add_conditional_edges("route", stop_if_refused("retrieve"))
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", stop_if_refused("generate"))
    graph.add_edge("generate", "check")
    graph.add_edge("check", END)
    return graph.compile()


# Racine de la trace Langfuse ; entrée/sortie enregistrées à la main (lisibles, sans le graphe).
@observe(name="ask", as_type="agent", capture_input=False, capture_output=False)
def ask(graph: CompiledStateGraph[State, None, State, State], question: str) -> Answer:
    """Exécute le graphe ; la trace Langfuse garde la question et la réponse finale."""
    answer = answer_from(cast("State", graph.invoke({"question": question})))
    get_client().update_current_span(input=question, output=answer.model_dump())
    return answer


def answer_from(state: State) -> Answer:
    """État final du graphe -> réponse publique : un refus, ou un texte avec ses citations."""
    if state.get("refusal"):
        return Answer(text=state["refusal"], citations=[], refused=True)
    return Answer(
        text=state["answer"], citations=citations(state["answer"], state["chunks"]), refused=False
    )


def citations(text: str, chunks: list[Chunk]) -> list[Citation]:
    """Les [n] du texte qui renvoient à un extrait ; les numéros inventés sont ignorés."""
    return [
        Citation(number=n, id=c.id, citation=c.citation, url=c.url)
        for n in sorted(cited_numbers(text))
        if 1 <= n <= len(chunks)
        for c in [chunks[n - 1]]  # astuce : nommer chunks[n - 1] dans la compréhension
    ]
