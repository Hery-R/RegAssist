"""The question-answering agent, as a LangGraph state machine.

    route ──► retrieve ──► grade ──► generate ──► check ──► END
      │                      │                      │
      └── out of scope ──────┴── nothing relevant ──┴── not grounded ──► END (refusal)

`route` also rewrites the question in the regulation's own vocabulary for retrieval
("scoring de crédit" -> "évaluer la solvabilité ... note de crédit").

Every step that can fail ends the graph with an explicit refusal instead of a guess.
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

TOP_K = 5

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

GRADE_PROMPT = """On te donne une question et des extraits numérotés de règlements européens.
Réponds en JSON : {"relevant": [numéros des extraits utiles pour répondre]}
Un extrait est utile s'il contient une partie de la réponse, ou une règle, une définition ou une \
liste nécessaire pour y répondre. [] seulement si aucun extrait n'aide à répondre."""

GENERATE_PROMPT = """Tu es RegAssist, assistant en réglementation européenne.
Réponds en français, de façon précise et concise, UNIQUEMENT à partir des extraits fournis.
- Après chaque affirmation, cite l'extrait qui la justifie avec son numéro entre crochets : [1].
- N'invente aucune référence. Si les extraits ne suffisent pas, dis ce qui manque.
- Ce n'est pas un avis juridique : ne donne pas de conseil personnalisé."""

CHECK_PROMPT = """On te donne des extraits numérotés et une réponse qui les cite.
Vérifie que chaque affirmation de la réponse est appuyée par les extraits.
Réponds en JSON : {"grounded": true|false}"""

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
    number: int  # the [n] used in the answer text
    id: str
    citation: str  # "RGPD, art. 17, §1"
    url: str


class Answer(BaseModel):
    text: str
    citations: list[Citation]
    refused: bool


class State(TypedDict, total=False):
    question: str
    search_query: str  # the question rewritten in the regulation's vocabulary
    regulations: list[str]
    chunks: list[Chunk]
    answer: str
    refusal: str


def passages(chunks: list[Chunk]) -> str:
    return "\n\n".join(
        f"[{i}] {c.citation}{f' — {c.title}' if c.title else ''}\n{c.text}"
        for i, c in enumerate(chunks, start=1)
    )


def normalize_citations(text: str) -> str:
    """Some models (gpt-oss) cite as 【1】 instead of [1]: unify to [1]."""
    return re.sub(r"【\s*(\d+)\s*】", r"[\1]", text)


def cited_numbers(text: str) -> set[int]:
    return {int(n) for n in re.findall(r"\[(\d+)\]", text)}


def build_graph(llm: LLM, retriever: Retriever) -> CompiledStateGraph[State, None, State, State]:
    def route(state: State) -> State:
        decision = llm.complete_json(ROUTE_PROMPT, state["question"])
        if not decision.get("in_scope", False):
            return {"refusal": OUT_OF_SCOPE}
        known = {r.code for r in REGULATIONS}
        codes = [r for r in decision.get("regulations", []) if r in known]
        return {"regulations": codes, "search_query": decision.get("query") or state["question"]}

    def retrieve(state: State) -> State:
        chunks = retriever.search(
            state["search_query"], TOP_K, regulations=state["regulations"] or None
        )
        return {"chunks": chunks}

    def grade(state: State) -> State:
        chunks = state["chunks"]
        user = f"Question : {state['question']}\n\n{passages(chunks)}"
        keep = set(llm.complete_json(GRADE_PROMPT, user).get("relevant", []))
        relevant = [c for i, c in enumerate(chunks, start=1) if i in keep]
        return {"chunks": relevant} if relevant else {"chunks": [], "refusal": NO_SOURCE}

    def generate(state: State) -> State:
        user = f"Extraits :\n\n{passages(state['chunks'])}\n\nQuestion : {state['question']}"
        return {"answer": normalize_citations(llm.complete(GENERATE_PROMPT, user))}

    def check(state: State) -> State:
        valid = cited_numbers(state["answer"]) & set(range(1, len(state["chunks"]) + 1))
        if not valid:  # an answer citing nothing (or only invented numbers) is not grounded
            return {"refusal": UNGROUNDED}
        user = f"Extraits :\n\n{passages(state['chunks'])}\n\nRéponse :\n{state['answer']}"
        # The strong model checks: the fast one flip-flopped on the same answer (phase 4).
        grounded = llm.complete_json(CHECK_PROMPT, user, strong=True).get("grounded", False)
        return {} if grounded else {"refusal": UNGROUNDED}

    def stop_if_refused(next_node: str) -> Callable[[State], str]:
        """Conditional edge: go to `next_node`, or end the graph when a refusal was set."""
        return lambda state: END if state.get("refusal") else next_node

    graph = StateGraph(State)
    for name, node in [
        ("route", route),
        ("retrieve", retrieve),
        ("grade", grade),
        ("generate", generate),
        ("check", check),
    ]:
        graph.add_node(name, observe(name=name)(node))  # one Langfuse span per step
    graph.add_edge(START, "route")
    graph.add_conditional_edges("route", stop_if_refused("retrieve"))
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", stop_if_refused("generate"))
    graph.add_edge("generate", "check")
    graph.add_edge("check", END)
    return graph.compile()


@observe(name="ask", as_type="agent", capture_input=False, capture_output=False)
def ask(graph: CompiledStateGraph[State, None, State, State], question: str) -> Answer:
    """Run the graph; the Langfuse trace records the question and the final answer."""
    answer = answer_from(cast("State", graph.invoke({"question": question})))
    get_client().update_current_span(input=question, output=answer.model_dump())
    return answer


def answer_from(state: State) -> Answer:
    """Turn the graph's final state into the public answer: a refusal or a cited text."""
    if state.get("refusal"):
        return Answer(text=state["refusal"], citations=[], refused=True)
    return Answer(
        text=state["answer"], citations=citations(state["answer"], state["chunks"]), refused=False
    )


def citations(text: str, chunks: list[Chunk]) -> list[Citation]:
    """The [n] markers of `text` that point to one of `chunks`; invented numbers are dropped."""
    return [
        Citation(number=n, id=c.id, citation=c.citation, url=c.url)
        for n in sorted(cited_numbers(text))
        if 1 <= n <= len(chunks)
        for c in [chunks[n - 1]]
    ]
