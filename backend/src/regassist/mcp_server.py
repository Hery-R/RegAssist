"""Serveur MCP : RegAssist devient un outil pour d'autres assistants (Claude Desktop, IDE…).

Trois outils :
    search_regulations  -> passages bruts, sans LLM (rapide, gratuit)
    ask_regulation      -> réponse citée de l'agent, ou refus
    classify_ai_system  -> niveau de risque AI Act en JSON

Transport stdio : le client lance ce processus et dialogue par stdin/stdout.
Donc aucun print() ici : tout texte sur stdout casserait le protocole.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Annotated, Literal

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from regassist import __version__
from regassist.agent import classifier
from regassist.agent.graph import Answer, ask, build_graph
from regassist.agent.llm import build_llm
from regassist.agent.tracing import init_tracing
from regassist.config import get_settings
from regassist.retrieval import factory

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph

    from regassist.agent.graph import State
    from regassist.agent.llm import LLM
    from regassist.retrieval.retriever import Retriever

# Lu par le modèle client : quand utiliser quel outil.
INSTRUCTIONS = """RegAssist connaît le texte officiel de l'AI Act, du RGPD et de DORA.
- search_regulations : trouver les articles pertinents (rapide, sans rédaction).
- ask_regulation : réponse rédigée et citée ; peut refuser si les textes ne suffisent pas.
- classify_ai_system : niveau de risque AI Act d'un système décrit en langage courant.
Ce n'est pas un avis juridique."""

# Aucun outil ne modifie quoi que ce soit : le client peut les appeler sans confirmation.
READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)

Regulation = Literal["aiact", "gdpr", "dora"]


class Passage(BaseModel):
    """Un extrait renvoyé par search_regulations."""

    id: str  # « gdpr:art-33:1 »
    citation: str  # « RGPD, art. 33, §1 »
    title: str | None
    url: str
    text: str


class Deps:
    """LLM, recherche et graphe, créés au premier appel d'outil (démarrage instantané)."""

    def __init__(self, llm: LLM | None, retriever: Retriever | None) -> None:
        """Faux LLM et petit corpus en test ; None = les vrais, construits plus tard."""
        self._llm, self._retriever = llm, retriever
        self._built: tuple[LLM, Retriever, CompiledStateGraph[State, None, State, State]] | None
        self._built = None
        self._lock = threading.Lock()  # deux appels simultanés ne chargent qu'une fois

    def get(self) -> tuple[LLM, Retriever, CompiledStateGraph[State, None, State, State]]:
        """Construit une seule fois, puis renvoie toujours les mêmes objets."""
        with self._lock:
            if self._built is None:
                s = get_settings()
                init_tracing(s)
                llm = self._llm or build_llm(s)
                retriever = self._retriever or factory.build_retriever(s)
                self._built = (llm, retriever, build_graph(llm, retriever))
            return self._built


def create_server(llm: LLM | None = None, retriever: Retriever | None = None) -> MCPServer:
    """Déclare les trois outils ; leurs docstrings et types forment ce que voit le client."""
    server = MCPServer("RegAssist", version=__version__, instructions=INSTRUCTIONS)
    deps = Deps(llm, retriever)

    # Fonctions normales (pas async) : le SDK les lance dans un thread.
    @server.tool(annotations=READ_ONLY)
    def search_regulations(
        query: Annotated[str, Field(min_length=3, max_length=1000)],
        regulations: list[Regulation] | None = None,
        top_k: Annotated[int, Field(ge=1, le=10)] = 5,
    ) -> list[Passage]:
        """Cherche les passages de l'AI Act, du RGPD ou de DORA les plus proches de la requête."""
        _, retriever, _ = deps.get()
        chunks = retriever.search(query, top_k, regulations=list(regulations or []) or None)
        return [
            Passage(id=c.id, citation=c.citation, title=c.title, url=c.url, text=c.text)
            for c in chunks
        ]

    @server.tool(annotations=READ_ONLY)
    def ask_regulation(question: Annotated[str, Field(min_length=3, max_length=1000)]) -> Answer:
        """Répond à une question sur l'AI Act, le RGPD ou DORA en citant les articles [n].

        Peut refuser (refused=true) si la question sort du périmètre ou si les textes
        ne permettent pas de répondre sûrement. Prend 30 à 60 secondes.
        """
        _, _, graph = deps.get()
        return ask(graph, question)

    @server.tool(annotations=READ_ONLY)
    def classify_ai_system(
        description: Annotated[str, Field(min_length=10, max_length=2000)],
    ) -> classifier.Classification:
        """Classe un système d'IA selon l'AI Act : prohibited, high, limited ou minimal.

        Donne la justification, les obligations principales et les articles cités.
        grounded=false signale un résultat à relire. Prend environ une minute.
        """
        llm, retriever, _ = deps.get()
        return classifier.classify(llm, retriever, description)

    return server
