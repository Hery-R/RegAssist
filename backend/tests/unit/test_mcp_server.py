"""Tests du serveur MCP via un vrai client MCP en mémoire (aucun réseau, aucun sous-processus)."""

from typing import Any

import anyio
import pytest
from mcp.client.client import Client
from typer.testing import CliRunner

from regassist import cli
from regassist.mcp_server import create_server
from regassist.retrieval.retriever import Retriever
from tests.unit.fakes import ScriptedLLM

# Réponse de l'étape route : question dans le périmètre, sur le RGPD.
IN_SCOPE = {"in_scope": True, "regulations": ["gdpr"], "query": "droit à l'effacement"}


def call(retriever: Retriever, tool: str, args: dict[str, Any], *replies: Any) -> Any:
    """Connecte un client MCP au serveur, appelle un outil, renvoie le résultat brut."""

    async def run() -> Any:
        """Le client MCP est asynchrone : on l'exécute dans une boucle anyio."""
        # Passer le serveur lui-même (et non une commande) = connexion en mémoire.
        async with Client(create_server(ScriptedLLM(*replies), retriever)) as client:
            return await client.call_tool(tool, args)  # même appel que Claude Desktop

    return anyio.run(run)  # lance la boucle asynchrone depuis un test normal


def test_the_three_tools_are_listed_as_read_only(retriever: Retriever) -> None:
    """Le client découvre les 3 outils, leur description et leur caractère lecture seule."""

    async def run() -> Any:
        """Liste les outils exposés."""
        async with Client(create_server(ScriptedLLM(), retriever)) as client:
            return (await client.list_tools()).tools

    tools = {t.name: t for t in anyio.run(run)}  # nom de l'outil -> sa description complète
    assert set(tools) == {"search_regulations", "ask_regulation", "classify_ai_system"}
    # Lecture seule : le client peut les appeler sans demander de confirmation.
    assert all(t.annotations and t.annotations.read_only_hint for t in tools.values())
    assert "refuser" in (tools["ask_regulation"].description or "")  # la docstring est envoyée


def test_search_returns_passages_without_llm(retriever: Retriever) -> None:
    """Passages filtrés par règlement ; aucun appel au LLM (aucune réponse scriptée)."""
    result = call(retriever, "search_regulations", {"query": "effacement", "regulations": ["gdpr"]})
    passages = result.structured_content["result"]  # une liste est rangée sous « result »
    assert passages and all(p["id"].startswith("gdpr:") for p in passages)  # filtre respecté
    assert {"citation", "url", "text"} <= set(passages[0])  # <= : ces champs sont présents


def test_ask_returns_a_cited_answer(retriever: Retriever) -> None:
    """La réponse de l'agent, avec ses citations, en sortie structurée."""
    # Une réponse par appel LLM : route, grade, generate, check.
    replies = (IN_SCOPE, {"relevant": [1]}, "Effacement [1].", {"grounded": True})
    result = call(retriever, "ask_regulation", {"question": "Droit à l'effacement ?"}, *replies)
    assert not result.is_error
    answer = result.structured_content  # le modèle Answer, en JSON
    assert not answer["refused"] and [c["number"] for c in answer["citations"]] == [1]


def test_classify_returns_the_risk_level(retriever: Retriever) -> None:
    """Le JSON du classifieur."""
    # Le brouillon JSON que le classifieur attend du LLM.
    draft = {"risk_level": "high", "justification": "Annexe III [1].", "obligations": []}
    args = {"description": "Scoring de crédit des particuliers"}
    result = call(retriever, "classify_ai_system", args, draft)
    assert result.structured_content["risk_level"] == "high"


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("ask_regulation", {"question": ""}),  # trop court : rejeté avant l'appel
        ("search_regulations", {"query": "effacement", "regulations": ["inconnu"]}),  # hors liste
        ("ask_regulation", {"question": "Droit à l'effacement ?"}),  # aucune réponse : le LLM tombe
    ],
)
def test_errors_are_reported_without_internal_details(
    retriever: Retriever, tool: str, args: dict[str, Any]
) -> None:
    """Entrée invalide ou panne : is_error, jamais de trace Python envoyée au client."""
    result = call(retriever, tool, args)  # aucune réponse scriptée
    assert result.is_error  # une erreur d'outil, pas un plantage du serveur
    assert "Traceback" not in result.content[0].text  # le message lu par le client


def test_cli_mcp_runs_the_server(monkeypatch: pytest.MonkeyPatch) -> None:
    """`regassist mcp` démarre le serveur (ici remplacé par un faux)."""
    started: list[bool] = []
    # Faux run() : un vrai attendrait des messages sur stdin et bloquerait le test.
    monkeypatch.setattr("mcp.server.mcpserver.MCPServer.run", lambda self: started.append(True))
    assert CliRunner().invoke(cli.app, ["mcp"]).exit_code == 0
    assert started == [True]
