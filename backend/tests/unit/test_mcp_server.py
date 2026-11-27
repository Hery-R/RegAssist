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

IN_SCOPE = {"in_scope": True, "regulations": ["gdpr"], "query": "droit à l'effacement"}


def call(retriever: Retriever, tool: str, args: dict[str, Any], *replies: Any) -> Any:
    """Connecte un client MCP au serveur, appelle un outil, renvoie le résultat brut."""

    async def run() -> Any:
        """Le client MCP est asynchrone : on l'exécute dans une boucle anyio."""
        async with Client(create_server(ScriptedLLM(*replies), retriever)) as client:
            return await client.call_tool(tool, args)

    return anyio.run(run)


def test_the_three_tools_are_listed_as_read_only(retriever: Retriever) -> None:
    """Le client découvre les 3 outils, leur description et leur caractère lecture seule."""

    async def run() -> Any:
        """Liste les outils exposés."""
        async with Client(create_server(ScriptedLLM(), retriever)) as client:
            return (await client.list_tools()).tools

    tools = {t.name: t for t in anyio.run(run)}
    assert set(tools) == {"search_regulations", "ask_regulation", "classify_ai_system"}
    assert all(t.annotations and t.annotations.read_only_hint for t in tools.values())
    assert "refuser" in (tools["ask_regulation"].description or "")  # la docstring est envoyée


def test_search_returns_passages_without_llm(retriever: Retriever) -> None:
    """Passages filtrés par règlement ; aucun appel au LLM (aucune réponse scriptée)."""
    result = call(retriever, "search_regulations", {"query": "effacement", "regulations": ["gdpr"]})
    passages = result.structured_content["result"]
    assert passages and all(p["id"].startswith("gdpr:") for p in passages)
    assert {"citation", "url", "text"} <= set(passages[0])


def test_ask_returns_a_cited_answer(retriever: Retriever) -> None:
    """La réponse de l'agent, avec ses citations, en sortie structurée."""
    replies = (IN_SCOPE, {"relevant": [1]}, "Effacement [1].", {"grounded": True})
    result = call(retriever, "ask_regulation", {"question": "Droit à l'effacement ?"}, *replies)
    assert not result.is_error
    answer = result.structured_content
    assert not answer["refused"] and [c["number"] for c in answer["citations"]] == [1]


def test_classify_returns_the_risk_level(retriever: Retriever) -> None:
    """Le JSON du classifieur."""
    draft = {"risk_level": "high", "justification": "Annexe III [1].", "obligations": []}
    args = {"description": "Scoring de crédit des particuliers"}
    result = call(retriever, "classify_ai_system", args, draft)
    assert result.structured_content["risk_level"] == "high"


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("ask_regulation", {"question": ""}),  # trop court : rejeté avant l'appel
        ("search_regulations", {"query": "effacement", "regulations": ["inconnu"]}),
        ("ask_regulation", {"question": "Droit à l'effacement ?"}),  # le LLM tombe
    ],
)
def test_errors_are_reported_without_internal_details(
    retriever: Retriever, tool: str, args: dict[str, Any]
) -> None:
    """Entrée invalide ou panne : is_error, jamais de trace Python envoyée au client."""
    result = call(retriever, tool, args)
    assert result.is_error
    assert "Traceback" not in result.content[0].text


def test_cli_mcp_runs_the_server(monkeypatch: pytest.MonkeyPatch) -> None:
    """`regassist mcp` démarre le serveur (ici remplacé par un faux)."""
    started: list[bool] = []
    monkeypatch.setattr("mcp.server.mcpserver.MCPServer.run", lambda self: started.append(True))
    assert CliRunner().invoke(cli.app, ["mcp"]).exit_code == 0
    assert started == [True]
