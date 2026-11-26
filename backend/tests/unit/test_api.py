"""Tests de l'API HTTP avec un faux LLM et le petit corpus (aucun appel réseau)."""

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from regassist import cli
from regassist.agent.graph import OUT_OF_SCOPE
from regassist.api import FAILURE, create_app
from regassist.retrieval.retriever import Retriever
from tests.unit.fakes import ScriptedLLM

IN_SCOPE = {"in_scope": True, "regulations": ["gdpr"], "query": "droit à l'effacement"}


def client(retriever: Retriever, *replies: Any) -> TestClient:
    """Client de test ; `with` déclenche le lifespan (création du graphe)."""
    return TestClient(create_app(ScriptedLLM(*replies), retriever))


def events(body: str) -> list[tuple[str, dict[str, Any]]]:
    """Découpe un flux SSE en (événement, données)."""
    out = []
    for block in body.strip().split("\n\n"):
        event, data = block.split("\n")
        out.append((event.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return out


def test_health_and_cors(retriever: Retriever) -> None:
    """/health répond ; le front local (port 3000) est autorisé par CORS."""
    with client(retriever) as c:
        r = c.get("/health", headers={"Origin": "http://localhost:3000"})
    assert r.json()["status"] == "ok"
    assert r.headers["access-control-allow-origin"] == "http://localhost:3000"


def test_ask_streams_each_step_then_the_answer(retriever: Retriever) -> None:
    """Une étape par nœud du graphe, dans l'ordre, puis la réponse citée."""
    replies = (IN_SCOPE, {"relevant": [1]}, "Effacement [1].", {"grounded": True})
    with client(retriever, *replies) as c:
        r = c.post("/ask", json={"question": "Droit à l'effacement ?"})
    assert r.headers["content-type"].startswith("text/event-stream")
    got = events(r.text)
    assert [d["node"] for e, d in got if e == "step"] == [
        "route",
        "retrieve",
        "grade",
        "generate",
        "check",
    ]
    event, answer = got[-1]
    assert event == "answer" and not answer["refused"]
    assert [c["number"] for c in answer["citations"]] == [1]


def test_ask_refusal_ends_after_route(retriever: Retriever) -> None:
    """Hors périmètre : une seule étape, puis le refus."""
    with client(retriever, {"in_scope": False}) as c:
        got = events(c.post("/ask", json={"question": "Recette de la tarte ?"}).text)
    assert got[0] == ("step", {"node": "route"})
    assert got[1][1]["refused"] and got[1][1]["text"] == OUT_OF_SCOPE


def test_ask_failure_sends_a_generic_error(retriever: Retriever) -> None:
    """Panne du LLM (plus de réponse scriptée) : message générique, sans détail interne."""
    with client(retriever) as c:
        got = events(c.post("/ask", json={"question": "Droit à l'effacement ?"}).text)
    assert got == [("error", {"message": FAILURE})]


@pytest.mark.parametrize("question", ["", "x" * 1001])
def test_ask_rejects_bad_input(retriever: Retriever, question: str) -> None:
    """Question vide ou trop longue : 422 avant tout appel au LLM."""
    with client(retriever) as c:
        assert c.post("/ask", json={"question": question}).status_code == 422


def test_classify_returns_validated_json(retriever: Retriever) -> None:
    """Le JSON du classifieur ; 502 générique si le LLM tombe."""
    draft = {"risk_level": "high", "justification": "Annexe III [1].", "obligations": []}
    with client(retriever, draft) as c:
        ok = c.post("/classify", json={"description": "Scoring de crédit des particuliers"})
        down = c.post("/classify", json={"description": "Scoring de crédit des particuliers"})
    assert ok.json()["risk_level"] == "high" and ok.json()["grounded"]
    assert down.status_code == 502 and down.json()["detail"] == FAILURE


def test_cli_serve_starts_uvicorn(monkeypatch: pytest.MonkeyPatch) -> None:
    """`regassist serve` passe l'hôte et le port à uvicorn."""
    seen: dict[str, Any] = {}
    monkeypatch.setattr("uvicorn.run", lambda app, **kw: seen.update(app=app, **kw))
    assert CliRunner().invoke(cli.app, ["serve", "--port", "9000"]).exit_code == 0
    assert seen == {"app": "regassist.api:app", "host": "127.0.0.1", "port": 9000}
