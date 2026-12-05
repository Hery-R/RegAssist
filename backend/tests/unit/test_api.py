"""Tests de l'API HTTP avec un faux LLM et le petit corpus (aucun appel réseau)."""

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from regassist import cli
from regassist.agent.graph import OUT_OF_SCOPE
from regassist.api import DAILY_QUOTA, FAILURE, TOO_FAST, create_app
from regassist.config import get_settings
from regassist.retrieval.retriever import Retriever
from tests.unit.fakes import ScriptedLLM

# Réponse de l'étape route : question dans le périmètre, sur le RGPD.
IN_SCOPE = {"in_scope": True, "regulations": ["gdpr"], "query": "droit à l'effacement"}


def client(retriever: Retriever, *replies: Any) -> TestClient:
    """Client de test ; `with` déclenche le lifespan (création du graphe)."""
    # Faux LLM injecté : il renvoie `replies` dans l'ordre, sans réseau.
    return TestClient(create_app(ScriptedLLM(*replies), retriever))


def events(body: str) -> list[tuple[str, dict[str, Any]]]:
    """Découpe un flux SSE en (événement, données)."""
    out = []
    for block in body.strip().split("\n\n"):  # une ligne vide sépare les événements
        event, data = block.split("\n")  # « event: … » puis « data: … »
        out.append((event.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return out


def test_health_and_cors(retriever: Retriever) -> None:
    """/health répond ; le front local (port 3000) est autorisé par CORS."""
    with client(retriever) as c:
        # L'en-tête Origin imite une requête envoyée par le navigateur depuis le front.
        r = c.get("/health", headers={"Origin": "http://localhost:3000"})
    assert r.json()["status"] == "ok"
    # Sans cet en-tête de réponse, le navigateur bloquerait la lecture côté front.
    assert r.headers["access-control-allow-origin"] == "http://localhost:3000"


def test_ask_streams_each_step_then_the_answer(retriever: Retriever) -> None:
    """Une étape par nœud du graphe, dans l'ordre, puis la réponse citée."""
    # Une réponse par appel LLM : route, grade, generate, check (retrieve n'appelle pas le LLM).
    replies = (IN_SCOPE, {"relevant": [1]}, "Effacement [1].", {"grounded": True})
    with client(retriever, *replies) as c:
        r = c.post("/ask", json={"question": "Droit à l'effacement ?"})
    assert r.headers["content-type"].startswith("text/event-stream")  # c'est bien un flux SSE
    got = events(r.text)
    # Les noms des étapes, dans l'ordre exact du graphe.
    assert [d["node"] for e, d in got if e == "step"] == [
        "route",
        "retrieve",
        "grade",
        "generate",
        "check",
    ]
    event, answer = got[-1]  # le dernier événement est la réponse
    assert event == "answer" and not answer["refused"]
    assert [c["number"] for c in answer["citations"]] == [1]  # le [1] du texte est relié


def test_ask_refusal_ends_after_route(retriever: Retriever) -> None:
    """Hors périmètre : une seule étape, puis le refus."""
    # Une seule réponse scriptée : si le graphe continuait, le faux LLM échouerait.
    with client(retriever, {"in_scope": False}) as c:
        got = events(c.post("/ask", json={"question": "Recette de la tarte ?"}).text)
    assert got[0] == ("step", {"node": "route"})
    assert got[1][1]["refused"] and got[1][1]["text"] == OUT_OF_SCOPE  # got[1] = (event, data)


def test_ask_failure_sends_a_generic_error(retriever: Retriever) -> None:
    """Panne du LLM (plus de réponse scriptée) : message générique, sans détail interne."""
    with client(retriever) as c:  # aucune réponse scriptée : le 1er appel LLM plante
        got = events(c.post("/ask", json={"question": "Droit à l'effacement ?"}).text)
    # Aucune étape terminée, juste le message générique (pas l'IndexError interne).
    assert got == [("error", {"message": FAILURE})]


@pytest.mark.parametrize("question", ["", "x" * 1001])  # sous le min (3), au-dessus du max (1000)
def test_ask_rejects_bad_input(retriever: Retriever, question: str) -> None:
    """Question vide ou trop longue : 422 avant tout appel au LLM."""
    with client(retriever) as c:
        # 422 = corps de requête invalide, renvoyé par FastAPI grâce à Pydantic.
        assert c.post("/ask", json={"question": question}).status_code == 422


def test_classify_returns_validated_json(retriever: Retriever) -> None:
    """Le JSON du classifieur ; 502 générique si le LLM tombe."""
    # Une seule réponse scriptée : le 1er appel réussit, le 2e trouve le faux LLM vide.
    draft = {"risk_level": "high", "justification": "Annexe III [1].", "obligations": []}
    with client(retriever, draft) as c:
        ok = c.post("/classify", json={"description": "Scoring de crédit des particuliers"})
        down = c.post("/classify", json={"description": "Scoring de crédit des particuliers"})
    assert ok.json()["risk_level"] == "high" and ok.json()["grounded"]  # [1] = vraie source
    assert down.status_code == 502 and down.json()["detail"] == FAILURE  # 502 = panne en amont


def test_rate_limits_answer_429_before_any_llm_call(
    retriever: Retriever, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Par IP puis global : 429 avec un message lisible, sans appel au LLM."""
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "1")  # lu par get_settings à la création
    with client(retriever, {"in_scope": False}) as c:
        assert c.post("/ask", json={"question": "Tarte tatin ?"}).status_code == 200
        r = c.post("/ask", json={"question": "Tarte tatin ?"})  # 2e dans la minute
    assert r.status_code == 429 and r.json()["detail"] == TOO_FAST
    assert r.headers["retry-after"] == "60"  # le client sait quand réessayer

    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "5")
    monkeypatch.setenv("RATE_LIMIT_PER_DAY", "0")  # quota du jour déjà épuisé
    get_settings.cache_clear()  # relit les variables d'environnement
    with client(retriever) as c:  # aucune réponse scriptée : le LLM n'est jamais appelé
        r = c.post("/classify", json={"description": "Scoring de crédit des particuliers"})
    assert r.status_code == 429 and r.json()["detail"] == DAILY_QUOTA


def test_cli_serve_starts_uvicorn(monkeypatch: pytest.MonkeyPatch) -> None:
    """`regassist serve` passe l'hôte et le port à uvicorn."""
    seen: dict[str, Any] = {}
    # Faux uvicorn.run : il note ses arguments au lieu de lancer un vrai serveur.
    monkeypatch.setattr("uvicorn.run", lambda app, **kw: seen.update(app=app, **kw))
    assert CliRunner().invoke(cli.app, ["serve", "--port", "9000"]).exit_code == 0
    # Port demandé, hôte par défaut (accès local seulement).
    assert seen == {"app": "regassist.api:app", "host": "127.0.0.1", "port": 9000}
