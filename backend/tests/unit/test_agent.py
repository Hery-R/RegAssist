"""Tests de l'agent LangGraph avec un faux LLM scripté (aucun appel réseau)."""

import json
from typing import Any

import pytest
from typer.testing import CliRunner

from regassist import cli
from regassist.agent.graph import NO_SOURCE, OUT_OF_SCOPE, UNGROUNDED, ask, build_graph
from regassist.agent.llm import OpenAICompatibleLLM, build_llm
from regassist.config import Settings
from regassist.retrieval.retriever import Retriever
from tests.unit.fakes import ScriptedLLM

QUESTION = "droit à l'effacement des données"
IN_SCOPE = {"in_scope": True, "regulations": ["gdpr", "unknown"]}


def test_answer_with_verified_citations(retriever: Retriever) -> None:
    """Réponse normale : citations vérifiées, numéro inventé [7] ignoré."""
    llm = ScriptedLLM(
        IN_SCOPE,
        {"relevant": [1]},
        "La personne peut obtenir l'effacement [1]. Voir aussi [7].",  # [7] n'existe pas
        {"grounded": True},
    )
    answer = ask(build_graph(llm, retriever), QUESTION)

    assert not answer.refused
    assert [(c.number, c.id) for c in answer.citations] == [(1, "gdpr:art-17")]
    assert "[1] RGPD, art. 17" in llm.calls[2]  # la rédaction voit les extraits numérotés
    assert llm.strong == [False, False, True]  # route, grade : modèle rapide ; check : grand


def test_fullwidth_citations_from_gpt_oss_are_accepted(retriever: Retriever) -> None:
    """Les citations 【1】 de gpt-oss sont converties en [1]."""
    llm = ScriptedLLM(IN_SCOPE, {"relevant": [1]}, "Effacement【1】.", {"grounded": True})
    answer = ask(build_graph(llm, retriever), QUESTION)
    assert not answer.refused and answer.text == "Effacement[1]."
    assert [c.number for c in answer.citations] == [1]


def test_out_of_scope_question_is_refused_without_retrieval(retriever: Retriever) -> None:
    """Hors périmètre : refus dès route, sans recherche (un seul appel)."""
    llm = ScriptedLLM({"in_scope": False})
    answer = ask(build_graph(llm, retriever), "recette de la tarte tatin")
    assert answer.refused and answer.text == OUT_OF_SCOPE
    assert len(llm.calls) == 1


def test_no_relevant_passage_is_refused(retriever: Retriever) -> None:
    """Aucun extrait utile : refus NO_SOURCE."""
    llm = ScriptedLLM(IN_SCOPE, {"relevant": []})
    answer = ask(build_graph(llm, retriever), QUESTION)
    assert answer.refused and answer.text == NO_SOURCE


@pytest.mark.parametrize(
    ("generated", "replies_left"),
    [
        ("Une réponse sans aucune citation.", []),  # refusé avant même d'appeler la vérification
        ("Une réponse citée [1].", [{"grounded": False}]),
    ],
)
def test_ungrounded_answer_is_refused(
    retriever: Retriever, generated: str, replies_left: list[Any]
) -> None:
    """Réponse sans citation, ou jugée non appuyée : refus UNGROUNDED."""
    llm = ScriptedLLM(IN_SCOPE, {"relevant": [1]}, generated, *replies_left)
    answer = ask(build_graph(llm, retriever), QUESTION)
    assert answer.refused and answer.text == UNGROUNDED
    assert llm.replies == []


@pytest.mark.parametrize("relevant", [[1], ["1"], ["[1]"]])
def test_grade_accepts_every_number_format(retriever: Retriever, relevant: list[Any]) -> None:
    """Sans raisonnement, le modèle répond "[1]" au lieu de 1 : l'extrait est gardé quand même."""
    llm = ScriptedLLM(IN_SCOPE, {"relevant": relevant}, "Effacement [1].", {"grounded": True})
    assert not ask(build_graph(llm, retriever), QUESTION).refused


def test_router_filters_on_requested_regulation(retriever: Retriever) -> None:
    """Le règlement demandé filtre la recherche (DORA seulement)."""
    llm = ScriptedLLM({"in_scope": True, "regulations": ["dora"]}, {"relevant": []})
    ask(build_graph(llm, retriever), "notification")
    assert "DORA" in llm.calls[1] and "RGPD" not in llm.calls[1]


def test_retrieval_uses_the_rewritten_query(retriever: Retriever) -> None:
    """La recherche utilise la reformulation, pas la question brute."""
    route = {"in_scope": True, "regulations": [], "query": "portabilité des données"}
    llm = ScriptedLLM(route, {"relevant": []})
    ask(build_graph(llm, retriever), "puis-je récupérer mes infos chez un autre fournisseur ?")
    assert "[1] RGPD, art. 20" in llm.calls[1]  # le meilleur extrait vient de la requête reformulée


def test_build_llm_requires_a_key() -> None:
    """Sans clé API : erreur explicite."""
    with pytest.raises(RuntimeError, match="LLM_API_KEY"):
        build_llm(Settings(_env_file=None))  # type: ignore[call-arg]


def test_openai_compatible_llm_calls_the_right_models(monkeypatch: pytest.MonkeyPatch) -> None:
    """Texte -> grand modèle ; JSON -> rapide (sans raisonner), ou grand si strong."""
    llm = OpenAICompatibleLLM("http://test", "key", "big", "small", fast_thinking=False)
    sent: list[dict[str, Any]] = []

    class _Msg:
        """Imite un choix de réponse du SDK openai."""

        def __init__(self, content: str) -> None:
            """Message avec le contenu donné."""
            self.message = type("M", (), {"content": content})()

    def fake_create(**kwargs: Any) -> Any:
        """Remplace l'appel réseau : note les paramètres, renvoie du JSON."""
        sent.append(kwargs)
        return type("R", (), {"choices": [_Msg('{"ok": true}')]})()

    monkeypatch.setattr(llm.client.chat.completions, "create", fake_create)
    assert llm.complete("sys", "hi") == '{"ok": true}'
    assert llm.complete_json("sys", "hi") == {"ok": True}
    assert llm.complete_json("sys", "hi", strong=True) == {"ok": True}
    assert [s["model"] for s in sent] == ["big", "small", "big"]
    assert sent[1]["response_format"] == {"type": "json_object"}
    # Seul le tri se passe de raisonnement ; rédaction et vérification le gardent.
    assert [s.get("reasoning_effort") for s in sent] == ["low", None, "low"]
    assert sent[1]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


def test_complete_json_asks_again_when_the_json_is_broken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """JSON cassé : redemandé une fois, puis l'erreur remonte."""
    llm = OpenAICompatibleLLM("http://test", "key", "big", "small")
    replies = ['{"claims": [{"claim', '{"ok": true}', '{"claims', "{"]
    monkeypatch.setattr(llm, "_chat", lambda *_a, **_k: replies.pop(0))
    assert llm.complete_json("sys", "hi") == {"ok": True}  # tronqué, puis correct
    with pytest.raises(json.JSONDecodeError):
        llm.complete_json("sys", "hi")  # cassé deux fois : l'erreur remonte


def test_cli_ask(monkeypatch: pytest.MonkeyPatch, retriever: Retriever) -> None:
    """La commande ask affiche la réponse et ses sources."""
    llm = ScriptedLLM(IN_SCOPE, {"relevant": [1]}, "Effacement [1].", {"grounded": True})
    monkeypatch.setattr(cli, "build_llm", lambda _: llm)
    monkeypatch.setattr(cli.factory, "build_retriever", lambda _: retriever)
    result = CliRunner().invoke(cli.app, ["ask", QUESTION])
    assert result.exit_code == 0, result.output
    assert "Effacement [1]." in result.output
    assert "[1] RGPD, art. 17" in result.output
