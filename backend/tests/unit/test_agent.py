from typing import Any

import pytest
from qdrant_client import QdrantClient
from typer.testing import CliRunner

from regassist import cli
from regassist.agent.graph import NO_SOURCE, OUT_OF_SCOPE, UNGROUNDED, ask, build_graph
from regassist.agent.llm import OpenAICompatibleLLM, build_llm
from regassist.config import Settings
from regassist.retrieval.retriever import Retriever
from regassist.retrieval.store import ChunkStore
from tests.unit.fakes import CORPUS, FakeDense, FakeSparse


class ScriptedLLM:
    """Returns pre-written replies in order and records every prompt it receives."""

    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.calls: list[str] = []

    def complete(self, system: str, user: str, *, fast: bool = False) -> str:
        self.calls.append(user)
        reply: str = self.replies.pop(0)
        return reply

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        self.calls.append(user)
        reply: dict[str, Any] = self.replies.pop(0)
        return reply


@pytest.fixture
def retriever() -> Retriever:
    store = ChunkStore(QdrantClient(":memory:"), "test")
    store.recreate(FakeDense.dim)
    store.index(CORPUS, FakeDense(), FakeSparse())
    return Retriever(store, FakeDense(), FakeSparse())


QUESTION = "droit à l'effacement des données"
IN_SCOPE = {"in_scope": True, "regulations": ["gdpr", "unknown"]}


def test_answer_with_verified_citations(retriever: Retriever) -> None:
    llm = ScriptedLLM(
        IN_SCOPE,
        {"relevant": [1]},
        "La personne peut obtenir l'effacement [1]. Voir aussi [7].",  # [7] does not exist
        {"grounded": True},
    )
    answer = ask(build_graph(llm, retriever), QUESTION)

    assert not answer.refused
    assert [(c.number, c.id) for c in answer.citations] == [(1, "gdpr:art-17")]
    assert "[1] RGPD, art. 17" in llm.calls[2]  # generation sees numbered passages


def test_out_of_scope_question_is_refused_without_retrieval(retriever: Retriever) -> None:
    llm = ScriptedLLM({"in_scope": False})
    answer = ask(build_graph(llm, retriever), "recette de la tarte tatin")
    assert answer.refused and answer.text == OUT_OF_SCOPE
    assert len(llm.calls) == 1


def test_no_relevant_passage_is_refused(retriever: Retriever) -> None:
    llm = ScriptedLLM(IN_SCOPE, {"relevant": []})
    answer = ask(build_graph(llm, retriever), QUESTION)
    assert answer.refused and answer.text == NO_SOURCE


@pytest.mark.parametrize(
    ("generated", "replies_left"),
    [
        ("Une réponse sans aucune citation.", []),  # refused before asking the checker
        ("Une réponse citée [1].", [{"grounded": False}]),
    ],
)
def test_ungrounded_answer_is_refused(
    retriever: Retriever, generated: str, replies_left: list[Any]
) -> None:
    llm = ScriptedLLM(IN_SCOPE, {"relevant": [1]}, generated, *replies_left)
    answer = ask(build_graph(llm, retriever), QUESTION)
    assert answer.refused and answer.text == UNGROUNDED
    assert llm.replies == []


def test_router_filters_on_requested_regulation(retriever: Retriever) -> None:
    llm = ScriptedLLM({"in_scope": True, "regulations": ["dora"]}, {"relevant": []})
    ask(build_graph(llm, retriever), "notification")
    assert "DORA" in llm.calls[1] and "RGPD" not in llm.calls[1]


def test_retrieval_uses_the_rewritten_query(retriever: Retriever) -> None:
    route = {"in_scope": True, "regulations": [], "query": "portabilité des données"}
    llm = ScriptedLLM(route, {"relevant": []})
    ask(build_graph(llm, retriever), "puis-je récupérer mes infos chez un autre fournisseur ?")
    assert "[1] RGPD, art. 20" in llm.calls[1]  # best passage comes from the rewritten query


def test_build_llm_requires_a_key() -> None:
    with pytest.raises(RuntimeError, match="LLM_API_KEY"):
        build_llm(Settings(_env_file=None))  # type: ignore[call-arg]


def test_openai_compatible_llm_calls_the_right_models(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = OpenAICompatibleLLM("http://test", "key", "big", "small")
    sent: list[dict[str, Any]] = []

    class _Msg:
        def __init__(self, content: str) -> None:
            self.message = type("M", (), {"content": content})()

    def fake_create(**kwargs: Any) -> Any:
        sent.append(kwargs)
        return type("R", (), {"choices": [_Msg('{"ok": true}')]})()

    monkeypatch.setattr(llm.client.chat.completions, "create", fake_create)
    assert llm.complete("sys", "hi") == '{"ok": true}'
    assert llm.complete_json("sys", "hi") == {"ok": True}
    assert [s["model"] for s in sent] == ["big", "small"]
    assert sent[1]["response_format"] == {"type": "json_object"}


def test_cli_ask(monkeypatch: pytest.MonkeyPatch, retriever: Retriever) -> None:
    llm = ScriptedLLM(IN_SCOPE, {"relevant": [1]}, "Effacement [1].", {"grounded": True})
    monkeypatch.setattr(cli, "build_llm", lambda _: llm)
    monkeypatch.setattr(cli.factory, "build_retriever", lambda _: retriever)
    result = CliRunner().invoke(cli.app, ["ask", QUESTION])
    assert result.exit_code == 0, result.output
    assert "Effacement [1]." in result.output
    assert "[1] RGPD, art. 17" in result.output
