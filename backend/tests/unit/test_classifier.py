"""Tests du classifieur AI Act avec un faux LLM scripté (aucun appel réseau)."""

from collections import Counter
from pathlib import Path

import pytest
from typer.testing import CliRunner

from regassist import cli
from regassist.agent import classifier
from regassist.retrieval.retriever import Retriever
from tests.unit.fakes import ScriptedLLM

HIGH = {
    "risk_level": "high",
    "justification": "Système de l'annexe III [1]. Voir aussi [9].",  # [9] n'existe pas
    "obligations": ["Système de gestion des risques【1】"],  # format gpt-oss
}


def test_store_get_returns_chunks_in_the_requested_order(retriever: Retriever) -> None:
    """Lecture par id : ordre demandé respecté, id inconnu ignoré."""
    got = retriever.store.get(["dora:art-19", "inconnu", "gdpr:art-17"])
    assert [c.id for c in got] == ["dora:art-19", "gdpr:art-17"]


def test_sources_are_the_grid_then_new_ai_act_passages(
    retriever: Retriever, monkeypatch: pytest.MonkeyPatch
) -> None:
    """La grille d'abord ; la recherche n'ajoute que des passages AI Act absents de la grille."""
    monkeypatch.setattr(classifier, "GRID", ["gdpr:art-17"])
    ids = [c.id for c in classifier.sources_for(retriever, "pratiques interdites")]
    assert ids == ["gdpr:art-17", "aiact:art-5"]
    monkeypatch.setattr(classifier, "GRID", ["aiact:art-5"])  # déjà dans la grille
    assert [c.id for c in classifier.sources_for(retriever, "pratiques")] == ["aiact:art-5"]


def test_classification_keeps_only_real_citations(retriever: Retriever) -> None:
    """Niveau validé, 【1】 converti, [9] inventé ignoré, réponse appuyée."""
    llm = ScriptedLLM(HIGH)
    result = classifier.classify(llm, retriever, "notation sociale par IA")
    assert result.risk_level == "high" and result.grounded
    assert result.obligations == ["Système de gestion des risques[1]"]
    assert [(c.number, c.id) for c in result.citations] == [(1, "aiact:art-5")]
    assert llm.strong == [True]  # le grand modèle classe


def test_invalid_json_is_corrected_once(retriever: Retriever) -> None:
    """Un niveau inconnu (« élevé ») est refusé par Pydantic ; le modèle corrige au 2e essai."""
    llm = ScriptedLLM({"risk_level": "élevé", "justification": "x"}, HIGH)
    assert classifier.classify(llm, retriever, "crédit").risk_level == "high"
    assert "invalide" in llm.calls[1]  # l'erreur est montrée au modèle


@pytest.mark.parametrize(("level", "grounded"), [("high", False), ("minimal", True)])
def test_grounded_requires_a_source_unless_minimal(
    retriever: Retriever, level: str, grounded: bool
) -> None:
    """Sans aucune citation : à revoir, sauf pour le risque minimal (rien à citer)."""
    llm = ScriptedLLM({"risk_level": level, "justification": "Sans source."})
    assert classifier.classify(llm, retriever, "filtre anti-spam").grounded is grounded


def test_case_file_covers_every_level() -> None:
    """Le jeu de cas réel : 12 cas, 3 par niveau."""
    cases = classifier.load_cases(classifier.CASES_PATH)
    assert Counter(c.expected for c in cases) == {
        "prohibited": 3,
        "high": 3,
        "limited": 3,
        "minimal": 3,
    }


def test_cli_classify_and_classify_eval(
    retriever: Retriever, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """classify affiche le JSON ; classify-eval compte les niveaux corrects."""
    monkeypatch.setattr(cli.factory, "build_retriever", lambda _s: retriever)
    monkeypatch.setattr(cli, "build_llm", lambda *_a, **_k: ScriptedLLM(HIGH, HIGH, HIGH))
    shown = CliRunner().invoke(cli.app, ["classify", "scoring de crédit"])
    assert shown.exit_code == 0, shown.output
    assert '"risk_level": "high"' in shown.output

    cases = tmp_path / "cases.jsonl"
    rows = [("c1", "high"), ("c2", "minimal")]
    cases.write_text(
        "".join(
            classifier.Case(id=i, description="d", expected=e, basis="b").model_dump_json() + "\n"
            for i, e in rows
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(classifier, "CASES_PATH", cases)
    ran = CliRunner().invoke(cli.app, ["classify-eval"])
    assert ran.exit_code == 0, ran.output
    assert "NON c2" in ran.output and "1/2 niveaux corrects" in ran.output
