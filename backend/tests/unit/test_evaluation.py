"""Tests de l'évaluation : juge, métriques, reprise, parallélisme, CLI."""

from pathlib import Path
from typing import Any

import httpx
import openai
import pytest
from typer.testing import CliRunner

from regassist import cli, evaluation
from regassist.agent.graph import build_graph
from regassist.evaluation import GoldenItem, Result, compute_metrics, judge_faithfulness, run_one
from regassist.retrieval.retriever import Retriever
from tests.unit.fakes import CORPUS, ScriptedLLM


def item(qid: str, question: str, refs: list[str]) -> GoldenItem:
    """Fabrique une question du golden set."""
    return GoldenItem(
        id=qid,
        type="t",
        regulation="gdpr",
        question=question,
        reference_answer="",
        reference_chunks=refs,
    )


ERASURE = item("g01", "droit à l'effacement des données", ["gdpr:art-17"])
OUT = item("o01", "recette de la tarte tatin", [])
CLAIMS = {"claims": [{"supported": True}, {"supported": True}, {"supported": False}]}


def result(config: evaluation.Config, qid: str, **kw: Any) -> Result:
    """Fabrique un résultat, avec des valeurs par défaut."""
    base: dict[str, Any] = {
        "retrieved": [],
        "cited": [],
        "refused": False,
        "answer": "",
        "faithfulness": None,
        "latency_s": 1.0,
    }
    return Result(config=config, id=qid, **(base | kw))


def test_faithfulness_is_the_share_of_supported_claims() -> None:
    """Fidélité = part des affirmations appuyées ; aucune affirmation -> None."""
    assert judge_faithfulness(ScriptedLLM(CLAIMS), CORPUS[:1], "…") == pytest.approx(2 / 3)
    assert judge_faithfulness(ScriptedLLM({"claims": []}), CORPUS[:1], "…") is None


def test_baseline_answers_from_the_top_passages(retriever: Retriever) -> None:
    """naive/hybrid répondent avec les extraits trouvés ; citation inventée ignorée."""
    llm = ScriptedLLM("Effacement [1], et [9].")
    judge = ScriptedLLM(CLAIMS)
    graph = build_graph(llm, retriever)
    r = run_one("hybrid", ERASURE, llm, retriever, graph, judge)
    assert r.retrieved[0] == "gdpr:art-17" and len(r.retrieved) == len(CORPUS)
    assert r.cited == ["gdpr:art-17"]  # [9] n'existe pas
    assert not r.refused and r.faithfulness == pytest.approx(2 / 3)


def test_agentic_keeps_retrieved_and_graded_passages_apart(retriever: Retriever) -> None:
    """agentic : extraits trouvés et extraits gardés sont mesurés séparément."""
    llm = ScriptedLLM(
        {"in_scope": True, "regulations": [], "query": "effacement"},
        {"relevant": [1]},
        "Effacement [1].",
        {"grounded": True},
    )
    judge = ScriptedLLM(CLAIMS)
    r = run_one("agentic", ERASURE, llm, retriever, build_graph(llm, retriever), judge)
    assert len(r.retrieved) == len(CORPUS)  # ce que la recherche a renvoyé
    assert r.cited == ["gdpr:art-17"]
    assert "[1]" in judge.calls[0] and "[2]" not in judge.calls[0]  # seul l'extrait gardé par grade


def test_agentic_refusal_is_not_judged(retriever: Retriever) -> None:
    """Un refus n'est pas noté par le juge."""
    llm = ScriptedLLM({"in_scope": False})
    judge = ScriptedLLM()
    r = run_one("agentic", OUT, llm, retriever, build_graph(llm, retriever), judge)
    assert r.refused and r.retrieved == [] and r.faithfulness is None


def test_run_appends_and_resumes(tmp_path: Path) -> None:
    """La reprise ne refait jamais un résultat déjà enregistré."""
    path = tmp_path / "results.jsonl"
    golden = [ERASURE, OUT]
    seen: list[tuple[str, str]] = []

    def fake(config: evaluation.Config, it: GoldenItem) -> Result:
        """Faux run_item : note l'appel, renvoie un résultat vide."""
        seen.append((config, it.id))
        return result(config, it.id)

    assert evaluation.run(golden, path, fake, limit=1) == 3  # une question, trois configs
    assert evaluation.run(golden, path, fake) == 3  # reprend avec la 2e question seulement
    assert evaluation.run(golden, path, fake) == 0
    assert len(evaluation.load_results(path)) == 6 and len(set(seen)) == 6


def test_run_evaluates_questions_in_parallel(tmp_path: Path) -> None:
    """En parallèle : 24 lignes lisibles, sans doublon ni manque."""
    path = tmp_path / "results.jsonl"
    golden = [item(f"g{i:02}", "q", []) for i in range(8)]
    assert evaluation.run(golden, path, lambda c, it: result(c, it.id), workers=4) == 24
    results = evaluation.load_results(path)  # chaque ligne se lit : écritures jamais mélangées
    assert {(r.config, r.id) for r in results} == {
        (c, g.id) for c in evaluation.CONFIGS for g in golden
    }


def test_run_keeps_results_computed_before_an_error(tmp_path: Path) -> None:
    """Une erreur ne fait pas perdre les résultats déjà calculés."""
    path = tmp_path / "results.jsonl"

    def fails_on_agentic(config: evaluation.Config, it: GoldenItem) -> Result:
        """Échoue sur agentic, comme un quota épuisé."""
        if config == "agentic":
            raise RuntimeError("quota")
        return result(config, it.id)

    with pytest.raises(RuntimeError):
        evaluation.run([ERASURE], path, fails_on_agentic)
    assert [r.config for r in evaluation.load_results(path)] == ["naive", "hybrid"]


def test_metrics() -> None:
    """Chaque formule de métrique, dont « — » quand rien n'est mesuré."""
    golden = [ERASURE, item("g02", "q", ["gdpr:art-20", "gdpr:art-33"]), OUT]
    results = [
        result("agentic", "g01", retrieved=["gdpr:art-17"], cited=["gdpr:art-17", "x"],
               faithfulness=1.0, latency_s=2.0),
        result("agentic", "g02", retrieved=["gdpr:art-20"], refused=True, latency_s=4.0),
        result("agentic", "o01", refused=True, latency_s=1.0),
        result("naive", "g01", retrieved=["x"], faithfulness=0.5),
    ]  # fmt: skip
    m = compute_metrics(golden, results, "agentic")
    assert m.questions == 3
    assert m.hit_at_5 == 1.0
    assert m.recall_at_5 == pytest.approx((1 + 0.5) / 2)
    assert m.citation_precision == 0.5
    assert m.faithfulness == 1.0
    assert m.correct_refusals == 1.0 and m.wrong_refusals == 0.5
    assert (m.latency_p50, m.latency_p95) == (2.0, 4.0)
    assert compute_metrics(golden, results, "naive").hit_at_5 == 0.0
    empty = compute_metrics(golden, results, "hybrid")
    assert empty.questions == 0 and empty.hit_at_5 is None  # affiché « — », pas 0 %


def _patch_cli(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, retriever: Retriever, llm: ScriptedLLM
) -> None:
    """Remplace golden set, chemins, LLM et recherche par des faux."""
    golden = tmp_path / "golden.jsonl"
    golden.write_text(OUT.model_dump_json() + "\n", encoding="utf-8")
    monkeypatch.setattr(evaluation, "GOLDEN_PATH", golden)
    monkeypatch.setattr(evaluation, "REPORT_PATH", tmp_path / "report.md")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setattr(cli, "build_llm", lambda *_a, **_k: llm)
    monkeypatch.setattr(cli, "build_judge", lambda *_a, **_k: ScriptedLLM(CLAIMS, CLAIMS))
    monkeypatch.setattr(cli.factory, "build_retriever", lambda _: retriever)


def test_cli_evaluate_writes_the_report_and_gates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, retriever: Retriever
) -> None:
    """evaluate écrit le rapport, et le seuil fait échouer (code 1)."""
    llm = ScriptedLLM("Réponse [1].", "Réponse [1].", {"in_scope": False})
    _patch_cli(monkeypatch, tmp_path, retriever, llm)

    ran = CliRunner().invoke(cli.app, ["evaluate", "--min-faithfulness", "0.85"])
    assert ran.exit_code == 1, ran.output  # agentic n'a rien répondu : fidélité 0
    assert "o01 agentic" in ran.output
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "| Refus corrects (hors corpus) | 0% | 0% | 100% |" in report
    assert (tmp_path / "eval" / "results.jsonl").exists()


def test_cli_evaluate_stops_cleanly_on_quota(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, retriever: Retriever
) -> None:
    """Quota dépassé : arrêt propre, code 0."""

    class QuotaLLM(ScriptedLLM):
        """Faux LLM qui répond toujours par une erreur 429."""

        def complete(self, system: str, user: str) -> str:
            """Lève une erreur de quota (HTTP 429)."""
            request = httpx.Request("POST", "https://test")
            raise openai.RateLimitError(
                "quota", response=httpx.Response(429, request=request), body=None
            )

    _patch_cli(monkeypatch, tmp_path, retriever, QuotaLLM())
    ran = CliRunner().invoke(cli.app, ["evaluate"])
    assert ran.exit_code == 0, ran.output
    assert "quota reached" in ran.output


def test_report_keeps_the_hand_written_analysis(tmp_path: Path) -> None:
    """Régénérer le rapport garde la section Analyse."""
    path = tmp_path / "report.md"
    evaluation.write_report([ERASURE], [], path, "m")
    analysis = "## Analyse\n\nÀ garder.\n"
    path.write_text(path.read_text(encoding="utf-8") + "\n\n" + analysis, encoding="utf-8")
    evaluation.write_report([ERASURE], [result("naive", "g01")], path, "m")
    report = path.read_text(encoding="utf-8")
    assert "| Questions évaluées | 1/1 |" in report and report.endswith("\n\n" + analysis)
