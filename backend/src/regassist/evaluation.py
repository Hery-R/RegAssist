"""Évaluation sur le golden set : trois configurations, avec reprise d'un jour à l'autre.

    naive    recherche dense, top 5 -> réponse              (RAG classique)
    hybrid   dense + BM25 -> RRF -> rerank, top 5 -> réponse
    agentic  l'agent LangGraph (reformulation, tri, vérification, refus)

Chaque résultat (config, question) est ajouté à un fichier JSONL dès qu'il existe : si un
quota arrête l'exécution, la suivante reprend là où elle s'était arrêtée. Le rapport est
toujours recalculé à partir de ce fichier.

La fidélité suit la définition RAGAS (part des affirmations de la réponse appuyées par les
extraits), jugée en un seul appel par un modèle d'une autre famille.
"""

from __future__ import annotations

import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from threading import Lock
from typing import TYPE_CHECKING, Literal, cast

from pydantic import BaseModel

from regassist.agent.graph import (
    GENERATE_PROMPT,
    TOP_K,
    State,
    answer_from,
    citations,
    normalize_citations,
    passages,
)
from regassist.config import REPO_ROOT
from regassist.retrieval.retriever import Mode

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from langgraph.graph.state import CompiledStateGraph

    from regassist.agent.llm import LLM
    from regassist.ingestion.models import Chunk
    from regassist.retrieval.retriever import Retriever

GOLDEN_PATH = REPO_ROOT / "eval" / "golden.jsonl"  # l'examen : 60 questions de référence
REPORT_PATH = REPO_ROOT / "eval" / "report.md"

Config = Literal["naive", "hybrid", "agentic"]  # mypy refuse toute autre valeur
CONFIGS: tuple[Config, ...] = ("naive", "hybrid", "agentic")

# Prompt du juge : découper la réponse en affirmations, puis dire si chacune est sourcée.
FAITHFULNESS_PROMPT = """On te donne des extraits numérotés de règlements et une réponse.
Découpe la réponse en affirmations factuelles distinctes, puis indique pour chacune si elle est \
entièrement justifiée par les extraits (une affirmation vraie mais absente des extraits n'est \
PAS justifiée).
Réponds en JSON, chaque affirmation résumée en 10 mots au plus :
{"claims": [{"claim": "...", "supported": true|false}]}"""


class GoldenItem(BaseModel):
    """Une question du golden set, avec sa réponse et ses paragraphes de référence."""

    id: str  # a = AI Act, g = RGPD, d = DORA, x = croisé, o = hors périmètre
    type: str  # factual, multi_hop, cross_regulation, out_of_scope
    regulation: str
    question: str
    reference_answer: str
    reference_chunks: list[str]  # vide = question hors périmètre

    @property
    def answerable(self) -> bool:
        """Couverte par le corpus (au moins un paragraphe de référence) ?"""
        return bool(self.reference_chunks)


class Result(BaseModel):
    """Le résultat d'une configuration sur une question : une ligne de results.jsonl."""

    config: Config
    id: str
    retrieved: list[str]  # ids renvoyés par la recherche, meilleur d'abord
    cited: list[str]  # ids cités dans la réponse
    refused: bool
    answer: str
    faithfulness: float | None  # None si refus, ou si le juge ne trouve aucune affirmation
    latency_s: float  # temps de l'agent seul (le juge n'est pas compté)


def load_golden(path: Path) -> list[GoldenItem]:
    """Lit les questions du golden set."""
    with path.open(encoding="utf-8") as f:
        return [GoldenItem.model_validate_json(line) for line in f if line.strip()]


def load_results(path: Path) -> list[Result]:
    """Résultats déjà calculés ; liste vide au premier lancement."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [Result.model_validate_json(line) for line in f if line.strip()]


def judge_faithfulness(judge: LLM, chunks: list[Chunk], answer: str) -> float | None:
    """Part des affirmations appuyées par les extraits (2 sur 3 -> 0,67)."""
    user = f"Extraits :\n\n{passages(chunks)}\n\nRéponse :\n{answer}"
    claims = judge.complete_json(FAITHFULNESS_PROMPT, user).get("claims", [])
    if not claims:
        return None  # « pas mesuré », et non 0 : on ne pénalise pas sans raison
    return sum(bool(c.get("supported")) for c in claims) / len(claims)


def run_one(
    config: Config,
    item: GoldenItem,
    llm: LLM,
    retriever: Retriever,
    graph: CompiledStateGraph[State, None, State, State],
    judge: LLM,
) -> Result:
    """Répond à une question avec une configuration, puis fait noter la réponse par le juge."""
    start = time.perf_counter()
    if config == "agentic":
        retrieved: list[Chunk] = []
        state: State = {}
        # stream_mode="values" donne l'état complet après chaque étape du graphe
        for values in graph.stream({"question": item.question}, stream_mode="values"):
            state = cast("State", values)
            if not retrieved and state.get("chunks"):
                retrieved = state["chunks"]  # 1re apparition des extraits = sortie de retrieve
        answer = answer_from(state)
        used = state.get("chunks", [])  # extraits gardés par grade : ceux que le modèle a lus
        refused, text, cited = answer.refused, answer.text, [c.id for c in answer.citations]
    else:
        # naive / hybrid : recherche puis un seul appel au LLM, sans refus possible.
        mode = Mode.NAIVE if config == "naive" else Mode.HYBRID
        retrieved = used = retriever.search(item.question, TOP_K, mode)
        user = f"Extraits :\n\n{passages(used)}\n\nQuestion : {item.question}"
        text = normalize_citations(llm.complete(GENERATE_PROMPT, user))
        refused, cited = False, [c.id for c in citations(text, used)]
    latency = time.perf_counter() - start  # mesurée avant l'appel au juge
    return Result(
        config=config,
        id=item.id,
        retrieved=[c.id for c in retrieved],
        cited=cited,
        refused=refused,
        answer=text,
        faithfulness=None if refused else judge_faithfulness(judge, used, text),
        latency_s=round(latency, 2),
    )


def run(
    golden: list[GoldenItem],
    results_path: Path,
    run_item: Callable[[Config, GoldenItem], Result],
    limit: int | None = None,
    workers: int = 1,
) -> int:
    """Évalue ce qui manque, question par question (toutes configs), en ajoutant chaque résultat.

    `workers` questions tournent en même temps : chaque appel attend surtout l'API, et les
    threads font se recouvrir ces attentes. Renvoie le nombre de résultats ajoutés. Une erreur
    (ex. quota) remonte une fois que tout ce qui était calculé est enregistré.
    """
    # Reprise : on ne refait que les paires (config, question) absentes du fichier.
    done = {(r.config, r.id) for r in load_results(results_path)}
    todo = [item for item in golden if any((c, item.id) not in done for c in CONFIGS)]
    results_path.parent.mkdir(parents=True, exist_ok=True)
    lock = Lock()  # un seul thread écrit à la fois : les lignes ne se mélangent jamais

    def evaluate_question(item: GoldenItem) -> int:
        """Les configs manquantes d'une question ; chaque résultat est écrit tout de suite."""
        added = 0
        for config in CONFIGS:
            if (config, item.id) in done:
                continue
            result = run_item(config, item)
            with lock, results_path.open("a", encoding="utf-8") as f:  # "a" = ajout en fin
                f.write(result.model_dump_json() + "\n")
            added += 1
        return added

    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(evaluate_question, item) for item in todo[:limit]]
        try:
            return sum(f.result() for f in as_completed(futures))
        except BaseException:  # erreur ou Ctrl+C : rien de nouveau ne démarre, l'en-cours finit
            pool.shutdown(cancel_futures=True)
            raise


class Metrics(BaseModel):
    """Métriques d'une configuration ; None = rien à mesurer (affiché « — »)."""

    questions: int
    hit_at_5: float | None  # questions couvertes avec au moins une référence trouvée
    recall_at_5: float | None  # part des références trouvées, en moyenne
    citation_precision: float | None  # citations qui sont des références, par réponse
    faithfulness: float | None  # fidélité RAGAS, moyenne des réponses notées
    correct_refusals: float | None  # questions hors périmètre refusées
    wrong_refusals: float | None  # questions couvertes refusées
    latency_p50: float | None  # médiane
    latency_p95: float | None  # 95e centile : le « pire cas courant »


def _mean(values: list[float]) -> float | None:
    """Moyenne, ou None si la liste est vide (et non 0, qui serait trompeur)."""
    return statistics.fmean(values) if values else None


def compute_metrics(golden: list[GoldenItem], results: list[Result], config: Config) -> Metrics:
    """Calcule toutes les métriques d'une configuration à partir des résultats bruts."""
    items = {g.id: g for g in golden}
    rows = [(r, items[r.id]) for r in results if r.config == config and r.id in items]
    answerable = [(r, g) for r, g in rows if g.answerable]
    out_of_scope = [r for r, g in rows if not g.answerable]
    answered = [(r, g) for r, g in answerable if not r.refused]
    latencies = sorted(r.latency_s for r, _ in rows)

    def found(ids: list[str], g: GoldenItem) -> int:
        """Nombre d'ids qui sont des paragraphes de référence de la question."""
        return len(set(ids) & set(g.reference_chunks))

    return Metrics(
        questions=len(rows),
        hit_at_5=_mean([float(found(r.retrieved, g) > 0) for r, g in answerable]),
        recall_at_5=_mean([found(r.retrieved, g) / len(g.reference_chunks) for r, g in answerable]),
        citation_precision=_mean(
            [found(r.cited, g) / len(r.cited) for r, g in answered if r.cited]
        ),
        faithfulness=_mean([r.faithfulness for r, _ in rows if r.faithfulness is not None]),
        correct_refusals=_mean([float(r.refused) for r in out_of_scope]),
        wrong_refusals=_mean([float(r.refused) for r, _ in answerable]),
        latency_p50=latencies[len(latencies) // 2] if latencies else None,
        latency_p95=latencies[round(0.95 * (len(latencies) - 1))] if latencies else None,
    )


ROWS = [  # lignes du tableau : (libellé, champ de Metrics, format d'affichage)
    ("Hit@5 (recherche)", "hit_at_5", "{:.0%}"),
    ("Recall@5 (recherche)", "recall_at_5", "{:.0%}"),
    ("Précision des citations", "citation_precision", "{:.0%}"),
    ("Faithfulness (RAGAS)", "faithfulness", "{:.2f}"),
    ("Refus corrects (hors corpus)", "correct_refusals", "{:.0%}"),
    ("Refus à tort (questions couvertes)", "wrong_refusals", "{:.0%}"),
    ("Latence p50", "latency_p50", "{:.1f} s"),
    ("Latence p95", "latency_p95", "{:.1f} s"),
]


def render_report(metrics: dict[Config, Metrics], total: int, models: str) -> str:
    """Le rapport Markdown : en-tête, tableau comparatif, définitions."""

    def row(label: str, values: list[str]) -> str:
        """Une ligne de tableau Markdown."""
        return f"| {label} | " + " | ".join(values) + " |"

    lines = [
        "# Rapport d'évaluation",
        "",
        f"Généré le {date.today().isoformat()} par `regassist evaluate` · {models}.",
        "",
        row("Métrique", list(metrics)),
        "|---|" + "---|" * len(metrics),
        row("Questions évaluées", [f"{m.questions}/{total}" for m in metrics.values()]),
    ]
    for label, field, fmt in ROWS:
        values = [getattr(m, field) for m in metrics.values()]
        lines.append(row(label, ["—" if v is None else fmt.format(v) for v in values]))
    return "\n".join([*lines, "", DEFINITIONS])


DEFINITIONS = """## Définitions

- **Configurations** : `naive` = recherche dense seule puis réponse ; `hybrid` = dense + BM25, \
fusion RRF, reranker, puis réponse ; `agentic` = l'agent LangGraph (reformulation, tri des \
extraits, vérification, refus). Les deux premières ne refusent jamais.
- **Hit@5 / Recall@5** : sur les questions couvertes, au moins un / la part des morceaux de \
référence du golden set parmi les 5 morceaux renvoyés par la recherche.
- **Précision des citations** : part des morceaux cités dans la réponse qui sont des morceaux \
de référence (comparaison exacte au paragraphe près : sévère).
- **Faithfulness** : définition RAGAS, part des affirmations de la réponse appuyées par les \
extraits fournis au modèle, jugée par un modèle d'une autre famille en un seul appel.
- **Refus** : hors corpus = questions `o01`–`o06` ; à tort = questions couvertes refusées.
"""


def write_report(
    golden: list[GoldenItem], results: list[Result], path: Path, models: str
) -> dict[Config, Metrics]:
    """Régénère les tableaux en gardant la section `## Analyse` écrite à la main, s'il y en a."""
    metrics = {c: compute_metrics(golden, results, c) for c in CONFIGS}
    old = path.read_text(encoding="utf-8") if path.exists() else ""
    analysis = old[old.index(ANALYSIS) :] if ANALYSIS in old else ""  # de « ## Analyse » à la fin
    report = render_report(metrics, len(golden), models)
    path.write_text(report + ("\n\n" + analysis if analysis else ""), encoding="utf-8")
    return metrics


ANALYSIS = "## Analyse"  # titre qui marque le début de la partie écrite à la main
