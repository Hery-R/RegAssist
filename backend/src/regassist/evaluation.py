"""Evaluation on the golden set: three configurations, resumable across days.

    naive    dense search, top 5 -> answer                 (classic RAG)
    hybrid   dense + BM25 -> RRF -> rerank, top 5 -> answer
    agentic  the LangGraph agent (rewrite, grading, grounding check, refusals)

Every (config, question) result is appended to a JSONL file as soon as it exists: when the
free-tier daily quota stops a run, the next run resumes where it left off. The report is
always recomputed from that file.

Faithfulness follows the RAGAS definition (share of the answer's claims supported by the
retrieved passages), judged in a single call by a model of another family.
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

GOLDEN_PATH = REPO_ROOT / "eval" / "golden.jsonl"
REPORT_PATH = REPO_ROOT / "eval" / "report.md"

Config = Literal["naive", "hybrid", "agentic"]
CONFIGS: tuple[Config, ...] = ("naive", "hybrid", "agentic")

FAITHFULNESS_PROMPT = """On te donne des extraits numérotés de règlements et une réponse.
Découpe la réponse en affirmations factuelles distinctes, puis indique pour chacune si elle est \
entièrement justifiée par les extraits (une affirmation vraie mais absente des extraits n'est \
PAS justifiée).
Réponds en JSON, chaque affirmation résumée en 10 mots au plus :
{"claims": [{"claim": "...", "supported": true|false}]}"""


class GoldenItem(BaseModel):
    id: str
    type: str
    regulation: str
    question: str
    reference_answer: str
    reference_chunks: list[str]

    @property
    def answerable(self) -> bool:
        return bool(self.reference_chunks)


class Result(BaseModel):
    config: Config
    id: str
    retrieved: list[str]  # chunk ids returned by the search, best first
    cited: list[str]  # chunk ids cited in the answer
    refused: bool
    answer: str
    faithfulness: float | None  # None when refused or when the judge finds no claim
    latency_s: float


def load_golden(path: Path) -> list[GoldenItem]:
    with path.open(encoding="utf-8") as f:
        return [GoldenItem.model_validate_json(line) for line in f if line.strip()]


def load_results(path: Path) -> list[Result]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [Result.model_validate_json(line) for line in f if line.strip()]


def judge_faithfulness(judge: LLM, chunks: list[Chunk], answer: str) -> float | None:
    user = f"Extraits :\n\n{passages(chunks)}\n\nRéponse :\n{answer}"
    claims = judge.complete_json(FAITHFULNESS_PROMPT, user).get("claims", [])
    if not claims:
        return None
    return sum(bool(c.get("supported")) for c in claims) / len(claims)


def run_one(
    config: Config,
    item: GoldenItem,
    llm: LLM,
    retriever: Retriever,
    graph: CompiledStateGraph[State, None, State, State],
    judge: LLM,
) -> Result:
    start = time.perf_counter()
    if config == "agentic":
        retrieved: list[Chunk] = []
        state: State = {}
        # stream_mode="values" yields the full state after each step of the graph
        for values in graph.stream({"question": item.question}, stream_mode="values"):
            state = cast("State", values)
            if not retrieved and state.get("chunks"):
                retrieved = state["chunks"]  # first time chunks appear = output of retrieve
        answer = answer_from(state)
        used = state.get("chunks", [])  # passages kept by grading
        refused, text, cited = answer.refused, answer.text, [c.id for c in answer.citations]
    else:
        mode = Mode.NAIVE if config == "naive" else Mode.HYBRID
        retrieved = used = retriever.search(item.question, TOP_K, mode)
        user = f"Extraits :\n\n{passages(used)}\n\nQuestion : {item.question}"
        text = normalize_citations(llm.complete(GENERATE_PROMPT, user))
        refused, cited = False, [c.id for c in citations(text, used)]
    latency = time.perf_counter() - start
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
    """Evaluate what is missing, question by question (all configs), appending each result.

    `workers` questions run at the same time: each call mostly waits for the LLM API, so
    threads overlap those waits. Returns how many results were added. Errors (e.g. quota
    reached) propagate after everything already computed has been saved.
    """
    done = {(r.config, r.id) for r in load_results(results_path)}
    todo = [item for item in golden if any((c, item.id) not in done for c in CONFIGS)]
    results_path.parent.mkdir(parents=True, exist_ok=True)
    lock = Lock()  # one writer at a time, so lines never interleave

    def evaluate_question(item: GoldenItem) -> int:
        added = 0
        for config in CONFIGS:
            if (config, item.id) in done:
                continue
            result = run_item(config, item)
            with lock, results_path.open("a", encoding="utf-8") as f:
                f.write(result.model_dump_json() + "\n")
            added += 1
        return added

    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(evaluate_question, item) for item in todo[:limit]]
        try:
            return sum(f.result() for f in as_completed(futures))
        except BaseException:  # error or Ctrl+C: start nothing new, let running ones finish
            pool.shutdown(cancel_futures=True)
            raise


class Metrics(BaseModel):
    """None = nothing to measure yet (e.g. no out-of-scope question evaluated)."""

    questions: int
    hit_at_5: float | None  # answerable questions with at least one reference chunk retrieved
    recall_at_5: float | None  # share of reference chunks retrieved, averaged
    citation_precision: float | None  # cited chunks that are reference chunks, per answer
    faithfulness: float | None  # RAGAS-style, averaged over answers the judge could score
    correct_refusals: float | None  # out-of-scope questions that were refused
    wrong_refusals: float | None  # answerable questions that were refused
    latency_p50: float | None
    latency_p95: float | None


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def compute_metrics(golden: list[GoldenItem], results: list[Result], config: Config) -> Metrics:
    items = {g.id: g for g in golden}
    rows = [(r, items[r.id]) for r in results if r.config == config and r.id in items]
    answerable = [(r, g) for r, g in rows if g.answerable]
    out_of_scope = [r for r, g in rows if not g.answerable]
    answered = [(r, g) for r, g in answerable if not r.refused]
    latencies = sorted(r.latency_s for r, _ in rows)

    def found(ids: list[str], g: GoldenItem) -> int:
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


ROWS = [  # (label, field, format)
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
    def row(label: str, values: list[str]) -> str:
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
    """Regenerate the tables, keeping the hand-written `## Analyse` section if there is one."""
    metrics = {c: compute_metrics(golden, results, c) for c in CONFIGS}
    old = path.read_text(encoding="utf-8") if path.exists() else ""
    analysis = old[old.index(ANALYSIS) :] if ANALYSIS in old else ""
    report = render_report(metrics, len(golden), models)
    path.write_text(report + ("\n\n" + analysis if analysis else ""), encoding="utf-8")
    return metrics


ANALYSIS = "## Analyse"
