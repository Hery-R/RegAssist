"""Point d'entrée en ligne de commande `regassist`. Les commandes s'ajoutent phase par phase.

Les docstrings des commandes servent aussi de texte d'aide (`regassist --help`).
"""

from __future__ import annotations

import time
from collections import Counter
from typing import Annotated

import openai
import typer

from regassist import __version__, evaluation
from regassist.agent import classifier
from regassist.agent.graph import ask as run_agent
from regassist.agent.graph import build_graph
from regassist.agent.llm import build_judge, build_llm
from regassist.agent.tracing import init_tracing
from regassist.config import get_settings
from regassist.ingestion.pipeline import ingest as run_ingest
from regassist.ingestion.pipeline import load_chunks
from regassist.retrieval import factory
from regassist.retrieval.retriever import Mode

app = typer.Typer(no_args_is_help=True)  # sans argument : affiche l'aide


@app.callback()
def main() -> None:
    """RegAssist : RAG agentique sur la réglementation européenne."""


@app.command()
def version() -> None:
    """Affiche la version du paquet."""
    typer.echo(__version__)


@app.command()
def ingest(
    force: Annotated[bool, typer.Option(help="Re-download even if files exist.")] = False,
) -> None:
    """Télécharge les règlements sur EUR-Lex et écrit data/processed/chunks.jsonl."""
    data = get_settings().data_dir
    out = data / "processed" / "chunks.jsonl"
    chunks = run_ingest(data / "raw", out, force)
    # Petit bilan : nombre de morceaux par règlement et par type.
    for (reg, kind), n in sorted(Counter((c.regulation, c.kind) for c in chunks).items()):
        typer.echo(f"{reg:6} {kind:8} {n:5}")
    typer.echo(f"{len(chunks)} chunks -> {out}")


@app.command()
def index() -> None:
    """Calcule les vecteurs (dense + BM25) de chaque morceau et reconstruit la collection Qdrant."""
    s = get_settings()
    chunks = load_chunks(s.data_dir / "processed" / "chunks.jsonl")
    dense = factory.build_dense(s)
    store = factory.build_store(s)
    store.recreate(dense.dim)  # on repart d'une collection vide
    typer.echo(f"Indexing {len(chunks)} chunks into '{s.qdrant_collection}' ({s.embedding_model})…")
    start = time.perf_counter()
    store.index(chunks, dense, factory.build_sparse(s))
    typer.echo(f"{store.count()} points indexed in {time.perf_counter() - start:.0f}s")


@app.command()
def search(
    query: str,
    top_k: Annotated[int, typer.Option("--top-k")] = 5,
    mode: Annotated[Mode, typer.Option()] = Mode.HYBRID,
    regulation: Annotated[
        list[str] | None, typer.Option(help="Filter: aiact, gdpr, dora (repeatable).")
    ] = None,
) -> None:
    """Cherche dans les règlements et affiche les meilleurs morceaux (sans LLM)."""
    retriever = factory.build_retriever(get_settings(), rerank=mode is Mode.HYBRID)
    start = time.perf_counter()
    results = retriever.search(query, top_k, mode, regulation or None)
    typer.echo(f"{len(results)} results in {time.perf_counter() - start:.2f}s\n")
    for i, chunk in enumerate(results, start=1):
        typer.echo(f"{i}. [{chunk.id}] {chunk.citation} — {chunk.title or ''}")
        typer.echo(f"   {chunk.text[:200].replace(chr(10), ' ')}…\n")  # aperçu sur une ligne


@app.command()
def ask(question: str) -> None:
    """Répond à une question en citant les articles, ou refuse explicitement."""
    s = get_settings()
    langfuse = init_tracing(s)
    graph = build_graph(build_llm(s), factory.build_retriever(s))
    start = time.perf_counter()
    answer = run_agent(graph, question)
    langfuse.flush()  # les traces partent en arrière-plan : on les envoie avant de quitter
    typer.echo(f"{answer.text}\n")
    for c in answer.citations:
        typer.echo(f"[{c.number}] {c.citation} — {c.url}")
    typer.echo(f"\n({time.perf_counter() - start:.1f}s)")


@app.command()
def classify(description: str) -> None:
    """Classe un système d'IA selon l'AI Act et affiche le résultat en JSON."""
    s = get_settings()
    langfuse = init_tracing(s)
    result = classifier.classify(build_llm(s), factory.build_retriever(s), description)
    langfuse.flush()
    typer.echo(result.model_dump_json(indent=2))  # JSON validé par Pydantic


@app.command("classify-eval")
def classify_eval() -> None:
    """Passe les cas de eval/classification.jsonl et affiche la justesse du classifieur."""
    s = get_settings()
    init_tracing(s, enabled=False)
    llm, retriever = build_llm(s, max_retries=8), factory.build_retriever(s)
    cases = classifier.load_cases(classifier.CASES_PATH)
    correct = 0
    for case in cases:
        got = classifier.classify(llm, retriever, case.description)
        ok = got.risk_level == case.expected
        correct += ok
        flag = "ok " if ok else "NON"  # NON = mauvais niveau, à relire
        typer.echo(f"{flag} {case.id} attendu {case.expected:10} obtenu {got.risk_level:10}")
    typer.echo(f"\n{correct}/{len(cases)} niveaux corrects")


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="0.0.0.0 inside Docker.")] = "127.0.0.1",
    port: Annotated[int, typer.Option()] = 8000,
) -> None:
    """Lance l'API HTTP (documentation interactive sur /docs)."""
    import uvicorn  # importé ici : les autres commandes n'en ont pas besoin

    uvicorn.run("regassist.api:app", host=host, port=port)


@app.command()
def mcp() -> None:
    """Lance le serveur MCP sur stdin/stdout (à déclarer dans Claude Desktop ou un IDE)."""
    from regassist.mcp_server import create_server  # le SDK MCP n'est chargé qu'ici

    create_server().run()  # transport stdio par défaut


@app.command()
def evaluate(
    limit: Annotated[
        int | None, typer.Option(help="Evaluate at most N new questions (all 3 configs each).")
    ] = None,
    min_faithfulness: Annotated[
        float | None, typer.Option(help="Exit with code 1 if agentic faithfulness is lower.")
    ] = None,
    workers: Annotated[int, typer.Option(help="Questions evaluated at the same time.")] = 4,
) -> None:
    """Passe le golden set en naive / hybrid / agentic (avec reprise) et écrit eval/report.md."""
    s = get_settings()
    init_tracing(s, enabled=False)  # 180 exécutions noieraient les traces
    golden = evaluation.load_golden(evaluation.GOLDEN_PATH)
    results_path = s.data_dir / "eval" / "results.jsonl"
    # Plus de réessais qu'en usage normal : une évaluation longue croise forcément des 429.
    llm, judge = build_llm(s, max_retries=8), build_judge(s, max_retries=8)
    retriever = factory.build_retriever(s)
    graph = build_graph(llm, retriever)

    def run_item(config: evaluation.Config, item: evaluation.GoldenItem) -> evaluation.Result:
        """Évalue une paire (config, question) et affiche une ligne de progression."""
        result = evaluation.run_one(config, item, llm, retriever, graph, judge)
        status = "refus" if result.refused else f"faithfulness {result.faithfulness}"
        typer.echo(f"{item.id} {config:8} {result.latency_s:5.1f}s  {status}")
        return result

    try:
        added = evaluation.run(golden, results_path, run_item, limit, workers)
        typer.echo(f"\n{added} new results saved in {results_path}")
    except openai.RateLimitError as e:  # quota épuisé malgré les réessais : arrêt propre
        typer.echo(f"\nLLM quota reached ({e.message})")
        typer.echo("Results so far are saved. Run the command again later.")

    # Le rapport est toujours recalculé à partir de tout le fichier de résultats.
    results = evaluation.load_results(results_path)
    models = (
        f"réponse et vérification {s.llm_model}, tri {s.llm_fast_model}, juge {s.llm_judge_model}"
    )
    metrics = evaluation.write_report(golden, results, evaluation.REPORT_PATH, models)
    typer.echo(evaluation.REPORT_PATH.read_text(encoding="utf-8").split("## Définitions")[0])
    # Seuil pour la CI : « rien de mesuré » compte comme un échec.
    faithfulness = metrics["agentic"].faithfulness or 0.0
    if min_faithfulness is not None and faithfulness < min_faithfulness:
        typer.echo(f"Agentic faithfulness below {min_faithfulness}")
        raise typer.Exit(1)  # code de sortie 1 = la CI échoue
