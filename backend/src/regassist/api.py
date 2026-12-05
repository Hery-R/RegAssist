"""API HTTP (FastAPI) : santé, questions en streaming SSE, classification AI Act.

    GET  /health    -> {"status": "ok"}
    POST /ask       -> flux SSE : un événement « step » par étape du graphe, puis « answer »
    POST /classify  -> le JSON du classifieur

La réponse n'est pas envoyée mot à mot : elle doit d'abord passer l'étape « check ».
On diffuse donc la progression (les étapes), puis la réponse vérifiée d'un bloc.
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, cast

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langfuse import get_client
from pydantic import BaseModel, Field
from starlette.concurrency import iterate_in_threadpool

from regassist import __version__
from regassist.agent import classifier
from regassist.agent.graph import State, answer_from, build_graph
from regassist.agent.llm import build_llm
from regassist.agent.tracing import init_tracing
from regassist.config import get_settings
from regassist.ratelimit import RateLimiter
from regassist.retrieval import factory

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from langgraph.graph.state import CompiledStateGraph

    from regassist.agent.llm import LLM
    from regassist.retrieval.retriever import Retriever

logger = logging.getLogger(__name__)

# Message unique en cas de panne : on ne montre jamais l'erreur interne au client.
FAILURE = "Le service est momentanément indisponible. Réessayez dans un instant."
# Messages des refus 429 (trop de requêtes), lus par le front.
TOO_FAST = "Trop de requêtes : réessayez dans une minute."
DAILY_QUOTA = "Le quota quotidien de la démonstration est atteint : réessayez demain."


class AskRequest(BaseModel):
    """Corps de POST /ask ; les limites de taille bloquent les requêtes abusives."""

    question: str = Field(min_length=3, max_length=1000)


class ClassifyRequest(BaseModel):
    """Corps de POST /classify."""

    description: str = Field(min_length=10, max_length=2000)


def sse(event: str, data: dict[str, Any]) -> str:
    """Un événement SSE : « event: … », « data: <json> », puis une ligne vide."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def stream_answer(
    graph: CompiledStateGraph[State, None, State, State], question: str
) -> AsyncIterator[str]:
    """Exécute le graphe étape par étape et émet la progression, puis la réponse."""
    # Racine de la trace Langfuse ; les spans des étapes s'y rattachent.
    with get_client().start_as_current_observation(name="ask", as_type="agent") as span:
        state: State = {"question": question}
        try:
            # graph.stream est bloquant : chaque étape tourne dans un thread, sans geler le serveur.
            updates = graph.stream(state, stream_mode="updates")
            async for update in iterate_in_threadpool(updates):
                for node, change in update.items():  # {"grade": {"chunks": [...]}}
                    state.update(cast("State", change or {}))  # état final reconstruit
                    yield sse("step", {"node": node})
            answer = answer_from(state)
        except Exception:
            logger.exception("ask failed")  # le détail reste dans les logs du serveur
            yield sse("error", {"message": FAILURE})
            return
        span.update(input=question, output=answer.model_dump())
        yield sse("answer", answer.model_dump())


def create_app(llm: LLM | None = None, retriever: Retriever | None = None) -> FastAPI:
    """Construit l'application ; les tests injectent un faux LLM et un petit corpus."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Au démarrage : modèles et graphe créés une seule fois. À l'arrêt : traces envoyées."""
        s = get_settings()
        langfuse = init_tracing(s)
        app.state.llm = llm or build_llm(s)
        app.state.retriever = retriever or factory.build_retriever(s)
        app.state.graph = build_graph(app.state.llm, app.state.retriever)
        yield
        langfuse.flush()

    s = get_settings()
    app = FastAPI(title="RegAssist", version=__version__, lifespan=lifespan)
    # CORS : le navigateur n'autorise le front à lire nos réponses que si on le déclare ici.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=s.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    # Créées ici : chaque application (et chaque test) a ses propres compteurs.
    per_ip = RateLimiter(s.rate_limit_per_minute, window=60)
    per_day = RateLimiter(s.rate_limit_per_day, window=24 * 3600)

    def rate_limit(request: Request) -> None:
        """Dépendance de /ask et /classify : 429 si une limite est atteinte."""
        ip = request.client.host if request.client else "unknown"
        if not per_ip.allow(ip):
            raise HTTPException(429, TOO_FAST, headers={"Retry-After": "60"})
        if not per_day.allow("all"):  # une seule clé : le total du service
            raise HTTPException(429, DAILY_QUOTA)

    @app.get("/health")
    def health() -> dict[str, str]:
        """Le serveur répond (utilisé par Docker et Cloud Run)."""
        return {"status": "ok", "version": __version__}

    # dependencies : rate_limit passe avant la fonction ; une 429 l'empêche de tourner.
    @app.post("/ask", dependencies=[Depends(rate_limit)])
    def ask(body: AskRequest, request: Request) -> StreamingResponse:
        """Question -> flux SSE (étapes puis réponse citée, ou refus)."""
        return StreamingResponse(
            stream_answer(request.app.state.graph, body.question),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},  # un flux ne doit jamais être mis en cache
        )

    @app.post("/classify", dependencies=[Depends(rate_limit)])
    def classify(body: ClassifyRequest, request: Request) -> classifier.Classification:
        """Description d'un système d'IA -> niveau de risque AI Act, en JSON validé."""
        # Fonction normale (pas async) : FastAPI la lance dans un thread, le serveur reste libre.
        try:
            return classifier.classify(
                request.app.state.llm, request.app.state.retriever, body.description
            )
        except Exception as e:
            logger.exception("classify failed")
            raise HTTPException(status_code=502, detail=FAILURE) from e  # 502 = panne en amont

    return app


app = create_app()  # lancé par `regassist serve` ou `uvicorn regassist.api:app`
