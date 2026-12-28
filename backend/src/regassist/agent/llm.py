"""Accès aux modèles de chat via n'importe quelle API compatible OpenAI (NVIDIA NIM par défaut).

Deux modèles : un grand rédige et vérifie la réponse, un rapide trie la question et les extraits.
Le Protocol `LLM` permet aux tests d'utiliser un faux scripté, sans réseau.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Literal, Protocol

import langfuse.openai  # noqa: F401  (cet import modifie le SDK openai pour tracer chaque appel)
from openai import OpenAI

if TYPE_CHECKING:
    from regassist.config import Settings


class LLM(Protocol):
    """Ce dont l'agent a besoin : du texte libre, ou un objet JSON."""

    def complete(self, system: str, user: str) -> str:
        """Texte libre (rédaction de la réponse)."""
        ...

    def complete_json(self, system: str, user: str, *, strong: bool = False) -> dict[str, Any]:
        """Objet JSON ; `strong=True` demande le grand modèle."""
        ...


class OpenAICompatibleLLM:
    """Implémentation réelle, avec le SDK `openai` pointé sur `base_url` (NIM, Groq…)."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        fast_model: str,
        max_retries: int = 3,
        max_tokens: int | None = None,
        reasoning_effort: Literal["low"] | None = "low",
        fast_thinking: bool = True,
    ) -> None:
        """Client OpenAI pointé sur `base_url`, avec les deux modèles et leurs réglages."""
        # Le SDK réessaie seul sur les erreurs 429 (quota par minute) et les délais dépassés :
        # les offres gratuites mettent parfois une requête en file d'attente plusieurs minutes.
        self.client = OpenAI(
            base_url=base_url, api_key=api_key, max_retries=max_retries, timeout=120
        )
        self.model = model
        self.fast_model = fast_model
        self.max_tokens = max_tokens  # plafond de la réponse ; None = celui du fournisseur
        # Les modèles qui raisonnent « pensent » avant de répondre ; None n'envoie pas le
        # paramètre, pour les modèles qui le refusent.
        self.reasoning_effort = reasoning_effort
        self.fast_thinking = fast_thinking  # False : le modèle rapide répond sans raisonner

    def complete(self, system: str, user: str) -> str:
        """Grand modèle, texte libre : rédige la réponse."""
        return self._chat(self.model, system, user, json_mode=False)

    def complete_json(self, system: str, user: str, *, strong: bool = False) -> dict[str, Any]:
        """Mode JSON (modèle rapide sauf si `strong`), redemandé une fois si le JSON est cassé.

        Le mode JSON est une forte indication, pas une garantie : certains fournisseurs
        renvoient parfois un objet tronqué ou mal formé.
        """
        for attempt in range(2):
            model = self.model if strong else self.fast_model
            thinking = strong or self.fast_thinking
            reply = self._chat(model, system, user, json_mode=True, thinking=thinking)
            try:
                result: dict[str, Any] = json.loads(reply)
                return result
            except json.JSONDecodeError:
                if attempt == 1:  # 2e échec : on laisse remonter l'erreur
                    raise
        raise AssertionError("unreachable")  # pour mypy : la boucle renvoie ou lève toujours

    def _chat(
        self, model: str, system: str, user: str, *, json_mode: bool, thinking: bool = True
    ) -> str:
        """Un appel à l'API : consigne (system) + message (user) -> texte de la réponse."""
        extra: dict[str, Any] = {}
        if not thinking:
            extra["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        elif self.reasoning_effort is not None:
            extra["reasoning_effort"] = self.reasoning_effort
        response = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0,  # le moins de hasard possible (sans garantie chez NIM)
            response_format={"type": "json_object"} if json_mode else {"type": "text"},
            max_tokens=self.max_tokens,
            **extra,
        )
        return response.choices[0].message.content or ""  # None (réponse vide) -> ""


def build_llm(s: Settings, max_retries: int = 3) -> OpenAICompatibleLLM:
    """Le LLM de l'agent, d'après la config."""
    return OpenAICompatibleLLM(
        s.llm_base_url,
        _api_key(s),
        s.llm_model,
        s.llm_fast_model,
        max_retries,
        fast_thinking=s.llm_fast_thinking,
    )


def build_judge(s: Settings, max_retries: int = 3) -> OpenAICompatibleLLM:
    """Le juge de l'évaluation : d'une autre famille que le modèle qui rédige.

    Inkling juge les réponses de Nemotron. Raisonnement réduit (« low ») : sans ce réglage,
    il dépasse 8 000 tokens et sa note est coupée. Avec, il en prend 400 à 2 000.
    """
    return OpenAICompatibleLLM(
        s.llm_base_url,
        _api_key(s),
        s.llm_judge_model,
        s.llm_judge_model,  # un seul modèle pour tout
        max_retries,
        max_tokens=4000,
        reasoning_effort="low",
    )


def _api_key(s: Settings) -> str:
    """La clé API en clair, ou une erreur explicite si elle manque."""
    if s.llm_api_key is None or not s.llm_api_key.get_secret_value():
        raise RuntimeError(
            "LLM_API_KEY is not set: add your NVIDIA NIM key to .env (see .env.example)."
        )
    return s.llm_api_key.get_secret_value()
