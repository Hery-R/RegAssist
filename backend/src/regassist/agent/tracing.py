"""Traçage Langfuse : une trace par question, un span par étape, une génération par appel LLM.

Les spans viennent de `@observe` (graph.py), les générations du client `langfuse.openai`
(llm.py). Sans clés, le client est créé désactivé : le code tourne pareil.
Les données personnelles reconnaissables sont masquées avant l'envoi (voir `mask_pii`).
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Any

from langfuse import Langfuse

if TYPE_CHECKING:
    from regassist.config import Settings

# Données personnelles à repérer dans les textes tracés : motif -> remplacement.
PII_PATTERNS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[email]"),
    (re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b"), "[iban]"),
    (re.compile(r"\b\d{4}(?:[ -]?\d{4}){3}\b"), "[carte]"),  # avant le téléphone
    (re.compile(r"(?:\+33 ?|\b0)[1-9](?:[ .-]?\d{2}){4}\b"), "[téléphone]"),
]


def mask_pii(*, data: Any, **_: Any) -> Any:
    """Remplace emails, IBAN, cartes et téléphones dans tout ce qui part vers Langfuse.

    Parcourt dictionnaires et listes : questions, extraits et réponses sont tous couverts.
    """
    if isinstance(data, str):
        for pattern, label in PII_PATTERNS:
            data = pattern.sub(label, data)
        return data
    if isinstance(data, dict):
        return {k: mask_pii(data=v) for k, v in data.items()}
    if isinstance(data, list | tuple):
        return [mask_pii(data=v) for v in data]
    return data


def init_tracing(s: Settings, enabled: bool = True) -> Langfuse:
    """Crée le client Langfuse global utilisé par `@observe` et `langfuse.openai`.

    `enabled=False` coupe le traçage même avec des clés (l'évaluation : 180 exécutions).
    """
    secret = s.langfuse_secret_key.get_secret_value() if s.langfuse_secret_key else None
    enabled = enabled and bool(s.langfuse_public_key and secret)
    if not enabled:  # traçage optionnel : on fait taire l'avertissement « no public_key »
        logging.getLogger("langfuse").setLevel(logging.ERROR + 1)
    return Langfuse(
        public_key=s.langfuse_public_key,
        secret_key=secret,
        base_url=s.langfuse_base_url,
        tracing_enabled=enabled,
        mask=mask_pii,
    )
