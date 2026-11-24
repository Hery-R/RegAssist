"""Traçage Langfuse : une trace par question, un span par étape, une génération par appel LLM.

Les spans viennent de `@observe` (graph.py), les générations du client `langfuse.openai`
(llm.py). Sans clés, le client est créé désactivé : le code tourne pareil.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from langfuse import Langfuse

if TYPE_CHECKING:
    from regassist.config import Settings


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
    )
