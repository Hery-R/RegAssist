"""Langfuse tracing: one trace per question, one span per graph step, one generation per LLM call.

Spans come from `@observe` (graph.py) and generations from the `langfuse.openai` client
(llm.py). Without keys the client is created disabled, so the code runs the same.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from langfuse import Langfuse

if TYPE_CHECKING:
    from regassist.config import Settings


def init_tracing(s: Settings, enabled: bool = True) -> Langfuse:
    """Create the process-wide Langfuse client that `@observe` and `langfuse.openai` use."""
    secret = s.langfuse_secret_key.get_secret_value() if s.langfuse_secret_key else None
    enabled = enabled and bool(s.langfuse_public_key and secret)
    if not enabled:  # tracing is optional: silence the "no public_key" warnings of each step
        logging.getLogger("langfuse").setLevel(logging.ERROR + 1)
    return Langfuse(
        public_key=s.langfuse_public_key,
        secret_key=secret,
        base_url=s.langfuse_base_url,
        tracing_enabled=enabled,
    )
