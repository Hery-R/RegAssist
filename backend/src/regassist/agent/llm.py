"""Chat model access through any OpenAI-compatible API (Groq by default).

Two models: a strong one writes the answer, a fast one routes and checks.
The `LLM` Protocol lets tests use a scripted fake instead of the network.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Literal, Protocol

import langfuse.openai  # noqa: F401  (importing it patches the openai SDK to trace every call)
from openai import OpenAI

if TYPE_CHECKING:
    from regassist.config import Settings


class LLM(Protocol):
    def complete(self, system: str, user: str) -> str: ...
    def complete_json(self, system: str, user: str) -> dict[str, Any]: ...


class OpenAICompatibleLLM:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        fast_model: str,
        max_retries: int = 3,
        max_tokens: int | None = None,
        reasoning_effort: Literal["none", "low"] = "low",
    ) -> None:
        # Retries back off on HTTP 429 (per-minute quota), honouring Groq's retry-after header.
        self.client = OpenAI(base_url=base_url, api_key=api_key, max_retries=max_retries)
        self.model = model
        self.fast_model = fast_model
        self.max_tokens = max_tokens  # some free-tier models cap output tokens per minute
        # Reasoning models think before answering; those hidden tokens count in the quota.
        self.reasoning_effort = reasoning_effort

    def complete(self, system: str, user: str) -> str:
        """Strong model, plain text: writes the answer."""
        return self._chat(self.model, system, user, json_mode=False)

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        """Fast model in JSON mode: the reply is guaranteed to parse as a JSON object."""
        reply = self._chat(self.fast_model, system, user, json_mode=True)
        result: dict[str, Any] = json.loads(reply)
        return result

    def _chat(self, model: str, system: str, user: str, *, json_mode: bool) -> str:
        response = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0,
            reasoning_effort=self.reasoning_effort,
            response_format={"type": "json_object"} if json_mode else {"type": "text"},
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content or ""


def build_llm(s: Settings, max_retries: int = 3) -> OpenAICompatibleLLM:
    return OpenAICompatibleLLM(
        s.llm_base_url, _api_key(s), s.llm_model, s.llm_fast_model, max_retries
    )


def build_judge(s: Settings, max_retries: int = 3) -> OpenAICompatibleLLM:
    """The evaluation judge: another model family than the one that writes the answers.

    Groq's free tier caps Qwen at 1,000 output tokens per minute and rejects any request
    reserving more. With reasoning on, Qwen spent ~500 tokens thinking and its JSON got cut
    off; ticking "supported or not" needs no reasoning (~350 tokens).
    """
    return OpenAICompatibleLLM(
        s.llm_base_url,
        _api_key(s),
        s.llm_judge_model,
        s.llm_judge_model,
        max_retries,
        max_tokens=900,
        reasoning_effort="none",
    )


def _api_key(s: Settings) -> str:
    if s.llm_api_key is None or not s.llm_api_key.get_secret_value():
        raise RuntimeError("LLM_API_KEY is not set: add your Groq key to .env (see .env.example).")
    return s.llm_api_key.get_secret_value()
