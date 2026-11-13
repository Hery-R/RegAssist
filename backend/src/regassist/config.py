"""Centralised, typed configuration loaded from environment variables / `.env`.

Every runtime knob lives here so that the API, the CLI, the MCP server and the
evaluation scripts share exactly the same settings.
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]


class EmbeddingProvider(StrEnum):
    MISTRAL = "mistral"
    BGE_M3 = "bge-m3"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(REPO_ROOT / ".env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM (Mistral) -------------------------------------------------------
    mistral_api_key: SecretStr | None = None
    llm_model_fast: str = "mistral-small-latest"
    llm_model_strong: str = "mistral-large-latest"
    llm_requests_per_second: float = Field(default=1.0, gt=0)

    # --- Embeddings / reranker ----------------------------------------------
    embedding_provider: EmbeddingProvider = EmbeddingProvider.MISTRAL
    reranker_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

    # --- Vector store (Qdrant) ----------------------------------------------
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = "regassist"

    # --- Observability (Langfuse) -------------------------------------------
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str = "https://cloud.langfuse.com"

    # --- Paths --------------------------------------------------------------
    data_dir: Path = REPO_ROOT / "data"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton (cached)."""
    return Settings()
