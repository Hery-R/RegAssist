"""Typed configuration read from environment variables or `.env`.

Fields are added phase by phase, only when a feature actually uses them.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=REPO_ROOT / ".env", extra="ignore")

    # Local models (fastembed, ONNX): no API key needed for retrieval.
    embedding_model: str = "google/embeddinggemma-300m"
    reranker_model: str = "jinaai/jina-reranker-v2-base-multilingual"

    # Any OpenAI-compatible chat API; defaults to NVIDIA NIM's free developer tier.
    llm_base_url: str = "https://integrate.api.nvidia.com/v1"
    llm_api_key: SecretStr | None = None
    llm_model: str = "nvidia/nemotron-3-ultra-550b-a55b"  # writes the answer
    llm_fast_model: str = "nvidia/nemotron-3.5-lightning-30b-a3b"  # routing and checks
    llm_judge_model: str = "minimaxai/minimax-m3.1-flash"  # evaluation judge, another model family

    # Tracing is on only when both keys are set (EU cloud region by default).
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_base_url: str = "https://cloud.langfuse.com"

    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = "regassist"

    data_dir: Path = REPO_ROOT / "data"

    @property
    def models_dir(self) -> Path:
        """Where downloaded model weights are cached (git-ignored with the rest of data/)."""
        return self.data_dir / "models"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
