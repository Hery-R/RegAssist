"""Typed configuration read from environment variables or `.env`.

Fields are added phase by phase, only when a feature actually uses them.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=REPO_ROOT / ".env", extra="ignore")

    mistral_api_key: SecretStr | None = None
    mistral_requests_per_second: float = Field(default=1.0, gt=0)  # free tier limit
    embedding_model: str = "mistral-embed"
    reranker_model: str = "BAAI/bge-reranker-v2-m3-int8"

    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = "regassist"

    data_dir: Path = REPO_ROOT / "data"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
