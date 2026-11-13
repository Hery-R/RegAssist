from __future__ import annotations

from pathlib import Path

import pytest

from regassist.config import EmbeddingProvider, Settings, get_settings


def test_defaults_without_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.qdrant_url == "http://localhost:6333"
    assert s.embedding_provider is EmbeddingProvider.MISTRAL
    assert s.mistral_api_key is None
    assert s.langfuse_enabled is False


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MISTRAL_API_KEY", "sk-test")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "bge-m3")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
    s = get_settings()
    assert s.mistral_api_key is not None
    assert s.mistral_api_key.get_secret_value() == "sk-test"
    assert s.embedding_provider is EmbeddingProvider.BGE_M3
    assert s.langfuse_enabled is True


def test_secret_not_leaked_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MISTRAL_API_KEY", "sk-very-secret")
    assert "sk-very-secret" not in repr(get_settings())


def test_derived_paths(tmp_path: Path) -> None:
    s = Settings(_env_file=None, data_dir=tmp_path)  # type: ignore[call-arg]
    assert s.raw_dir == tmp_path / "raw"
    assert s.processed_dir == tmp_path / "processed"


def test_invalid_rate_limit_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_REQUESTS_PER_SECOND", "0")
    with pytest.raises(ValueError, match="greater than 0"):
        get_settings()
