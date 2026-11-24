"""Tests de la configuration : valeurs par défaut et secrets masqués."""

import pytest

from regassist.config import Settings, get_settings


def test_defaults() -> None:
    """Valeurs par défaut, sans fichier .env."""
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.qdrant_url == "http://localhost:6333"
    assert s.qdrant_api_key is None
    assert s.models_dir == s.data_dir / "models"


def test_env_override_and_secret_masking(monkeypatch: pytest.MonkeyPatch) -> None:
    """Une variable d'env remplace la valeur ; le secret n'apparaît pas dans repr()."""
    monkeypatch.setenv("QDRANT_API_KEY", "very-secret")
    s = get_settings()
    assert s.qdrant_api_key is not None
    assert s.qdrant_api_key.get_secret_value() == "very-secret"
    assert "very-secret" not in repr(s)
