import pytest

from regassist.config import Settings, get_settings


def test_defaults() -> None:
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.qdrant_url == "http://localhost:6333"
    assert s.mistral_api_key is None


def test_env_override_and_secret_masking(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MISTRAL_API_KEY", "sk-very-secret")
    s = get_settings()
    assert s.mistral_api_key is not None
    assert s.mistral_api_key.get_secret_value() == "sk-very-secret"
    assert "sk-very-secret" not in repr(s)
