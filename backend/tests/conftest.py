from collections.abc import Iterator

import pytest

from regassist.config import get_settings


@pytest.fixture(autouse=True)
def _fresh_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Clear the settings cache so each test sees its own env vars; never send real traces."""
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "")  # env vars win over the developer's .env
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
