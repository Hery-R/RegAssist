from collections.abc import Iterator

import pytest

from regassist.config import get_settings


@pytest.fixture(autouse=True)
def _fresh_settings() -> Iterator[None]:
    """Clear the settings cache so each test sees its own env vars."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
