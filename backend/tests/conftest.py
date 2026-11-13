from __future__ import annotations

import os
from collections.abc import Iterator

import pytest

from regassist.config import get_settings


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip `@pytest.mark.live` tests unless RUN_LIVE_TESTS=1."""
    if os.getenv("RUN_LIVE_TESTS") == "1":
        return
    skip_live = pytest.mark.skip(reason="live test: set RUN_LIVE_TESTS=1 to run")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)


@pytest.fixture(autouse=True)
def _clear_settings_cache() -> Iterator[None]:
    """Each test gets fresh settings so monkeypatched env vars are honoured."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
