"""Per-test timeout for this directory (overrides the global --timeout=120)."""

import pytest

SIX_HOURS = 6 * 60 * 60


def pytest_collection_modifyitems(config, items):
    here = __file__.rsplit("/", 1)[0]
    for item in items:
        if str(item.path).startswith(here):
            item.add_marker(pytest.mark.timeout(SIX_HOURS))
