"""Lazy ``rheojax.models`` access must work before anything imported the submodule."""

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "statement",
    ["from rheojax import models", "import rheojax; rheojax.models"],
)
def test_lazy_models_in_fresh_interpreter(statement):
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", statement], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr[-2000:]
