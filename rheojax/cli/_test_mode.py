"""Validation of ``--test-mode`` values shared by CLI subcommands.

Kept dependency-free at import time (the enum is imported lazily) so parser
construction stays cheap.
"""

from __future__ import annotations

import argparse


def valid_test_modes() -> list[str]:
    """Selectable test-mode names (core ``TestModeEnum`` minus ``unknown``)."""
    from rheojax.core.test_modes import TestModeEnum  # noqa: PLC0415

    return [m.value for m in TestModeEnum if m is not TestModeEnum.UNKNOWN]


def parse_test_mode(value: str) -> str:
    """argparse ``type=`` for ``--test-mode``: reject unknown names loudly.

    A typo such as ``creeep`` would otherwise be silently fitted as relaxation.
    """
    modes = valid_test_modes()
    normalized = str(value).strip().lower()
    if normalized not in modes:
        raise argparse.ArgumentTypeError(
            f"invalid test mode {value!r} (choose from: {', '.join(modes)})"
        )
    return normalized
