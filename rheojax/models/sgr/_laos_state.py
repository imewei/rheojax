"""Protocol/solver state of an SGR LAOS fit, shared by SGRConventional/SGRGeneric.

A fit stores the LAOS protocol (``_gamma_0``, ``_omega_laos``, ``_test_mode``)
and the Monte Carlo solver settings (``_laos_mc_cfg``) that predict() must reuse
to reproduce the fitted curve. Per-call overrides and failed fits must not
change them, so callers snapshot and restore them around the call.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

LAOS_STATE_ATTRS = ("_laos_mc_cfg", "_gamma_0", "_omega_laos", "_test_mode")


def snapshot_laos_state(model: Any) -> dict[str, Any]:
    # getattr default: pickles from before _laos_mc_cfg existed lack it.
    return {k: getattr(model, k, None) for k in LAOS_STATE_ATTRS}


def restore_laos_state(model: Any, saved: dict[str, Any]) -> None:
    for k, v in saved.items():
        setattr(model, k, v)


@contextmanager
def scoped_laos_state(model: Any) -> Iterator[None]:
    """Restore the LAOS fit state on exit, whatever happens inside."""
    saved = snapshot_laos_state(model)
    try:
        yield
    finally:
        restore_laos_state(model, saved)
