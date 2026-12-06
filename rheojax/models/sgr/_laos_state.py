"""Protocol/solver state of an SGR LAOS fit, shared by SGRConventional/SGRGeneric.

A fit stores the LAOS protocol (``_gamma_0``, ``_omega_laos``, ``_test_mode``)
and the Monte Carlo solver settings (``_laos_mc_cfg``) that predict() must reuse
to reproduce the fitted curve. Per-call overrides and failed fits must not
change them, so callers snapshot and restore them around the call.
"""

from __future__ import annotations

import copy
import functools
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from rheojax.core.base import BaseModel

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


def _snapshot_model(model: Any) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    # Shallow copy per attribute (containers copied one level) + every Parameter's
    # slots: parameters are mutated in place by the orchestrator's auto-init and
    # by the fit routines, so the dict alone would alias them.
    attrs = {
        k: copy.copy(v) if isinstance(v, (dict, list)) else v
        for k, v in model.__dict__.items()
    }
    params = {
        name: {s: getattr(p, s) for s in p.__slots__ if hasattr(p, s)}
        for name, p in model.parameters._parameters.items()
    }
    return attrs, params


def _restore_model(model: Any, snap: tuple) -> None:
    attrs, params = snap
    for k in set(model.__dict__) - set(attrs):
        del model.__dict__[k]
    model.__dict__.update(attrs)
    # In place, so external references to Parameter objects stay valid.
    for name, slots in params.items():
        p = model.parameters._parameters[name]
        for s, v in slots.items():
            setattr(p, s, v)


class TransactionalFitMixin:
    """A failed ``fit`` (exception or structured error result) leaves the model untouched.

    A completed optimisation that reports ``success=False`` keeps its best
    iterate, as before.

    ``FitOrchestrator`` assigns X_data/y_data, auto-initialised parameter values
    and flags before ``_fit`` runs, so only the public boundary can undo them.
    ``fit_bayesian`` already restores its own state on failure.
    """

    @functools.wraps(BaseModel.fit)
    def fit(self, *args: Any, **kwargs: Any) -> Any:
        snap = _snapshot_model(self)
        try:
            out = super().fit(*args, **kwargs)  # type: ignore[misc]
        except BaseException:
            _restore_model(self, snap)
            raise
        meta = getattr(out, "metadata", None)
        if isinstance(meta, dict) and meta.get("error_type"):
            _restore_model(self, snap)
        return out
