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

import numpy as np

from rheojax.core.base import BaseModel

LAOS_STATE_ATTRS = ("_laos_mc_cfg", "_gamma_0", "_omega_laos", "_test_mode")


def first_harmonic_moduli(
    t: np.ndarray, sigma: np.ndarray, gamma_0: float, omega: float
) -> tuple[float, float]:
    """(G', G'') of the first harmonic for strain gamma_0 sin(omega t).

    Least-squares projection of sigma onto
    [gamma_0 sin(omega t), gamma_0 cos(omega t), 1], so G' multiplies the
    in-phase and G'' the quadrature component. Valid for any time origin,
    non-integer numbers of periods and non-uniform sampling; the constant
    column absorbs a stress offset.
    """
    t = np.asarray(t, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    A = np.column_stack(
        [gamma_0 * np.sin(omega * t), gamma_0 * np.cos(omega * t), np.ones_like(t)]
    )
    coef, _, rank, _ = np.linalg.lstsq(A, sigma, rcond=None)
    if rank < 3:
        raise ValueError(
            "LAOS record does not resolve the first harmonic (needs at least "
            "three distinct phases of omega*t)."
        )
    return float(coef[0]), float(coef[1])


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
