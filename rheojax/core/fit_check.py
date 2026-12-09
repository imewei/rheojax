"""Scoring of posterior draws against the data (building blocks of the fit check).

The prediction handling is the sampler's own (``observation_loc`` from
``rheojax.core.numpyro_model_builder``), so a draw is scored on exactly the
quantity the likelihood compares with the data. Every draw is scored; draws
are processed in chunks to bound memory, never subsampled.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from rheojax.core.jax_config import safe_import_jax
from rheojax.core.numpyro_model_builder import (
    observation_loc,
    observation_log_loc,
)

jax, jnp = safe_import_jax()

PARTS = ("real", "imag", "log")


class FitCheckUnavailable(RuntimeError):
    """The fit check cannot be computed for this model, data or posterior."""


@dataclass(frozen=True)
class DrawScores:
    """Per-draw RMS error against the data."""

    err: np.ndarray  # (n_draws, n_parts) RMS error per part
    parts: tuple[str, ...]
    nonfinite: np.ndarray  # (n_draws,) bool, raw prediction had a non-finite value


def make_loc_fn(
    model,
    X_jax,
    test_mode,
    protocol_kwargs: dict,
    *,
    is_complex_data: bool,
    returns_2col: bool,
) -> Callable[[jax.Array], tuple[jax.Array, jax.Array]]:
    """Return ``params -> (loc, any_nonfinite)`` with the sampler's handling.

    ``params`` is a full parameter vector in ``list(model.parameters)`` order.
    Non-finite values are flagged on the raw prediction, then zeroed as the
    sampler does before the likelihood location is formed.
    """

    def loc_fn(params):
        raw = model.model_function(X_jax, params, test_mode, **protocol_kwargs)
        finite = jnp.isfinite(raw)
        loc = observation_loc(
            jnp.where(finite, raw, 0.0),
            model_returns_2col=returns_2col,
            is_complex_data=is_complex_data,
        )
        return loc, ~finite.all()

    return loc_fn


def score_draws(
    loc_fn: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
    y: np.ndarray,
    draws: np.ndarray,
    *,
    complex_data: bool,
    log_space: bool,
    chunk: int = 64,
) -> DrawScores:
    """RMS error of every draw's prediction against ``y``.

    ``draws`` is ``(n_draws, n_params)``. Complex data (``y`` stacked as real
    then imaginary, or a complex array) gives parts ``("real", "imag")``;
    otherwise ``("log",)`` for log space (RMS of differences of logarithms,
    prediction floored at ``1e-30``) or ``("real",)``.

    ``y`` must be the observation as the sampler prepared it (what
    ``observation_y`` returns, or the stacked complex vector of the public
    ``fit_bayesian`` path), not raw data: a prediction whose shape differs
    from its target raises ``ValueError`` instead of broadcasting.
    """
    if isinstance(chunk, bool) or not isinstance(chunk, (int, np.integer)) or chunk < 1:
        raise ValueError(f"chunk must be a positive int, got {chunk!r}")
    if complex_data and log_space:
        raise ValueError("log_space is not defined for complex data")
    y = np.asarray(y)
    y = y.astype(np.complex128 if np.iscomplexobj(y) else np.float64)
    draws = np.asarray(draws, dtype=np.float64)
    if draws.ndim != 2 or draws.shape[0] == 0:
        raise ValueError(f"draws must be a non-empty 2-D array, got {draws.shape}")

    if complex_data:
        if np.iscomplexobj(y):
            targets = (y.real, y.imag)
        else:
            half, rest = divmod(y.shape[0], 2)
            if rest:
                raise ValueError("stacked complex y must have even length")
            targets = (y[:half], y[half:])
        parts: tuple[str, ...] = ("real", "imag")
    elif log_space:
        if not np.all(y > 0):
            raise ValueError("log-space scoring needs strictly positive y")
        targets, parts = (np.log(y),), ("log",)
    else:
        targets, parts = (y,), ("real",)
    targets_j = tuple(jnp.asarray(t, dtype=jnp.float64) for t in targets)

    def score_one(params):
        loc, nonfinite = loc_fn(params)
        if complex_data:
            comps = (jnp.real(loc), jnp.imag(loc))
        elif log_space:
            comps = (observation_log_loc(loc),)
        else:
            comps = (loc,)
        for c, t in zip(comps, targets_j, strict=True):
            if c.shape != t.shape:
                raise ValueError(
                    f"prediction shape {c.shape} does not match observation "
                    f"shape {t.shape}"
                )
        err = jnp.stack(
            [
                jnp.sqrt(jnp.mean((c - t) ** 2))
                for c, t in zip(comps, targets_j, strict=True)
            ]
        )
        return err, nonfinite

    score_chunk = jax.jit(jax.vmap(score_one))
    errs, flags = [], []
    for start in range(0, draws.shape[0], chunk):
        err, nonfinite = score_chunk(jnp.asarray(draws[start : start + chunk]))
        errs.append(np.asarray(err))
        flags.append(np.asarray(nonfinite, dtype=bool))
    return DrawScores(np.concatenate(errs), parts, np.concatenate(flags))


def resolved_site_values(
    numpyro_model, X, names: Sequence[str], *, seed: int = 0
) -> dict[str, float]:
    """Values of the sites the sampler holds constant, read from its own closure.

    ``numpyro_model`` is the function returned by ``build_numpyro_model`` and
    ``X`` its independent variable; ``names`` are the parameter names (the
    ``param_names`` it was built with). The model is traced once (no MCMC, no
    observations) with sampled sites initialised by ``init_to_uniform``, which
    also works for improper priors; every parameter in ``names`` that the
    sampler records as a deterministic site (fixed parameters and parameters
    pinned by equal bounds) is returned. Other deterministic sites, such as
    ``num_nonfinite``, depend on the draw and are not constants. A parameter
    drawn from a prior, including one with equal bounds, is not.
    """
    import numpyro
    from numpyro.infer import init_to_uniform

    seeded = numpyro.handlers.seed(numpyro_model, seed)
    substituted = numpyro.handlers.substitute(seeded, substitute_fn=init_to_uniform)
    trace = numpyro.handlers.trace(substituted).get_trace(X)
    return {
        name: float(site["value"])
        for name, site in trace.items()
        if name in names
        and site["type"] == "deterministic"
        and np.ndim(site["value"]) == 0
    }


def full_draw_matrix(
    model,
    posterior_samples: dict[str, np.ndarray],
    resolved: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Posterior draws as ``(n_draws, n_params)`` in ``list(model.parameters)`` order.

    A name absent from ``posterior_samples`` is filled from ``resolved`` (see
    ``resolved_site_values``: the sampler's own constant sites); a name found
    in neither raises ``FitCheckUnavailable``. MCMC ``get_samples()`` already
    contains the deterministic sites, so ``resolved`` only matters for
    posteriors that were filtered by hand.
    """
    resolved = {} if resolved is None else resolved
    names = list(model.parameters)
    sampled = {
        n: np.asarray(posterior_samples[n], dtype=np.float64).reshape(-1)
        for n in names
        if n in posterior_samples
    }
    if not sampled:
        raise FitCheckUnavailable("posterior has no draws of the model parameters")
    n_draws = next(iter(sampled.values())).shape[0]

    columns = []
    for name in names:
        if name in sampled:
            columns.append(sampled[name])
        elif name in resolved:
            columns.append(np.full(n_draws, float(resolved[name])))
        else:
            raise FitCheckUnavailable(
                f"parameter {name!r} is in neither the posterior samples nor the "
                "sampler's constant sites"
            )
    return np.column_stack(columns)
