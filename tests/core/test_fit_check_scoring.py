"""Scoring primitives of the fit check (rheojax.core.fit_check).

The prediction handling must be the sampler's own: the first group of tests
builds the NumPyro model with ``build_numpyro_model`` and compares the
likelihood locations of its trace (no MCMC) with ``make_loc_fn``.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import numpyro
import pytest

from rheojax.core.fit_check import (
    FitCheckUnavailable,
    full_draw_matrix,
    make_loc_fn,
    score_draws,
)
from rheojax.core.numpyro_model_builder import build_numpyro_model, observation_y
from rheojax.core.test_modes import TestMode
from rheojax.models import Maxwell, VLBLocal, Zener

# ---------------------------------------------------------------------------
# Parity with the sampler
# ---------------------------------------------------------------------------


def _sampler_trace(model, X, y, mode, *, is_complex, protocol=None):
    """Return (trace, scale_info) of the sampler's model at the model's values."""
    names = list(model.parameters)
    bounds = {n: model.parameters[n].bounds for n in names}
    scale_info: dict[str, float | None] = {"n_points": int(X.shape[0])}
    if is_complex:
        scale_info.update(n_real=int(X.shape[0]), y_real_scale=1.0, y_imag_scale=1.0)
        scale_info.update(y_real_mean=1.0, y_imag_mean=1.0)
    else:
        scale_info.update(data_scale=1.0, data_mean=1.0)
    sampler = build_numpyro_model(
        model, names, bounds, mode, is_complex, scale_info, **(protocol or {})
    )
    values = {n: jnp.asarray(model.parameters[n].value) for n in names}
    seeded = numpyro.handlers.seed(numpyro.handlers.substitute(sampler, data=values), 0)
    trace = numpyro.handlers.trace(seeded).get_trace(X, y)
    return trace, scale_info


def _own_loc(model, X, mode, scale_info, *, is_complex, protocol=None):
    loc_fn = make_loc_fn(
        model,
        X,
        mode,
        protocol or {},
        is_complex_data=is_complex,
        returns_2col=bool(scale_info["model_returns_2col"]),
    )
    loc, nonfinite = loc_fn(jnp.asarray(model.parameters.get_values()))
    assert not bool(nonfinite)
    return loc


def test_observation_loc_matches_sampler_trace_complex():
    model = Zener()
    X = jnp.logspace(-1.0, 2.0, 25)
    mode = TestMode.OSCILLATION
    pred = model.model_function(X, jnp.asarray(model.parameters.get_values()), mode)
    y = jnp.concatenate([jnp.real(pred), jnp.imag(pred)])

    trace, scale_info = _sampler_trace(model, X, y, mode, is_complex=True)
    loc = _own_loc(model, X, mode, scale_info, is_complex=True)

    np.testing.assert_allclose(trace["obs_real"]["fn"].loc, jnp.real(loc), rtol=1e-12)
    np.testing.assert_allclose(trace["obs_imag"]["fn"].loc, jnp.imag(loc), rtol=1e-12)
    y_real, y_imag = observation_y(
        y, model_returns_2col=False, is_complex_data=True, n_real=X.shape[0]
    )
    np.testing.assert_allclose(trace["obs_real"]["value"], y_real, rtol=1e-12)
    np.testing.assert_allclose(trace["obs_imag"]["value"], y_imag, rtol=1e-12)


def test_observation_loc_matches_sampler_trace_two_column_complex():
    model = VLBLocal()
    X = jnp.logspace(-1.0, 2.0, 25)
    mode = TestMode.OSCILLATION
    raw = model.model_function(X, jnp.asarray(model.parameters.get_values()), mode)
    assert raw.shape == (25, 2)
    y = jnp.concatenate([raw[:, 0], raw[:, 1]])

    trace, scale_info = _sampler_trace(model, X, y, mode, is_complex=True)
    assert scale_info["model_returns_2col"] == 1
    loc = _own_loc(model, X, mode, scale_info, is_complex=True)

    np.testing.assert_allclose(trace["obs_real"]["fn"].loc, jnp.real(loc), rtol=1e-12)
    np.testing.assert_allclose(trace["obs_imag"]["fn"].loc, jnp.imag(loc), rtol=1e-12)


def test_observation_loc_matches_sampler_trace_two_column_magnitude():
    model = VLBLocal()
    X = jnp.logspace(-1.0, 2.0, 25)
    mode = TestMode.OSCILLATION
    raw = model.model_function(X, jnp.asarray(model.parameters.get_values()), mode)

    trace, scale_info = _sampler_trace(model, X, raw, mode, is_complex=False)
    loc = _own_loc(model, X, mode, scale_info, is_complex=False)
    y_obs, y_imag = observation_y(
        raw, model_returns_2col=True, is_complex_data=False, n_real=0
    )

    assert y_imag is None
    np.testing.assert_allclose(trace["obs"]["fn"].loc, loc, rtol=1e-12)
    np.testing.assert_allclose(trace["obs"]["value"], y_obs, rtol=1e-12)


def test_observation_loc_matches_sampler_trace_log_space():
    model = Maxwell()
    model._bayes_likelihood_space = "log"
    t = jnp.logspace(-3.0, 1.0, 25)
    mode = TestMode.RELAXATION
    y = model.model_function(t, jnp.asarray(model.parameters.get_values()), mode)

    trace, scale_info = _sampler_trace(model, t, y, mode, is_complex=False)
    loc = _own_loc(model, t, mode, scale_info, is_complex=False)

    np.testing.assert_allclose(
        trace["obs"]["fn"].loc, jnp.log(jnp.maximum(loc, 1e-30)), rtol=1e-12
    )


# ---------------------------------------------------------------------------
# score_draws
# ---------------------------------------------------------------------------


def test_nonfinite_counted_from_raw_predictions():
    n_draws = 40
    draws = np.tile([[0.0], [1.0]], (n_draws // 2, 1))

    def loc_fn(p):
        return jnp.ones(5) * p[0], p[0] > 0.5

    scores = score_draws(loc_fn, np.ones(5), draws, complex_data=False, log_space=False)
    assert scores.nonfinite.sum() == n_draws // 2
    assert scores.nonfinite.shape == (n_draws,)


def test_scores_cover_every_draw_in_chunks():
    rng = np.random.default_rng(0)
    draws = rng.uniform(0.5, 3.0, size=(1000, 1))

    def loc_fn(p):
        return jnp.ones(4) * p[0], jnp.asarray(False)

    scores = score_draws(
        loc_fn, np.full(4, 2.0), draws, complex_data=False, log_space=False, chunk=64
    )
    assert scores.err.shape == (1000, 1)
    assert scores.parts == ("real",)
    np.testing.assert_allclose(scores.err[:, 0], np.abs(draws[:, 0] - 2.0), rtol=1e-12)


def test_score_parts_complex_and_log():
    draws = np.array([[1.0], [3.0]])

    def complex_loc(p):
        return (p[0] + 2j * p[0]) * jnp.ones(3), jnp.asarray(False)

    y = np.concatenate([np.full(3, 2.0), np.full(3, 2.0)])
    scores = score_draws(complex_loc, y, draws, complex_data=True, log_space=False)
    assert scores.parts == ("real", "imag")
    np.testing.assert_allclose(scores.err, [[1.0, 0.0], [1.0, 4.0]], atol=1e-12)

    def real_loc(p):
        return jnp.full(3, p[0]), jnp.asarray(False)

    scores = score_draws(
        real_loc, np.full(3, 2.0), draws, complex_data=False, log_space=True
    )
    assert scores.parts == ("log",)
    np.testing.assert_allclose(
        scores.err[:, 0], np.abs(np.log(draws[:, 0]) - np.log(2.0)), rtol=1e-12
    )


# ---------------------------------------------------------------------------
# full_draw_matrix
# ---------------------------------------------------------------------------


def test_full_draw_matrix_fills_fixed_parameters():
    model = Maxwell()
    model.parameters.fix("G0", 7.0)
    eta = np.array([1.0, 2.0, 3.0])

    matrix = full_draw_matrix(model, {"eta": eta})

    assert matrix.shape == (3, 2)
    assert list(model.parameters) == ["G0", "eta"]
    np.testing.assert_array_equal(matrix[:, 0], 7.0)
    np.testing.assert_array_equal(matrix[:, 1], eta)


def test_full_draw_matrix_fills_equal_bounds_and_rejects_unknown():
    model = Maxwell()
    model.parameters["G0"].value = 5.0
    model.parameters["G0"].bounds = (5.0, 5.0)
    matrix = full_draw_matrix(model, {"eta": np.array([1.0, 2.0])})
    np.testing.assert_array_equal(matrix[:, 0], 5.0)

    with pytest.raises(FitCheckUnavailable):
        full_draw_matrix(Maxwell(), {"eta": np.array([1.0, 2.0])})
