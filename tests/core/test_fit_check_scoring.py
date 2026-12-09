"""Scoring primitives of the fit check (rheojax.core.fit_check).

The prediction handling must be the sampler's own: the first group of tests
builds the NumPyro model with ``build_numpyro_model`` and compares the
likelihood locations of its trace (no MCMC) with ``make_loc_fn``, and both
with expected values computed independently in plain NumPy.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest

from rheojax.core.fit_check import (
    FitCheckUnavailable,
    full_draw_matrix,
    make_loc_fn,
    resolved_site_values,
    score_draws,
)
from rheojax.core.numpyro_model_builder import build_numpyro_model, observation_y
from rheojax.core.parameters import ParameterSet
from rheojax.core.test_modes import TestMode
from rheojax.models import FractionalMaxwellGel, Maxwell, VLBLocal, Zener

# ---------------------------------------------------------------------------
# Parity with the sampler
# ---------------------------------------------------------------------------


def _build_sampler(model, X, mode, *, is_complex):
    """Return (sampler, scale_info) from ``build_numpyro_model``."""
    names = list(model.parameters)
    bounds = {n: model.parameters[n].bounds for n in names}
    scale_info: dict[str, float | None] = {"n_points": int(X.shape[0])}
    if is_complex:
        scale_info.update(n_real=int(X.shape[0]), y_real_scale=1.0, y_imag_scale=1.0)
        scale_info.update(y_real_mean=1.0, y_imag_mean=1.0)
    else:
        scale_info.update(data_scale=1.0, data_mean=1.0)
    sampler = build_numpyro_model(model, names, bounds, mode, is_complex, scale_info)
    return sampler, scale_info


def _sampler_trace(model, X, y, mode, *, is_complex):
    """Return (trace, scale_info) of the sampler's model at the model's values."""
    sampler, scale_info = _build_sampler(model, X, mode, is_complex=is_complex)
    names = list(model.parameters)
    values = {n: jnp.asarray(model.parameters[n].value) for n in names}
    seeded = numpyro.handlers.seed(numpyro.handlers.substitute(sampler, data=values), 0)
    return numpyro.handlers.trace(seeded).get_trace(X, y), scale_info


def _loc_fn(model, X, mode, scale_info, *, is_complex):
    return make_loc_fn(
        model,
        X,
        mode,
        {},
        is_complex_data=is_complex,
        returns_2col=bool(scale_info["model_returns_2col"]),
    )


def _own_loc(model, X, mode, scale_info, *, is_complex):
    loc, nonfinite = _loc_fn(model, X, mode, scale_info, is_complex=is_complex)(
        jnp.asarray(model.parameters.get_values())
    )
    assert not bool(nonfinite)
    return np.asarray(loc)


def test_observation_loc_matches_sampler_trace():
    model = Zener()
    X = jnp.logspace(-1.0, 2.0, 25)
    mode = TestMode.OSCILLATION
    pred = np.asarray(
        model.model_function(X, jnp.asarray(model.parameters.get_values()), mode)
    )
    y = np.concatenate([pred.real, pred.imag])

    trace, scale_info = _sampler_trace(model, X, jnp.asarray(y), mode, is_complex=True)
    loc = _own_loc(model, X, mode, scale_info, is_complex=True)

    np.testing.assert_allclose(loc, pred, rtol=1e-12)
    np.testing.assert_allclose(trace["obs_real"]["fn"].loc, pred.real, rtol=1e-12)
    np.testing.assert_allclose(trace["obs_imag"]["fn"].loc, pred.imag, rtol=1e-12)
    # Observed values: the stacked vector split at n_real, computed with NumPy.
    np.testing.assert_array_equal(trace["obs_real"]["value"], y[:25])
    np.testing.assert_array_equal(trace["obs_imag"]["value"], y[25:])
    y_real, y_imag = observation_y(
        jnp.asarray(y), model_returns_2col=False, is_complex_data=True, n_real=25
    )
    np.testing.assert_array_equal(y_real, y[:25])
    np.testing.assert_array_equal(y_imag, y[25:])


def test_observation_loc_matches_sampler_trace_two_column_complex():
    model = VLBLocal()
    X = jnp.logspace(-1.0, 2.0, 25)
    mode = TestMode.OSCILLATION
    raw = np.asarray(
        model.model_function(X, jnp.asarray(model.parameters.get_values()), mode)
    )
    assert raw.shape == (25, 2)
    expected = raw[:, 0] + 1j * raw[:, 1]
    y = jnp.asarray(np.concatenate([raw[:, 0], raw[:, 1]]))

    trace, scale_info = _sampler_trace(model, X, y, mode, is_complex=True)
    assert scale_info["model_returns_2col"] == 1
    loc = _own_loc(model, X, mode, scale_info, is_complex=True)

    np.testing.assert_allclose(loc, expected, rtol=1e-12)
    np.testing.assert_allclose(trace["obs_real"]["fn"].loc, expected.real, rtol=1e-12)
    np.testing.assert_allclose(trace["obs_imag"]["fn"].loc, expected.imag, rtol=1e-12)
    np.testing.assert_array_equal(trace["obs_real"]["value"], raw[:, 0])
    np.testing.assert_array_equal(trace["obs_imag"]["value"], raw[:, 1])


def test_observation_loc_matches_sampler_trace_two_column_magnitude():
    model = VLBLocal()
    X = jnp.logspace(-1.0, 2.0, 25)
    mode = TestMode.OSCILLATION
    raw = np.asarray(
        model.model_function(X, jnp.asarray(model.parameters.get_values()), mode)
    )
    expected = np.sqrt(raw[:, 0] ** 2 + raw[:, 1] ** 2 + 1e-30)

    trace, scale_info = _sampler_trace(
        model, X, jnp.asarray(raw), mode, is_complex=False
    )
    loc = _own_loc(model, X, mode, scale_info, is_complex=False)
    y_obs, y_imag = observation_y(
        jnp.asarray(raw), model_returns_2col=True, is_complex_data=False, n_real=0
    )

    assert y_imag is None
    np.testing.assert_allclose(loc, expected, rtol=1e-12)
    np.testing.assert_allclose(trace["obs"]["fn"].loc, expected, rtol=1e-12)
    np.testing.assert_allclose(trace["obs"]["value"], expected, rtol=1e-12)
    np.testing.assert_allclose(y_obs, expected, rtol=1e-12)


def _log_space_case():
    """Maxwell relaxation whose late predictions underflow below the 1e-30 floor."""
    model = Maxwell()
    model._bayes_likelihood_space = "log"
    t = jnp.logspace(-3.0, 1.0, 25)
    mode = TestMode.RELAXATION
    pred = np.asarray(
        model.model_function(t, jnp.asarray(model.parameters.get_values()), mode)
    )
    assert pred.min() < 1e-30  # exercises the floor
    y = 1e5 * np.exp(-np.asarray(t) / 0.5) + 1e-3  # positive data
    return model, t, mode, pred, y


def test_observation_loc_matches_sampler_trace_log_space():
    model, t, mode, pred, y = _log_space_case()
    trace, scale_info = _sampler_trace(model, t, jnp.asarray(y), mode, is_complex=False)
    loc = _own_loc(model, t, mode, scale_info, is_complex=False)

    np.testing.assert_allclose(loc, pred, rtol=1e-12)
    expected_log_loc = np.log(np.maximum(pred, 1e-30))
    np.testing.assert_allclose(trace["obs"]["fn"].loc, expected_log_loc, rtol=1e-12)
    np.testing.assert_allclose(trace["obs"]["value"], y, rtol=1e-12)


def test_log_space_scores_match_sampler_trace():
    model, t, mode, _, y = _log_space_case()
    trace, scale_info = _sampler_trace(model, t, jnp.asarray(y), mode, is_complex=False)
    loc_fn = _loc_fn(model, t, mode, scale_info, is_complex=False)

    scores = score_draws(
        loc_fn,
        y,
        np.asarray(model.parameters.get_values())[None, :],
        complex_data=False,
        log_space=True,
    )

    trace_loc = np.asarray(trace["obs"]["fn"].loc)
    expected = np.sqrt(
        np.mean((trace_loc - np.log(np.asarray(trace["obs"]["value"]))) ** 2)
    )
    np.testing.assert_allclose(scores.err[0, 0], expected, rtol=1e-12)


def test_complex_data_real_prediction_error_precedes_missing_n_real():
    model = Maxwell()
    t = jnp.logspace(-3.0, 1.0, 10)
    names = list(model.parameters)
    sampler = build_numpyro_model(
        model,
        names,
        {n: model.parameters[n].bounds for n in names},
        TestMode.RELAXATION,
        True,
        {"n_points": 10},  # no n_real on purpose
    )
    seeded = numpyro.handlers.seed(sampler, 0)
    with pytest.raises(ValueError, match="Observations are complex"):
        numpyro.handlers.trace(seeded).get_trace(t, jnp.ones(20))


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


class _NanModel:
    """Prediction p*X with a NaN (p > 5) or an Inf (p < 1) in the first points."""

    def __init__(self):
        self.parameters = ParameterSet()
        self.parameters.add("a", value=3.0, bounds=(0.0, 10.0))

    def model_function(self, X, params, test_mode=None, **kwargs):
        out = params[0] * X
        out = out.at[0].set(jnp.where(params[0] > 5.0, jnp.nan, out[0]))
        return out.at[1].set(jnp.where(params[0] < 1.0, jnp.inf, out[1]))


def test_nonfinite_raw_prediction_is_flagged_and_sanitised():
    model = _NanModel()
    X = jnp.arange(1.0, 5.0)
    loc_fn = make_loc_fn(
        model, X, TestMode.RELAXATION, {}, is_complex_data=False, returns_2col=False
    )

    loc, flag = loc_fn(jnp.asarray([7.0]))
    np.testing.assert_array_equal(loc, [0.0, 14.0, 21.0, 28.0])
    assert bool(flag)
    loc, flag = loc_fn(jnp.asarray([0.5]))
    np.testing.assert_array_equal(loc, [0.5, 0.0, 1.5, 2.0])
    assert bool(flag)

    y = np.array([2.0, 4.0, 6.0, 8.0])
    scores = score_draws(
        loc_fn,
        y,
        np.array([[0.5], [3.0], [7.0]]),
        complex_data=False,
        log_space=False,
    )
    np.testing.assert_array_equal(scores.nonfinite, [True, False, True])
    assert np.all(np.isfinite(scores.err))
    expected_first = np.sqrt(np.mean((np.array([0.5, 0.0, 1.5, 2.0]) - y) ** 2))
    np.testing.assert_allclose(scores.err[0, 0], expected_first, rtol=1e-12)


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


def test_score_draws_rejects_shape_mismatch_instead_of_broadcasting():
    def loc_fn(p):
        return jnp.ones(2) * p[0], jnp.asarray(False)

    with pytest.raises(ValueError, match=r"\(2,\).*\(2, 2\)"):
        score_draws(
            loc_fn,
            np.ones((2, 2)),
            np.ones((3, 1)),
            complex_data=False,
            log_space=False,
        )


def test_score_draws_float32_y_equals_float64_y():
    y64 = np.array([1.0, 2.0, 4.0, 0.5])

    def loc_fn(p):
        return jnp.ones(4) * p[0], jnp.asarray(False)

    draws = np.array([[1.5], [2.5]])
    for log_space in (False, True):
        a = score_draws(loc_fn, y64, draws, complex_data=False, log_space=log_space)
        b = score_draws(
            loc_fn,
            y64.astype(np.float32),
            draws,
            complex_data=False,
            log_space=log_space,
        )
        np.testing.assert_array_equal(a.err, b.err)


def test_score_draws_rejects_complex_log_space():
    def loc_fn(p):
        return jnp.ones(2) * (1 + 1j), jnp.asarray(False)

    with pytest.raises(ValueError, match="log_space"):
        score_draws(
            loc_fn, np.ones(4), np.ones((2, 1)), complex_data=True, log_space=True
        )


@pytest.mark.parametrize("chunk", [0, -3])
def test_score_draws_rejects_non_positive_chunk(chunk):
    def loc_fn(p):
        return jnp.ones(2) * p[0], jnp.asarray(False)

    with pytest.raises(ValueError, match="chunk"):
        score_draws(
            loc_fn,
            np.ones(2),
            np.ones((3, 1)),
            complex_data=False,
            log_space=False,
            chunk=chunk,
        )


# ---------------------------------------------------------------------------
# full_draw_matrix
# ---------------------------------------------------------------------------


def _maxwell_sites(model):
    """Build the sampler for ``model`` and return (resolved, posterior-with-eta-only)."""
    t = jnp.logspace(-3.0, 1.0, 8)
    sampler, _ = _build_sampler(model, t, TestMode.RELAXATION, is_complex=False)
    return resolved_site_values(sampler, t, list(model.parameters)), {
        "eta": np.array([1.0, 2.0, 3.0])
    }


def test_full_draw_matrix_fills_fixed_parameters():
    model = Maxwell()
    model.parameters.fix("G0", 7.0)
    resolved, posterior = _maxwell_sites(model)

    assert resolved == {"G0": 7.0}
    matrix = full_draw_matrix(model, posterior, resolved)

    assert matrix.shape == (3, 2)
    assert list(model.parameters) == ["G0", "eta"]
    np.testing.assert_array_equal(matrix[:, 0], 7.0)
    np.testing.assert_array_equal(matrix[:, 1], posterior["eta"])
    with pytest.raises(FitCheckUnavailable, match="G0"):
        full_draw_matrix(model, posterior)


def _pinned_maxwell():
    model = Maxwell()
    model.parameters["G0"].value = 5.0
    model.parameters["G0"].bounds = (5.0, 5.0)
    return model


def test_full_draw_matrix_uses_the_sampler_traced_pinned_value():
    model = _pinned_maxwell()
    resolved, posterior = _maxwell_sites(model)
    assert resolved["G0"] == 5.0

    # Editing the model after the sampler was built must not change the fill.
    model.parameters["G0"].prior = {"type": "normal", "loc": 5.0, "scale": 1.0}
    model.parameters["G0"].bounds = (1.0, 100.0)
    matrix = full_draw_matrix(model, posterior, resolved)
    np.testing.assert_array_equal(matrix[:, 0], 5.0)
    np.testing.assert_array_equal(matrix[:, 1], posterior["eta"])


def test_full_draw_matrix_rejects_a_parameter_the_sampler_draws_from_a_prior():
    model = _pinned_maxwell()
    model.parameters["G0"].prior = {"type": "normal", "loc": 5.0, "scale": 1.0}
    resolved, posterior = _maxwell_sites(model)

    assert "G0" not in resolved  # sampled from the prior despite equal bounds
    with pytest.raises(FitCheckUnavailable, match="G0"):
        full_draw_matrix(model, posterior, resolved)


def test_full_draw_matrix_rejects_a_near_pinned_fractional_order():
    model = FractionalMaxwellGel()
    model.parameters["alpha"].value = 0.5
    model.parameters["alpha"].bounds = (0.5, 0.5 + 1e-11)
    X = jnp.logspace(-1.0, 2.0, 8)
    sampler, _ = _build_sampler(model, X, TestMode.OSCILLATION, is_complex=True)
    resolved = resolved_site_values(sampler, X, list(model.parameters))

    assert "alpha" not in resolved  # the builder samples alpha from a Beta
    posterior = {
        "c_alpha": np.array([1.0, 2.0]),
        "eta": np.array([1.0, 2.0]),
    }
    with pytest.raises(FitCheckUnavailable, match="alpha"):
        full_draw_matrix(model, posterior, resolved)


def test_resolved_site_values_handles_improper_priors():
    model = Maxwell()
    model.parameters["eta"].bounds = (0.0, None)  # ImproperUniform, not samplable
    resolved, _ = _maxwell_sites(model)
    assert "eta" not in resolved
