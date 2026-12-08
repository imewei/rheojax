"""Holding parameters fixed during NLSQ and Bayesian fitting."""

import numpy as np
import pytest

from rheojax.core.jax_config import safe_import_jax
from rheojax.core.parameters import Parameter, ParameterConstraint, ParameterSet
from rheojax.models import (
    DMTLocal,
    GeneralizedMaxwell,
    HebraudLequeux,
    HerschelBulkley,
    Maxwell,
    SPPYieldStress,
)
from rheojax.utils.optimization import (
    create_least_squares_objective,
    fit_with_nlsq,
    nlsq_curve_fit,
    nlsq_multistart_optimize,
    nlsq_optimize,
)

jax, jnp = safe_import_jax()

pytestmark = pytest.mark.unit

X = np.linspace(1.0, 5.0, 20)
Y = 2.0 * X + 3.0
HELD_B = 1.0  # deliberately wrong, so holding it changes the best slope
BEST_A = float(np.sum(X * (Y - HELD_B)) / np.sum(X * X))


def _line(x, p):
    return p[0] * x + p[1]


def _line_params():
    params = ParameterSet()
    params.add("a", value=1.0, bounds=(-10.0, 10.0))
    params.add("b", value=0.0, bounds=(-10.0, 10.0))
    params.fix("b", HELD_B)
    return params


def _check(result, params):
    assert params.get_value("b") == HELD_B
    np.testing.assert_allclose(result.x, [BEST_A, HELD_B], rtol=1e-6)


@pytest.mark.smoke
def test_fix_unfix_and_serialisation():
    params = _line_params()
    assert params["b"].fixed and not params["a"].fixed
    assert Parameter.from_dict(params["b"].to_dict()).fixed
    assert "fixed" not in params["a"].to_dict()
    params.set_value("b", 2.0)  # an explicit write is still allowed
    assert params.get_value("b") == 2.0
    params.unfix("b")
    assert not params["b"].fixed


def test_fixed_constraint_is_honoured():
    p = Parameter(
        "b", value=1.0, constraints=[ParameterConstraint(type="fixed", value=1.0)]
    )
    assert p.fixed


@pytest.mark.parametrize("optimiser", [nlsq_optimize, nlsq_multistart_optimize])
def test_shared_optimisers_hold_fixed_values(optimiser):
    params = _line_params()
    objective = create_least_squares_objective(_line, X, Y, normalize=False)
    result = optimiser(objective, params)
    _check(result, params)
    assert result.n_free_params == 1
    assert result.pcov.shape == (2, 2)
    np.testing.assert_array_equal(result.pcov[1], 0.0)
    assert result.pcov[0, 0] > 0
    # One free parameter: AIC = n ln(rss/n) + 2k with k = 1.
    rss = float(np.sum((Y - _line(X, result.x)) ** 2))
    assert result.aic == pytest.approx(len(Y) * np.log(rss / len(Y)) + 2.0, rel=1e-6)


def test_curve_fit_holds_fixed_values():
    params = _line_params()
    _check(nlsq_curve_fit(_line, X, Y, params), params)


def test_array_level_fit_holds_masked_values():
    result = fit_with_nlsq(
        lambda p: Y - _line(X, p),
        np.array([1.0, HELD_B]),
        bounds=(np.array([-10.0, -10.0]), np.array([10.0, 10.0])),
        fixed=[False, True],
    )
    np.testing.assert_allclose(result.x, [BEST_A, HELD_B], rtol=1e-6)


def test_everything_fixed_returns_the_held_values():
    params = _line_params()
    params.fix("a", 5.0)
    objective = create_least_squares_objective(_line, X, Y, normalize=False)
    result = nlsq_optimize(objective, params)
    assert result.success and result.n_free_params == 0
    np.testing.assert_array_equal(result.x, [5.0, HELD_B])


@pytest.mark.smoke
def test_model_fit_ignores_initialiser_writes_to_fixed_values():
    # HerschelBulkley seeds sigma_y, K and n from the data before optimising.
    rates = np.logspace(-2, 2, 30)
    stress = 10.0 + 4.0 * rates**0.5
    model = HerschelBulkley()
    model.parameters.fix("n", 0.8)
    model.fit(rates, stress, test_mode="flow_curve")
    assert model.parameters.get_value("n") == 0.8
    assert model.parameters.get_value("sigma_y") > 0
    model.parameters.set_value("n", 0.7)  # the lock ends with the fit
    assert model.parameters.get_value("n") == 0.7


def test_dmt_transient_fit_holds_fixed_values():
    model = DMTLocal(closure="exponential")
    t = np.linspace(0.01, 5.0, 40)
    stress = np.asarray(model.predict(t, test_mode="startup", gamma_dot=1.0))
    model.parameters.fix("eta_inf", 0.37)
    model.fit(t, 1.1 * stress, test_mode="startup", gamma_dot=1.0, max_iter=3)
    assert model.parameters.get_value("eta_inf") == 0.37


def test_bayesian_holds_fixed_values_even_with_a_custom_prior():
    t = np.linspace(0.01, 2.0, 30)
    G_t = 1000.0 * np.exp(-t / 0.5)
    model = Maxwell()
    model.parameters.fix("G0", 1000.0)
    model.parameters["G0"].prior = {"type": "uniform", "low": 1.0, "high": 10.0}
    model.fit(t, G_t, test_mode="relaxation")
    result = model.fit_bayesian(
        t,
        G_t,
        test_mode="relaxation",
        num_warmup=100,
        num_samples=100,
        num_chains=1,
        seed=0,
    )
    np.testing.assert_array_equal(np.asarray(result.posterior_samples["G0"]), 1000.0)
    assert model.parameters.get_value("G0") == 1000.0


@pytest.mark.parametrize(
    "model,x,y,kwargs,name",
    [
        (
            GeneralizedMaxwell(n_modes=2),
            np.linspace(0.01, 5.0, 20),
            np.exp(-np.linspace(0.01, 5.0, 20)),
            {"test_mode": "relaxation"},
            "G_inf",
        ),
        (
            HebraudLequeux(),
            np.linspace(0.1, 2.0, 6),
            np.exp(-np.linspace(0.1, 2.0, 6)),
            {"test_mode": "relaxation", "gamma0": 0.1},
            "alpha",
        ),
    ],
    ids=["gmm", "hl_relaxation"],
)
def test_unsupported_fit_paths_refuse_fixed_parameters(model, x, y, kwargs, name):
    model.parameters.fix(name)
    before = model.parameters.get_value(name)
    with pytest.raises(Exception, match="fixed"):
        model.fit(x, y, **kwargs)
    assert model.parameters.get_value(name) == before


def _all_fixed_line():
    params = _line_params()
    params.fix("a", 1.0)
    return params


@pytest.mark.parametrize("optimiser", ["residual", "curve_fit"])
def test_all_fixed_result_carries_the_same_statistics_as_a_fit(optimiser):
    params = _all_fixed_line()
    if optimiser == "residual":
        objective = create_least_squares_objective(
            _line, X, Y, normalize=True, use_log_residuals=False
        )
        result = nlsq_optimize(objective, params)
    else:
        result = nlsq_curve_fit(_line, X, Y, params)
    rss = float(np.sum((Y - _line(X, [1.0, HELD_B])) ** 2))
    assert result.aic == pytest.approx(X.size * np.log(rss / X.size))
    np.testing.assert_array_equal(result.pcov, np.zeros((2, 2)))
    assert result.jac.shape == (X.size, 2)


def test_all_fixed_complex_data_counts_observations_once():
    def model_fn(x, p):
        return p[0] * x + 1j * p[1] * x

    y = 2.0 * X + 1j * 3.0 * X
    result = nlsq_curve_fit(model_fn, X, y, _all_fixed_line())
    rss = float(np.sum(np.abs(y - model_fn(X, [1.0, HELD_B])) ** 2))
    assert result.aic == pytest.approx(X.size * np.log(rss / X.size))


def test_all_fixed_rejects_non_finite_residuals():
    with pytest.raises(ValueError, match="finite"):
        nlsq_optimize(lambda p: jnp.array([jnp.nan]), _all_fixed_line())


def test_fit_result_does_not_charge_for_held_parameters():
    t = np.linspace(0.01, 2.0, 20)
    G_t = 1000.0 * np.exp(-2.0 * t) + np.sin(t)
    model = Maxwell()
    model.parameters.fix("G0", 1000.0)
    model.parameters.fix("eta", 500.0)
    result = model.fit(t, G_t, test_mode="relaxation", return_result=True)
    rss = float(np.sum((G_t - np.asarray(model.predict(t))) ** 2))
    assert result.n_params == 0
    assert result.aic == pytest.approx(t.size * np.log(rss / t.size))


def test_bayesian_diagnostics_skip_fixed_parameters():
    t = np.linspace(0.01, 2.0, 30)
    G_t = 1000.0 * np.exp(-2.0 * t) + 2.0 * np.sin(20.0 * t)
    model = Maxwell()
    model.parameters.fix("G0", 1000.0)
    result = model.fit_bayesian(
        t,
        G_t,
        test_mode="relaxation",
        initial_values={"G0": 1000.0, "eta": 500.0},
        num_warmup=200,
        num_samples=200,
        num_chains=2,
        seed=0,
    )
    assert "G0" not in result.diagnostics["r_hat"]
    assert "G0" not in result.diagnostics["ess"]
    assert result.diagnostics["diagnostics_valid"]
    assert "G0" in result.posterior_samples


def test_held_parameter_constraint_still_binds_the_free_ones():
    params = ParameterSet()
    params.add("a", value=1.0, bounds=(0.0, 10.0))
    params.add("b", value=2.0, bounds=(0.0, 10.0))
    params["a"].constraints.append(
        ParameterConstraint(type="relative", relation="less_than", other_param="b")
    )
    params.fix("a")
    with params.hold_fixed(), pytest.raises(ValueError):
        params.set_values(np.array([1.0, 0.5]))
    assert params.get_value("b") == 2.0


def test_locked_parameter_ignores_an_invalid_seed():
    params = _line_params()
    with params.hold_fixed():
        params.set_value("b", -100.0)  # outside the bounds
    assert params.get_value("b") == HELD_B


def test_spp_amplitude_sweep_honours_a_fixed_exponent():
    gamma = np.array([0.1, 0.2, 0.4, 0.8])
    stress = 100.0 * np.sqrt(gamma)
    model = SPPYieldStress()
    model.parameters.fix("sigma_dy_exp", 0.0)
    model.fit(gamma, stress, test_mode="oscillation", yield_type="dynamic")
    assert model.parameters.get_value("sigma_dy_exp") == 0.0
    assert model.parameters.get_value("sigma_dy_scale") == pytest.approx(
        np.exp(np.mean(np.log(stress)))
    )


def test_reconstructed_fit_result_does_not_charge_for_held_parameters():
    rates = np.geomspace(1e-3, 5.0, 8)
    model = HebraudLequeux()
    for name, value in (("alpha", 0.7), ("tau", 0.5), ("sigma_c", 40.0)):
        model.parameters.fix(name, value)
    stress = np.asarray(model.predict(rates, test_mode="flow_curve")) + 1.0
    result = model.fit(rates, stress, test_mode="flow_curve", return_result=True)
    rss = float(np.sum((stress - np.asarray(model.predict(rates))) ** 2))
    assert result.aic == pytest.approx(rates.size * np.log(rss / rates.size), abs=1e-6)


@pytest.mark.parametrize("complex_data", [False, True])
def test_all_fixed_array_fit_keeps_the_observations(complex_data):
    x = np.arange(1.0, 4.0)
    y = 2.0 * x * (1.0 + 1.0j) if complex_data else 2.0 * x

    def residual(p):
        diff = y - p[0] * x * (1.0 + 1.0j if complex_data else 1.0)
        return np.concatenate([diff.real, diff.imag]) if complex_data else diff

    result = fit_with_nlsq(
        residual, np.array([1.0]), None, y_data=y, fixed=np.array([True])
    )
    assert result.r_squared == pytest.approx(-0.75)
    rss = float(np.sum(np.abs(residual(np.array([1.0]))) ** 2))
    assert result.aic == pytest.approx(x.size * np.log(rss / x.size))


@pytest.mark.parametrize(
    "held,value,free,bounds,slope,expected",
    [
        ("sigma_dy_scale", 100.0, "sigma_dy_exp", (0.4, 0.6), 100.0, 0.6),
        ("sigma_dy_exp", 1.0, "sigma_dy_scale", (20.0, 100.0), 120.0, 100.0),
    ],
)
def test_spp_one_free_coefficient_stays_in_its_bounds(
    held, value, free, bounds, slope, expected
):
    gamma = np.array([0.1, 0.2, 0.4, 0.8])
    model = SPPYieldStress()
    model.parameters.fix(held, value)
    model.parameters.set_bounds(free, bounds)
    model.fit(gamma, slope * gamma, test_mode="oscillation", yield_type="dynamic")
    assert model.parameters.get_value(free) == pytest.approx(expected)
