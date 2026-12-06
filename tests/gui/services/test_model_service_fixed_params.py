"""Fixed parameters in ModelService.fit: held exactly, others still fitted."""

import numpy as np
import pytest

from rheojax.core.data import RheoData
from rheojax.core.registry import ModelRegistry
from rheojax.gui.services.model_service import ModelService, _condition_pcov
from rheojax.models import _ensure_all_registered

_ensure_all_registered()

CASES = [
    ("maxwell", "relaxation", np.logspace(-2, 2, 40)),
    ("zener", "relaxation", np.logspace(-2, 2, 40)),
    ("herschel_bulkley", "flow_curve", np.logspace(-1, 2, 40)),
    ("fractional_maxwell_gel", "relaxation", np.logspace(-2, 2, 40)),
    ("generalized_maxwell", "relaxation", np.logspace(-2, 2, 40)),
]


def _setup(name, mode, x):
    truth = ModelRegistry.create(name)
    y = np.asarray(truth.predict(x, test_mode=mode)).real
    data = RheoData(x=x, y=y, metadata={"test_mode": mode})
    params = {
        k: {
            "value": float(p.value),
            "bounds": tuple(map(float, p.bounds)),
            "fixed": False,
        }
        for k, p in truth.parameters.items()
    }
    return truth, data, params


@pytest.mark.parametrize("name,mode,x", CASES, ids=[c[0] for c in CASES])
def test_first_parameter_fixed_fit_succeeds_and_holds_value(name, mode, x):
    truth, data, params = _setup(name, mode, x)
    first = next(iter(params))
    params[first]["fixed"] = True
    res = ModelService().fit(name, data, params, test_mode=mode)
    assert res.success, res.message
    assert res.parameters[first] == params[first]["value"]
    assert list(res.parameters) == list(truth.parameters.keys())


def test_fixed_parameter_has_zero_covariance_row_and_column():
    name, mode, x = CASES[1]  # zener: Ge, Gm, eta
    truth, data, params = _setup(name, mode, x)
    rng = np.random.default_rng(0)
    data = RheoData(
        x=x,
        y=data.y * (1 + 0.01 * rng.standard_normal(x.size)),
        metadata={"test_mode": mode},
    )
    names = list(params)
    params[names[0]]["fixed"] = True
    res = ModelService().fit(name, data, params, test_mode=mode)
    assert res.success, res.message
    pcov = np.asarray(res.pcov)
    assert pcov.shape == (len(names),) * 2
    assert np.all(pcov[0, :] == 0) and np.all(pcov[:, 0] == 0)
    assert all(pcov[i, i] > 0 for i in range(1, len(names)))


def test_condition_pcov_is_inverse_of_free_information_block():
    a = np.array([[2.0, 0.5, 0.3], [0.5, 1.0, 0.2], [0.3, 0.2, 3.0]])
    fixed = np.array([True, False, False])
    out = _condition_pcov(a, fixed)
    info = np.linalg.inv(a)
    expected = np.linalg.inv(info[1:, 1:])
    np.testing.assert_allclose(out[1:, 1:], expected)
    assert np.all(out[0] == 0) and np.all(out[:, 0] == 0)
    assert out[1, 1] <= a[1, 1] and out[2, 2] <= a[2, 2]


def test_all_parameters_fixed_returns_prediction_at_given_values():
    name, mode, x = CASES[0]
    truth, data, params = _setup(name, mode, x)
    for p in params.values():
        p["fixed"] = True
    res = ModelService().fit(name, data, params, test_mode=mode)
    assert res.success, res.message
    assert res.parameters == {k: v["value"] for k, v in params.items()}
    assert np.all(np.asarray(res.pcov) == 0)
