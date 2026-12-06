"""Fixed parameters in ModelService.fit: held exactly, others still fitted."""

import numpy as np
import pytest

from rheojax.core.data import RheoData
from rheojax.core.registry import ModelRegistry
from rheojax.gui.services.model_service import (
    ModelService,
    _condition_pcov,
    _pin_parameter,
)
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


def test_pin_small_positive_value_stays_inside_declared_domain():
    from rheojax.core.parameters import Parameter

    p = Parameter("tau", value=1e-10, bounds=(1e-18, 1.0))
    _pin_parameter(p, 1e-15, bounds=(1e-18, 1.0))
    lo, hi = p.bounds
    assert 1e-18 <= lo < 1e-15 < hi <= 1.0
    assert hi - lo < 1e-14  # still a tight search span
    assert p.value == 1e-15


def test_pin_zero_value_with_symmetric_bounds_stays_inside_domain():
    from rheojax.core.parameters import Parameter

    p = Parameter("x", value=0.5, bounds=(-1.0, 1.0))
    _pin_parameter(p, 0.0, bounds=(-1.0, 1.0))
    lo, hi = p.bounds
    assert -1.0 <= lo < 0.0 < hi <= 1.0
    assert hi - lo < 1e-9
    assert p.value == 0.0


def test_pin_value_on_domain_edge_clamps_span_to_domain():
    from rheojax.core.parameters import Parameter

    p = Parameter("n", value=0.5, bounds=(0.0, 1.0))
    _pin_parameter(p, 0.0, bounds=(0.0, 1.0))
    lo, hi = p.bounds
    assert lo == 0.0 and hi > 0.0
    assert p.value == 0.0


def test_pin_rejects_value_outside_declared_domain_without_mutating():
    from rheojax.core.parameters import Parameter

    p = Parameter("tau", value=0.5, bounds=(1e-18, 1.0))
    with pytest.raises(ValueError, match="tau.*outside"):
        _pin_parameter(p, -1e-12, bounds=(1e-18, 1.0))
    assert p.bounds == (1e-18, 1.0) and p.value == 0.5
    assert type(p) is Parameter


def test_fit_with_out_of_range_fixed_value_reports_validation_message(qtbot):
    from rheojax.gui.foundation.state import FitState
    from rheojax.gui.workspace.fit.step3_nlsq import NlsqStep

    name, mode, x = CASES[0]
    truth, data, params = _setup(name, mode, x)
    first = next(iter(params))
    lo, hi = params[first]["bounds"]
    params[first]["fixed"] = True
    params[first]["value"] = hi * 10.0 if np.isfinite(hi) else lo - 1.0
    res = ModelService().fit(name, data, params, test_mode=mode)
    assert not res.success
    assert first in res.message and "outside" in res.message

    st = FitState(
        protocol="relaxation", model_key=name, data_ref="d", column_map={"x": 0}
    )
    st.nlsq_result = {"success": False, "params": {}, "message": res.message}
    step = NlsqStep(st)
    qtbot.addWidget(step)
    step.refresh_display()
    assert "outside" in step._result.text()
