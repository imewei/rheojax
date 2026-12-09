"""Reference snapshot, eligibility table and data-count gate of the fit check.

``plan`` is exercised on a Maxwell relaxation fit (2 free parameters); the
latent-site count and the gate also on a 6-mode ``GeneralizedMaxwell``.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from rheojax.core import fit_check as fc
from rheojax.core.fit_check import FitReference, data_gate, plan
from rheojax.core.test_modes import TestMode
from rheojax.models import GeneralizedMaxwell, Maxwell

MODE = TestMode.RELAXATION


@pytest.fixture(scope="module")
def data():
    t = np.logspace(-2.0, 2.0, 30)
    noise = 1.0 + 0.01 * np.random.default_rng(0).standard_normal(t.size)
    return t, 5.0 * np.exp(-t / 2.0) * noise


def _fitted(data):
    t, y = data
    return Maxwell().fit(t, y, test_mode="relaxation")


def _plan(model, data, *, y=None, initial_values=None, warm_start=False, check="warn"):
    t, y0 = data
    return plan(
        model,
        X=t,
        y=y0 if y is None else y,
        test_mode=MODE,
        protocol={},
        initial_values=initial_values,
        warm_start=warm_start,
        fit_check=check,
    )


def _app_snapshot(model, data):
    """What the app attaches after writing start values onto the model."""
    t, y = data
    values = {n: float(model.parameters.get_value(n)) for n in model.parameters}
    key = fc.reference_key(t, y, "relaxation", {}, "linear", model)
    model._warm_start_applied = True
    model._fit_reference = FitReference(values, key, "caller_values", None)
    return model._fit_reference


# ---------------------------------------------------------------------------
# The snapshot recorded by fit()
# ---------------------------------------------------------------------------


def test_fit_records_a_snapshot(data):
    model = Maxwell()
    assert model._fit_reference is None
    t, y = data
    model.fit(t, y, test_mode="relaxation")
    ref = model._fit_reference
    assert ref.source == "fitted"
    assert ref.converged is True
    assert ref.values == {n: model.parameters.get_value(n) for n in model.parameters}
    assert ref.key == fc.reference_key(t, y, "relaxation", {}, "linear", model)


def test_failure_to_record_does_not_break_fit(data, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(fc, "snapshot_after_fit", boom)
    t, y = data
    model = Maxwell().fit(t, y, test_mode="relaxation")
    assert model.fitted_ is True
    assert model._fit_reference is None


def test_snapshot_reused_after_fit(data):
    model = _fitted(data)
    result = _plan(model, data)
    assert result.copy_fit_needed is False
    assert result.use_snapshot is model._fit_reference
    assert result.skip_reason is None
    # The same data and test mode given as a string reuse it as well.
    t, y = data
    again = plan(
        model, X=t, y=y, test_mode="relaxation", protocol={}, initial_values=None,
        warm_start=False, fit_check="warn",
    )  # fmt: skip
    assert again.use_snapshot is model._fit_reference


def test_edited_parameters_invalidate_snapshot(data):
    model = _fitted(data)
    model.parameters.set_value("G0", model.parameters.get_value("G0") * 1.1)
    result = _plan(model, data)
    assert result.copy_fit_needed is True
    assert result.use_snapshot is None


def test_other_data_invalidates_snapshot(data):
    model = _fitted(data)
    t, y = data
    other = _plan(model, data, y=y * 1.05)
    assert other.copy_fit_needed is True
    assert other.use_snapshot is None
    # Same observations, other protocol entries or likelihood space.
    result = plan(
        model, X=t, y=y, test_mode=MODE, protocol={"gamma_dot": 1.0},
        initial_values=None, warm_start=False, fit_check="warn",
    )  # fmt: skip
    assert result.copy_fit_needed is True
    model._bayes_likelihood_space = "log"
    assert _plan(model, data).copy_fit_needed is True


def test_protocol_private_entries_and_test_mode_do_not_change_the_key(data):
    t, y = data
    model = _fitted(data)
    a = fc.reference_key(t, y, "relaxation", {}, "linear", model)
    b = fc.reference_key(
        t, y, "relaxation", {"test_mode": "relaxation", "_x": 1.0, "n": None},
        "linear", model,
    )  # fmt: skip
    assert a == b
    model.parameters.fix("G0")
    assert fc.reference_key(t, y, "relaxation", {}, "linear", model) != a


@pytest.mark.parametrize("defect", ["nan", "unconverged"])
def test_nonfinite_or_unconverged_reference_is_not_trusted(data, defect):
    model = _fitted(data)
    ref = model._fit_reference
    if defect == "nan":
        bad = dataclasses.replace(ref, values={**ref.values, "G0": float("nan")})
    else:
        bad = dataclasses.replace(ref, converged=False)
    model._fit_reference = bad
    result = _plan(model, data)
    assert result.skip_reason.startswith("reference")
    assert result.copy_fit_needed is False
    assert result.use_snapshot is None
    # With the check off there is no verdict to withhold.
    off = _plan(model, data, check="off", warm_start=True)
    assert off.skip_reason is None


# ---------------------------------------------------------------------------
# Latent sites and the data gate
# ---------------------------------------------------------------------------


def test_latent_count_respects_fixed_and_custom_priors(data):
    t, y = data
    count = lambda m: fc.count_latent_sites(m, t, y, MODE, {})  # noqa: E731
    assert count(Maxwell()) == 2

    fixed = Maxwell()
    fixed.parameters.fix("G0")
    assert count(fixed) == 1

    pinned = Maxwell()
    pinned.parameters.set_value("eta", 10.0)
    pinned.parameters.set_bounds("eta", (10.0, 10.0))
    assert count(pinned) == 1

    prior = Maxwell()
    prior.parameters.set_value("eta", 10.0)
    prior.parameters.set_bounds("eta", (10.0, 10.0))
    prior.parameters["eta"].prior = {"type": "normal", "loc": 10.0, "scale": 1.0}
    assert count(prior) == 2

    both = Maxwell()
    both.parameters.fix("G0")
    both.parameters.fix("eta")
    assert count(both) == 0


def test_data_gate_counts_distinct_abscissae():
    model = GeneralizedMaxwell(n_modes=6)
    t_log = np.logspace(-2, 2, 60)
    y_log = np.exp(-t_log)
    assert fc.count_latent_sites(model, t_log, y_log, MODE, {}) == 13

    t_rep = np.repeat([0.1, 1.0, 10.0], 20)
    reason = data_gate(t_rep, np.exp(-t_rep), complex_data=False, n_latent=13)
    assert reason is not None and "3 independent" in reason
    assert data_gate(t_log, y_log, complex_data=False, n_latent=13) is None

    # Complex data counts each abscissa twice: 26 x 2 = 52 = 4 x 13.
    w = np.logspace(-1, 1, 26)
    assert data_gate(w, w * (1 + 1j), complex_data=True, n_latent=13) is None
    short = data_gate(w[:25], w[:25] * (1 + 1j), complex_data=True, n_latent=13)
    assert short is not None and "50 independent" in short
    assert data_gate(w, w, complex_data=False, n_latent=13) is not None


def test_data_gate_below_four_per_latent():
    t = np.logspace(-1, 1, 7)
    assert data_gate(t, t, complex_data=False, n_latent=2) is not None  # 7 < 8
    assert data_gate(t[:-1], t[:-1], complex_data=False, n_latent=2) is not None
    assert (
        data_gate(np.logspace(-1, 1, 8), np.ones(8), complex_data=False, n_latent=2)
        is None
    )
    assert data_gate(t, t, complex_data=False, n_latent=0) is None


def test_data_gate_ignores_nonfinite_rows_and_encoded_x():
    t = np.arange(1.0, 9.0)
    y = t.copy()
    y[:2] = np.nan
    assert data_gate(t, y, complex_data=False, n_latent=2) is not None  # 6 < 8
    # Protocol-encoded X of shape (2, N): distinct columns count.
    X = np.vstack([np.repeat(t[:4], 2), np.tile([0.1, 0.2], 4)])
    assert data_gate(X, np.ones(8), complex_data=False, n_latent=2) is None
    with pytest.raises(ValueError, match="must match"):
        data_gate(t, y[:3], complex_data=False, n_latent=1)


# ---------------------------------------------------------------------------
# The eligibility table, one test per row
# ---------------------------------------------------------------------------


def test_row_off_without_warm_start_changes_nothing(data, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("the sampler must not be built when the check is off")

    monkeypatch.setattr(fc, "_sampler_sites", boom)
    given = {"G0": 3.0}
    result = _plan(Maxwell(), data, check="off", initial_values=given)
    assert result == fc.Plan(False, None, given, fc.InitProvenance(), None)
    assert result.init_values is not given  # a copy


def test_row_no_free_parameter(data):
    model = Maxwell()
    model.parameters.fix("G0")
    model.parameters.fix("eta")
    result = _plan(model, data, warm_start=True)
    assert result.skip_reason == "no free parameter"
    assert result.copy_fit_needed is False
    assert result.use_snapshot is None
    assert result.init_values is None
    assert result.init.requested is True and result.init.applied is False


@pytest.mark.parametrize("warm_start", [False, True])
def test_row_fitted_with_matching_snapshot(data, warm_start):
    model = _fitted(data)
    result = _plan(model, data, warm_start=warm_start)
    assert result.copy_fit_needed is False
    assert result.use_snapshot is model._fit_reference
    assert result.init_values is None  # fitted values: today's behaviour
    assert result.init.requested is warm_start
    assert result.init.applied is False
    if warm_start:
        assert "already fitted" in result.init.note
    else:
        assert result.init.note is None


@pytest.mark.parametrize(
    "setup",
    ["missing", "other_key", "edited"],
)
def test_row_fitted_without_usable_snapshot(data, setup):
    model = _fitted(data)
    if setup == "missing":
        model._fit_reference = None
    elif setup == "other_key":
        model._fit_reference = dataclasses.replace(model._fit_reference, key="other")
    else:
        model.parameters.set_value("eta", model.parameters.get_value("eta") * 2)
    result = _plan(model, data, warm_start=True)
    assert result.copy_fit_needed is True
    assert result.use_snapshot is None
    assert result.init_values is None  # the current values, as today
    assert result.init.requested is True and result.init.applied is False
    assert "already fitted" in result.init.note
    # No reference needed with the check off: a fitted model skips the warm start.
    assert _plan(model, data, warm_start=True, check="off").copy_fit_needed is False


def test_row_app_values_with_snapshot(data):
    model = Maxwell()
    model.parameters.set_value("G0", 4.0)
    model.parameters.set_value("eta", 8.0)
    ref = _app_snapshot(model, data)
    result = _plan(model, data, warm_start=True)
    assert result.copy_fit_needed is False
    assert result.use_snapshot is ref
    assert result.init_values == ref.values
    assert "written onto the model" in result.init.note
    # initial_values still win over the app's values.
    assert _plan(model, data, initial_values={"G0": 9.0}).init_values == {
        "G0": 9.0,
        "eta": 8.0,
    }


def test_row_app_marker_without_snapshot_fits_a_copy(data):
    model = Maxwell()
    model._warm_start_applied = True
    result = _plan(model, data, warm_start=True)
    assert result.copy_fit_needed is True
    assert result.use_snapshot is None
    assert "written onto the model" in result.init.note


def test_row_cold_warm_start_without_initial_values(data):
    for empty in (None, {}):
        result = _plan(Maxwell(), data, warm_start=True, initial_values=empty)
        assert result.copy_fit_needed is True
        assert result.use_snapshot is None
        assert result.init_values is None  # the copy's values, filled in later
        assert result.init == fc.InitProvenance(requested=True)
        assert result.skip_reason is None
    # The copy is needed even with the check off: the warm start uses it.
    assert _plan(Maxwell(), data, warm_start=True, check="off").copy_fit_needed


def test_row_cold_warm_start_with_initial_values(data):
    given = {"G0": 3.0, "eta": 6.0}
    result = _plan(Maxwell(), data, warm_start=True, initial_values=given)
    assert result.copy_fit_needed is True  # for the reference only
    assert result.init_values == given
    assert result.init.note == "initial_values given"
    assert result.init.requested is True and result.init.applied is False
    off = _plan(Maxwell(), data, warm_start=True, initial_values=given, check="off")
    assert off.copy_fit_needed is False


@pytest.mark.parametrize("check", ["warn", "raise"])
def test_row_cold_without_warm_start(data, check):
    result = _plan(Maxwell(), data, check=check)
    assert result.copy_fit_needed is True
    assert result.init_values is None
    assert result.init == fc.InitProvenance()
    assert result.skip_reason is None


def test_row_partial_initial_values(data):
    given = {"G0": 3.0}  # eta is missing: the sampler fills it as today
    for warm_start in (False, True):
        result = _plan(Maxwell(), data, initial_values=given, warm_start=warm_start)
        assert result.copy_fit_needed is True
        assert result.init_values == given
    fitted = _plan(_fitted(data), data, initial_values=given)
    assert fitted.copy_fit_needed is False
    assert fitted.init_values == given


def test_row_start_values_outside_the_support(data):
    result = _plan(Maxwell(), data, initial_values={"G0": 1e20}, warm_start=True)
    assert result.copy_fit_needed is True
    assert result.init.applied is False
    assert "outside the sampler's support" in result.init.note
    assert "G0=1e+20" in result.init.note
    assert result.init.note.startswith("initial_values given; ")
    ok = _plan(Maxwell(), data, initial_values={"G0": 3.0}, warm_start=True)
    assert ok.init.note == "initial_values given"


def test_support_violations():
    bounds = {"a": (0.0, 1.0), "b": (None, 5.0), "c": (1.0, None)}
    values = {"a": 1.5, "b": -1e9, "c": float("nan"), "d": 99.0}
    assert fc.support_violations(values, bounds) == ["a=1.5", "c=nan"]


def test_invalid_fit_check_value(data):
    with pytest.raises(ValueError, match="fit_check"):
        _plan(Maxwell(), data, check="sometimes")
