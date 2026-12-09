"""Reference snapshot, eligibility table and data-count gate of the fit check.

``plan`` is exercised on a Maxwell relaxation fit (2 free parameters); the
latent-site count and the gate also on a 6-mode ``GeneralizedMaxwell``.
"""

from __future__ import annotations

import copy
import dataclasses
import pickle

import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest

from rheojax.core import fit_check as fc
from rheojax.core.fit_check import FitReference, data_gate, plan
from rheojax.core.test_modes import TestMode
from rheojax.models import GeneralizedMaxwell, Maxwell, Zener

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


def test_only_test_mode_and_none_values_are_left_out_of_the_key(data):
    t, y = data
    model = _fitted(data)
    a = fc.reference_key(t, y, "relaxation", {}, "linear", model)
    b = fc.reference_key(
        t, y, "relaxation", {"test_mode": "relaxation", "n": None}, "linear", model
    )  # fmt: skip
    assert a == b
    # Underscore entries (Maxwell's _relaxation_offset) shape the forward model.
    c = fc.reference_key(t, y, "relaxation", {"_x": 1.0}, "linear", model)
    assert c != a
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

    monkeypatch.setattr(fc, "sampler_support", boom)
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
    assert result.init.note.startswith("initial_values given; planned start")
    assert "clamped" not in result.init.note  # the sanitizer has not run yet
    ok = _plan(Maxwell(), data, initial_values={"G0": 3.0}, warm_start=True)
    assert ok.init.note == "initial_values given"


def test_invalid_fit_check_value(data):
    with pytest.raises(ValueError, match="fit_check"):
        _plan(Maxwell(), data, check="sometimes")


# ---------------------------------------------------------------------------
# Fix round 1
# ---------------------------------------------------------------------------


class PriorFactoryMaxwell(Maxwell):
    """The sampler draws G0 from Uniform(10, 20) through a prior factory.

    The factory is code, so it is not part of the key: only the traced support
    can tell that a G0 near 5 is out of reach.
    """

    @staticmethod
    def bayesian_prior_factory(name, lower, upper):
        return dist.Uniform(10.0, 20.0) if name == "G0" else None


def _flow_forward_plan(model, data, protocol):
    t, y = data
    return plan(
        model, X=t, y=y, test_mode=MODE, protocol=protocol, initial_values=None,
        warm_start=False, fit_check="warn",
    )  # fmt: skip


# 1. reuse after the sampler's target changed


def test_declared_prior_change_after_fit_is_not_reused(data):
    model = _fitted(data)
    assert _plan(model, data).use_snapshot is not None
    model.parameters["G0"].prior = {"type": "uniform", "low": 10.0, "high": 20.0}
    result = _plan(model, data)
    assert result.use_snapshot is None
    assert result.copy_fit_needed is True


def test_reference_outside_the_traced_support_is_not_checked(data):
    t, y = data
    model = PriorFactoryMaxwell().fit(t, y, test_mode="relaxation")
    assert model.parameters.get_value("G0") < 10.0
    result = _plan(model, data)
    assert result.skip_reason.startswith("reference outside the sampler's support")
    assert "G0=" in result.skip_reason
    assert result.copy_fit_needed is False and result.use_snapshot is None
    # Nothing to withhold when the check is off.
    assert _plan(model, data, check="off", warm_start=True).skip_reason is None


def test_changed_relaxation_offset_is_not_reused(data):
    model = _fitted(data)
    model._last_fit_kwargs["_relaxation_offset"] = 0.1
    model._fit_reference = fc.snapshot_after_fit(model, converged=True)
    same = _flow_forward_plan(model, data, {"_relaxation_offset": 0.1})
    assert same.use_snapshot is model._fit_reference
    other = _flow_forward_plan(model, data, {"_relaxation_offset": 0.2})
    assert other.use_snapshot is None and other.copy_fit_needed is True


# 2. convergence status


class ScriptedMaxwell(Maxwell):
    """Commits fixed finite values and publishes the scripted solver status.

    ``status`` None: the model does not publish one.
    """

    status: bool | None = None
    result = None  # a solver result to store, as overrides of _fit do

    def _fit(self, X, y, **kwargs):
        self.parameters.set_value("G0", 5.0)
        self.parameters.set_value("eta", 10.0)
        self._test_mode = TestMode.RELAXATION
        if self.result is not None:
            self._nlsq_result = self.result
        if self.status is not None:
            self._fit_success = self.status
        return self


@pytest.mark.parametrize("return_result", [False, True])
def test_converged_comes_only_from_the_published_status(data, return_result):
    t, y = data
    model = ScriptedMaxwell()
    seen = []
    for status in (False, None, True, None):
        model.status = status
        model.fit(t, y, test_mode="relaxation", return_result=return_result)
        seen.append(model._fit_reference.converged)
    assert seen == [False, None, True, None]
    assert model.fitted_ is True
    # An unconverged reference is not trusted.
    model.status = False
    model.fit(t, y, test_mode="relaxation")
    assert _plan(model, data).skip_reason.startswith("reference")


def _solver_result(data, success):
    t, y = data
    real = Maxwell().fit(t, y, test_mode="relaxation")._nlsq_result
    return dataclasses.replace(real, success=success)


@pytest.mark.parametrize("return_result", [False, True])
def test_a_fresh_unpublished_solver_result_gives_its_status(data, return_result):
    t, y = data
    model = ScriptedMaxwell()
    model.result = _solver_result(data, False)
    model.fit(t, y, test_mode="relaxation", return_result=return_result)
    assert model._fit_reference.converged is False
    assert _plan(model, data).skip_reason.startswith("reference")
    model.result = _solver_result(data, True)
    model.fit(t, y, test_mode="relaxation", return_result=return_result)
    assert model._fit_reference.converged is True


@pytest.mark.parametrize("return_result", [False, True])
def test_a_stale_solver_result_is_not_evidence(data, return_result):
    t, y = data
    model = ScriptedMaxwell()
    model.result = _solver_result(data, True)
    model.fit(t, y, test_mode="relaxation")
    assert model._fit_reference.converged is True
    stale = model._nlsq_result
    model.result = None  # the next fit stores nothing: the old object stays
    model.fit(t, y, test_mode="relaxation", return_result=return_result)
    assert model._nlsq_result is stale
    assert model._fit_reference.converged is None
    # The same object stored again is not a fresh solve either.
    model.result = stale
    model.fit(t, y, test_mode="relaxation", return_result=return_result)
    assert model._fit_reference.converged is None


def test_a_published_flag_beats_the_stored_result(data):
    t, y = data
    model = ScriptedMaxwell()
    model.result = _solver_result(data, True)
    model.status = False  # e.g. a solver working in another parameter space
    model.fit(t, y, test_mode="relaxation")
    assert model._fit_reference.converged is False


class _Result:
    def __init__(self, success, fun):
        self.success, self.fun, self.message = success, fun, ""


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ((False, 1.0), (True, 2.0), False),  # refit rejected: the first stays
        ((True, 1.0), (False, 2.0), True),
        ((False, 2.0), (True, 1.0), True),  # refit accepted: the second counts
        ((True, 2.0), (False, 1.0), False),
    ],
)
def test_rejected_maxwell_refit_restores_the_first_status(
    data, monkeypatch, first, second, expected
):
    t, y = data
    model = Maxwell()
    model._test_mode = TestMode.RELAXATION
    model.parameters.set_values([5.0, 1e12])  # flat: a tau search halves the cost
    model._nlsq_result, model._fit_success = _Result(*first), first[0]

    def refit(self, *args, **kwargs):
        self._nlsq_result, self._fit_success = _Result(*second), second[0]

    monkeypatch.setattr(Maxwell, "_standard_nlsq_fit", refit)
    model_fn = lambda x, p: p[0] * jnp.exp(-x * p[0] / p[1])  # noqa: E731
    model._refit_if_stalled(t, y, model_fn, {})
    assert model._fit_success is expected


def test_a_real_solve_publishes_its_status(data):
    t, y = data
    assert Maxwell().fit(t, y, test_mode="relaxation")._fit_reference.converged is True
    kept = Maxwell().fit(t, y, test_mode="relaxation")
    kept.fit(t, y, test_mode="relaxation", return_result=True)
    assert kept._fit_reference.converged is True


def test_hebraud_lequeux_flow_fit_reports_its_solver_status(monkeypatch):
    from rheojax.models import HebraudLequeux
    from rheojax.utils import optimization

    real = optimization.nlsq_optimize

    def stalled(*args, **kwargs):
        return dataclasses.replace(real(*args, **kwargs), success=False)

    monkeypatch.setattr(optimization, "nlsq_optimize", stalled)
    g = np.logspace(-2, 2, 15)
    model = HebraudLequeux().fit(g, 1.0 + 0.8 * g**0.5, test_mode="flow_curve")
    assert model.fitted_ is True
    assert model._fit_reference.converged is False


# 3. snapshot immutability


def test_snapshot_values_are_immutable_and_detached():
    source = {"G0": 1.0, "eta": 2.0}
    ref = FitReference(source, "k", "caller_values", None)
    source["G0"] = 99.0  # constructor aliasing
    assert ref.values["G0"] == 1.0
    with pytest.raises(TypeError):
        ref.values["G0"] = 5.0
    with pytest.raises(TypeError):
        del ref.values["G0"]
    with pytest.raises(AttributeError):
        ref.values = {}
    copied = dict(ref.values)
    copied["G0"] = 7.0
    assert ref.values["G0"] == 1.0
    assert ref.values == {"G0": 1.0, "eta": 2.0}
    assert hash(ref) == hash(
        FitReference({"G0": 1.0, "eta": 2.0}, "k", "caller_values", None)
    )
    with pytest.raises(AttributeError):
        del ref.values._items
    with pytest.raises(AttributeError):
        ref.values._items = ()


def test_equal_snapshots_hash_equal_whatever_the_insertion_order():
    a = FitReference({"G0": 1.0, "eta": 2.0}, "k", "fitted", True)
    b = FitReference({"eta": 2.0, "G0": 1.0}, "k", "fitted", True)
    assert a == b and hash(a) == hash(b) and len({a, b}) == 1
    assert hash(a.values) == hash(b.values)


@pytest.mark.parametrize(
    "roundtrip", [copy.deepcopy, lambda r: pickle.loads(pickle.dumps(r))]
)
def test_snapshot_survives_deepcopy_and_pickle(roundtrip):
    ref = FitReference({"G0": 1.0, "eta": 2.0}, "k", "fitted", True)
    clone = roundtrip(ref)
    assert clone == ref and clone is not ref
    assert list(clone.values) == ["G0", "eta"]
    with pytest.raises(TypeError):
        clone.values["G0"] = 5.0


def test_model_with_a_snapshot_deepcopies_and_pickles(data):
    model = _fitted(data)
    assert copy.deepcopy(model)._fit_reference == model._fit_reference
    assert pickle.loads(pickle.dumps(model._fit_reference)) == model._fit_reference


# 4. no side effect on the caller's model


@pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
def test_planning_leaves_the_closure_cache_alone(data):
    t, y = data
    model = Zener().fit(t, y, test_mode="relaxation")
    assert not model._closure_cache
    cache = model._closure_cache
    _plan(model, data)
    fc.count_latent_sites(model, t, y, MODE, {})
    assert model._closure_cache is cache and not cache
    # An existing entry is neither replaced nor added to.
    model._closure_cache["probe"] = object()
    keys = list(cache)
    _plan(model, data, check="warn", warm_start=True)
    assert model._closure_cache is cache and list(cache) == keys


# 5. start values against the traced support


def test_start_values_are_checked_against_the_traced_support(data):
    t, y = data
    model = PriorFactoryMaxwell()
    support = fc.sampler_support(model, t, y, MODE, {})
    assert support.free == ("G0", "eta")
    assert support.outside({"G0": 5.0, "eta": 1.0, "other": 3.0}) == ["G0=5.0"]
    assert support.outside({"G0": 10.0, "eta": 1.0}) == []  # the closed edge is in
    assert support.outside({"G0": float("nan")}) == ["G0=nan"]

    explicit = _plan(model, data, initial_values={"G0": 5.0, "eta": 3.0})
    assert "planned start values outside the sampler's support" in explicit.init.note
    assert "G0=5.0" in explicit.init.note and "clamped" not in explicit.init.note
    inside = _plan(model, data, initial_values={"G0": 15.0, "eta": 3.0})
    assert inside.init.note is None

    # An implicit start (the model's current value) counts as well.
    model.parameters.set_value("G0", 5.0)
    implicit = _plan(model, data)
    assert "G0=5.0" in implicit.init.note
    # A start that will come from the copy fit is checked once that fit has run.
    assert _plan(model, data, warm_start=True).init.note is None


def test_fixed_site_support_is_its_value(data):
    t, y = data
    model = Maxwell()
    model.parameters.fix("G0")
    support = fc.sampler_support(model, t, y, MODE, {})
    value = model.parameters.get_value("G0")
    assert support.free == ("eta",)
    assert support.outside({"G0": value}) == []
    assert support.outside({"G0": value * 2}) == [f"G0={value * 2!r}"]


# 6. the app branch needs its marker


def test_caller_values_snapshot_without_the_marker_is_a_plain_match(data):
    model = Maxwell()
    model.parameters.set_value("G0", 4.0)
    model.parameters.set_value("eta", 8.0)
    ref = _app_snapshot(model, data)
    model._warm_start_applied = False
    result = _plan(model, data, warm_start=True)
    assert result.use_snapshot is ref and result.copy_fit_needed is False
    assert result.init_values is None  # not the app's explicit values
    assert "written onto the model" not in (result.init.note or "")


# 7. canonical key


def test_key_is_canonical(data):
    t, y = data
    model = _fitted(data)
    key = lambda protocol=None, yy=None, tt=None: fc.reference_key(  # noqa: E731
        t if tt is None else tt, y if yy is None else yy, "relaxation",
        protocol or {}, "linear", model,
    )  # fmt: skip
    nested_a = {"a": {"x": 1, "y": 2.0}, "b": [1, 2]}
    nested_b = {"b": [1, 2], "a": {"y": 2.0, "x": 1}}
    assert key({"p": nested_a}) == key({"p": nested_b})
    assert key({"p": {"x": 1}}) != key({"p": {"x": 2}})
    # Complex protocol arrays are hashed by value, not by an elided repr.
    big = np.zeros(5000, dtype=complex)
    other = big.copy()
    other[2500] = 1j
    assert key({"c": big}) != key({"c": other})
    # Signed zero and NaN payloads do not split keys; real differences do.
    assert key({"v": 0.0}) == key({"v": -0.0})
    assert key({"v": np.array([np.nan, 1.0])}) == key({"v": np.array([-np.nan, 1.0])})
    assert key({"v": 1.0}) != key({"v": 1.0 + 2.0**-52})
    # An interior observation differs.
    y2 = y.copy()
    y2[len(y) // 2] *= 1.0 + 2.0**-52
    assert key(yy=y2) != key()
    # Sampler-equivalent observation forms: two columns versus complex.
    z = np.column_stack([y, 0.5 * y])
    assert key(yy=z) == key(yy=y + 0.5j * y)
    # Exact bounds, not text.
    lo, hi = model.parameters["G0"].bounds
    a = key()
    model.parameters.set_bounds("G0", (lo, hi * (1.0 + 2.0**-52)))
    assert key() != a


def test_the_key_keeps_the_callers_row_order(data):
    t, y = data
    model = _fitted(data)
    key = lambda tt, yy: fc.reference_key(tt, yy, "relaxation", {}, "linear", model)  # noqa: E731
    assert key(t, y) == key(t.copy(), y.copy())
    assert key(t[::-1], y[::-1]) != key(t, y)
    assert key(t, y[::-1]) != key(t, y)


def test_unsorted_data_costs_a_copy_fit_but_identical_order_reuses(data):
    t, y = data
    order = np.random.default_rng(1).permutation(t.size)
    model = Maxwell().fit(t[order], y[order], test_mode="relaxation")
    kw = dict(
        test_mode=MODE, protocol={}, initial_values=None, warm_start=False,
        fit_check="warn",
    )  # fmt: skip
    # The fit sorted its pairs; the sampler would see the caller's order.
    assert plan(model, X=t[order], y=y[order], **kw).copy_fit_needed is True
    # The same ordered pairs the fit stored reuse the snapshot.
    assert plan(model, X=t, y=y, **kw).use_snapshot is model._fit_reference


def test_order_sensitive_model_does_not_reuse_a_reference_for_reversed_pairs():
    from rheojax.models import HebraudLequeux

    t = np.logspace(-2, 1, 12)
    g = 0.5 + 1.5 * np.exp(-t / 0.7)
    model = HebraudLequeux().fit(t, g, test_mode="relaxation", gamma0=0.1)
    assert model._fit_reference is not None
    kw = dict(
        test_mode=MODE, protocol=model._fit_check_context({}), initial_values=None,
        warm_start=False, fit_check="warn",
    )  # fmt: skip
    same = plan(model, X=t, y=g, **kw)
    assert same.use_snapshot is model._fit_reference
    # HL integrates to the last abscissa: reversed pairs are another problem.
    reversed_ = plan(model, X=t[::-1], y=g[::-1], **kw)
    assert reversed_.use_snapshot is None and reversed_.copy_fit_needed is True


# 8. gate masks and empties


def test_data_gate_masks_nonfinite_abscissae_and_handles_empty_input():
    x = np.array([3.0, 1.0, 1.0, 2.0, np.nan, 2.0])
    y = np.ones(6)
    # Distinct finite abscissae: 1, 2, 3 -> 3 < 4.
    assert data_gate(x, y, complex_data=False, n_latent=1) is not None
    x2 = np.array([4.0, 1.0, 1.0, 2.0, 3.0, np.nan])
    assert data_gate(x2, y, complex_data=False, n_latent=1) is None  # 4 >= 4
    assert data_gate(x2, y, complex_data=False, n_latent=2) is not None
    reason = data_gate(np.array([]), np.array([]), complex_data=False, n_latent=1)
    assert reason is not None and "0 independent" in reason
    assert data_gate(np.empty((2, 0)), np.empty(0), complex_data=True, n_latent=1)
    assert data_gate(np.array([]), np.array([]), complex_data=False, n_latent=0) is None


# 9. reserved fields


def test_off_row_never_checks_the_mode_fields(data):
    t, y = data
    result = plan(
        Maxwell(), X=t, y=y, test_mode="relaxation", protocol={"test_mode": "creep"},
        initial_values=None, warm_start=False, fit_check="off",
    )  # fmt: skip
    assert result == fc.Plan(False, None, None, fc.InitProvenance(), None)


def test_modes_are_compared_after_normalising_the_case(data):
    model = _fitted(data)
    t, y = data
    result = plan(
        model, X=t, y=y, test_mode="RELAXATION", protocol={"test_mode": "relaxation"},
        initial_values=None, warm_start=False, fit_check="warn",
    )  # fmt: skip
    assert result.use_snapshot is model._fit_reference
    same = fc.reference_key(t, y, "RELAXATION", {}, "linear", model)
    assert same == fc.reference_key(t, y, "relaxation", {}, "linear", model)


def test_test_mode_inside_the_protocol_is_resolved_once(data):
    model = _fitted(data)
    result = _flow_forward_plan(model, data, {"test_mode": "relaxation"})
    assert result.use_snapshot is model._fit_reference
    t, y = data
    only = plan(
        model, X=t, y=y, test_mode=None, protocol={"test_mode": "relaxation"},
        initial_values=None, warm_start=False, fit_check="warn",
    )  # fmt: skip
    assert only.use_snapshot is model._fit_reference
    with pytest.raises(ValueError, match="test_mode"):
        _flow_forward_plan(model, data, {"test_mode": "creep"})
    # Other names the builder owns never reach it as protocol entries.
    assert _flow_forward_plan(model, data, {"param_names": ["x"]}).use_snapshot


# coverage: overlaps of the first-match order


def test_overlap_off_comes_before_no_free_parameter(data):
    model = Maxwell()
    model.parameters.fix("G0")
    model.parameters.fix("eta")
    off = _plan(model, data, check="off")
    assert off.skip_reason is None
    assert (
        _plan(model, data, check="off", warm_start=True).skip_reason
        == "no free parameter"
    )
    assert _plan(model, data).skip_reason == "no free parameter"


def test_overlap_no_free_parameter_comes_before_a_matching_snapshot(data):
    t, y = data
    model = _fitted(data)
    model.parameters.fix("G0")
    model.parameters.fix("eta")
    # A snapshot made after fixing: its key and values match the model.
    model._fit_reference = fc.snapshot_after_fit(model, converged=True)
    ref = model._fit_reference
    assert ref.key == fc.reference_key(t, y, "relaxation", {}, "linear", model)
    assert fc._same_values(ref, model)
    result = _plan(model, data)
    assert result.skip_reason == "no free parameter" and result.use_snapshot is None


def test_overlap_fitted_and_app_marked(data):
    model = _fitted(data)
    model._warm_start_applied = True  # a fitted-source snapshot is not the app's
    result = _plan(model, data, warm_start=True)
    assert result.use_snapshot is model._fit_reference
    assert result.init_values is None
    assert result.init.note == "warm start skipped: model is already fitted"
    model._fit_reference = None  # marker without a snapshot: copy fit, app note
    again = _plan(model, data, warm_start=True)
    assert again.copy_fit_needed is True
    assert "written onto the model" in again.init.note


def test_overlap_partial_starts_with_other_rows(data):
    given = {"G0": 3.0}
    model = _fitted(data)
    model._warm_start_applied = False
    model._fit_reference = None
    stale = _plan(model, data, initial_values=given, warm_start=True)
    assert stale.copy_fit_needed is True and stale.init_values == given
    app = Maxwell()
    app.parameters.set_value("G0", 4.0)
    app.parameters.set_value("eta", 8.0)
    ref = _app_snapshot(app, data)
    merged = _plan(app, data, initial_values=given)
    assert merged.use_snapshot is ref
    assert merged.init_values == {"G0": 3.0, "eta": 8.0}
    cold = Maxwell()
    cold.parameters.fix("G0")
    cold.parameters.fix("eta")
    assert _plan(cold, data, initial_values=given, warm_start=True).skip_reason


def test_overlap_unsupported_reference_with_partial_start(data):
    t, y = data
    model = PriorFactoryMaxwell().fit(t, y, test_mode="relaxation")
    result = _plan(model, data, initial_values={"eta": 3.0}, warm_start=True)
    assert result.skip_reason.startswith("reference outside")
    assert result.init_values == {"eta": 3.0}


# coverage: the fit() hook


def test_hook_stores_a_snapshot_for_return_result(data):
    t, y = data
    model = Maxwell()
    result = model.fit(t, y, test_mode="relaxation", return_result=True)
    assert result is not model
    assert model._fit_reference is not None
    assert model._fit_reference.values == {
        n: model.parameters.get_value(n) for n in model.parameters
    }


class FailingMaxwell(Maxwell):
    def _fit(self, X, y, **kwargs):
        raise RuntimeError("no solution")


def test_hook_skips_an_error_result_and_keeps_the_old_snapshot(data):
    t, y = data
    model = FailingMaxwell()
    result = model.fit(t, y, test_mode="relaxation", return_result=True)
    assert result.metadata["error"] == "no solution"
    assert model._fit_reference is None
    kept = FitReference({"G0": 1.0, "eta": 2.0}, "k", "fitted", True)
    model._fit_reference = kept
    model.fit(t, y, test_mode="relaxation", return_result=True)
    assert model._fit_reference is kept
    with pytest.raises(RuntimeError):
        model.fit(t, y, test_mode="relaxation")
    assert model._fit_reference is kept


# units


def test_units_are_part_of_the_key_and_the_plan(data):
    t, y = data
    model = Maxwell().fit(t, y, test_mode="relaxation")  # array input: no units
    key = lambda units=None: fc.reference_key(  # noqa: E731
        t, y, "relaxation", {}, "linear", model, units=units
    )
    assert key() == key((None, None))
    assert key(("s", "Pa")) != key(("ms", "Pa")) != key(("s", "kPa"))
    assert key(("s", "Pa")) == key(("s", "Pa"))
    kw = dict(
        X=t, y=y, test_mode=MODE, protocol={}, initial_values=None,
        warm_start=False, fit_check="warn",
    )  # fmt: skip
    assert plan(model, **kw).use_snapshot is model._fit_reference
    changed = plan(model, units=("s", "Pa"), **kw)
    assert changed.use_snapshot is None and changed.copy_fit_needed is True


def test_rheodata_units_reach_the_snapshot(data):
    from rheojax.core.data import RheoData

    t, y = data
    rheo = RheoData(
        x=t, y=y, x_units="s", y_units="Pa", domain="time",
        metadata={"test_mode": "relaxation"},
    )  # fmt: skip
    model = Maxwell().fit(rheo)
    kw = dict(
        X=t, y=y, test_mode=MODE, protocol={}, initial_values=None,
        warm_start=False, fit_check="warn",
    )  # fmt: skip
    assert plan(model, units=("s", "Pa"), **kw).use_snapshot is model._fit_reference
    assert plan(model, units=("ms", "Pa"), **kw).copy_fit_needed is True
    assert plan(model, **kw).copy_fit_needed is True


def test_explicit_y_replacement_has_an_unknown_y_label(data):
    from rheojax.core.data import RheoData

    t, y = data
    rheo = RheoData(
        x=t, y=0.5 * y, x_units="s", y_units="Pa", domain="time",
        metadata={"test_mode": "relaxation"},
    )  # fmt: skip
    model = Maxwell().fit(rheo, y)  # y replaces the RheoData's own
    kw = dict(
        X=t, y=y, test_mode=MODE, protocol={}, initial_values=None,
        warm_start=False, fit_check="warn",
    )  # fmt: skip
    assert plan(model, units=("s", None), **kw).use_snapshot is model._fit_reference
    assert plan(model, units=("s", "Pa"), **kw).copy_fit_needed is True


def test_hz_data_is_keyed_on_source_labels_and_converted_arrays():
    from rheojax.core.data import RheoData

    f = np.logspace(-1, 1, 25)  # Hz
    omega = 2.0 * np.pi * f
    G = 5.0 * (1j * omega * 2.0) / (1.0 + 1j * omega * 2.0)
    rheo = RheoData(
        x=f, y=G, x_units="Hz", y_units="Pa", domain="frequency",
        metadata={"test_mode": "oscillation"},
    )  # fmt: skip
    model = Maxwell().fit(rheo)
    assert not np.allclose(model.X_data, f)  # the fit stored the converted axis
    kw = dict(
        test_mode=TestMode.OSCILLATION, protocol={}, initial_values=None,
        warm_start=False, fit_check="warn",
    )  # fmt: skip
    same = plan(model, X=model.X_data, y=G, units=("Hz", "Pa"), **kw)
    assert same.copy_fit_needed is False and same.use_snapshot is model._fit_reference
    relabelled = plan(model, X=model.X_data, y=G, units=("rad/s", "Pa"), **kw)
    assert relabelled.copy_fit_needed is True
