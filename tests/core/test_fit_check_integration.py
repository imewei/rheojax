"""``fit_check`` and ``warm_start`` of ``BaseModel.fit_bayesian``.

Zener data with 1% noise; a cold start leaves NUTS in a flat region far from
the data (draws about 50 times further from the data than a least-squares
fit) while R-hat stays at 1.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from rheojax.core.bayesian import BayesianMixin
from rheojax.core.fit_check import FitCheckError, FitCheckWarning
from rheojax.core.jax_config import safe_import_jax
from rheojax.core.test_modes import TestMode
from rheojax.models import HebraudLequeux, LatticeEPM, SPPYieldStress, Zener

_, jnp = safe_import_jax()

# 200 draws per chain always trip the mixin's own ESS notice.
pytestmark = pytest.mark.filterwarnings(
    "ignore:Bayesian fit has questionable convergence:RuntimeWarning"
)

# Ge, Gm, eta; the model defaults are (1e4, 1e5, 1e3), far from these
TRUE = np.array([100.0, 1000.0, 1000.0])
KW = {"num_warmup": 200, "num_samples": 200, "num_chains": 2, "progress_bar": False}
COLD_NOTICE = "NUTS is starting without an NLSQ warm start"


def zener_data(mode: str, n: int = 30):
    x = np.logspace(-2.0, 2.0, n)
    pred = np.asarray(
        Zener().model_function(x, jnp.asarray(TRUE), TestMode(mode)), dtype=complex
    )
    rng = np.random.default_rng(0)
    if mode == "oscillation":
        y = pred.real * (1 + 0.01 * rng.standard_normal(n)) + 1j * pred.imag * (
            1 + 0.01 * rng.standard_normal(n)
        )
    else:
        y = pred.real * (1 + 0.01 * rng.standard_normal(n))
    return x, y


def values(model) -> dict[str, float]:
    return {n: model.parameters.get_value(n) for n in model.parameters}


def run(model, mode, **kw):
    x, y = zener_data(mode)
    return model.fit_bayesian(x, y, test_mode=mode, **{**KW, **kw})


@pytest.mark.parametrize("mode", ["relaxation", "oscillation"])
def test_cold_zener_relaxation_and_oscillation_are_suspect_and_warn(mode):
    model = Zener()
    with pytest.warns(RuntimeWarning, match="fit check"):
        result = run(model, mode, fit_check="warn")
    assert result.fit_check.status == "suspect"
    assert result.fit_check.reference_source == "copy_fit"
    assert model._bayesian_result is result


def test_cold_zener_raise_carries_draws():
    model = Zener()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=COLD_NOTICE)
        with pytest.raises(FitCheckError) as e:
            run(model, "relaxation", fit_check="raise")
    draws = e.value.result.posterior_samples
    assert set(draws) >= {"Ge", "Gm", "eta"}
    assert draws["Ge"].shape == (KW["num_samples"] * KW["num_chains"],)
    assert e.value.check.status == "suspect"
    assert model._bayesian_result is not None
    assert model._bayesian_result.fit_check is e.value.check


def test_warm_start_makes_it_ok_and_leaves_model_unchanged(monkeypatch):
    model = Zener()
    previous = run(model, "relaxation", fit_check="off")  # a result already held
    cache, keys = model._closure_cache, list(model._closure_cache)
    params = model.parameters
    objects = {n: params[n] for n in params}
    before = values(model)
    seen = []
    original = Zener.fit

    def spy(self, *a, **k):  # the copy fit, before sampling
        seen.append(
            (
                self is not model,
                model._bayesian_result is previous,
                model._closure_cache is cache and list(cache) == keys,
                model._fit_reference,
                model.fitted_,
            )
        )
        return original(self, *a, **k)

    monkeypatch.setattr(Zener, "fit", spy)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=COLD_NOTICE)  # not emitted
        result = run(model, "relaxation", fit_check="warn", warm_start=True)
    assert seen == [(True, True, True, None, False)]
    assert result.fit_check.status == "ok", result.fit_check
    assert result.fit_check.init.requested and result.fit_check.init.applied
    assert model.fitted_ is False and model._fit_reference is None
    assert model._bayesian_result is result
    assert model.parameters is params
    assert all(model.parameters[n] is obj for n, obj in objects.items())
    assert values(model) == before


def test_noise_free_data_is_not_suspect():
    # The reference error is rounding noise; the floor keeps it from making
    # every draw look bad.
    x = np.logspace(-2.0, 2.0, 30)
    y = np.asarray(
        Zener().model_function(x, jnp.asarray(TRUE), TestMode.RELAXATION)
    ).real
    result = Zener().fit_bayesian(
        x, y, test_mode="relaxation", fit_check="warn", warm_start=True, **KW
    )
    assert result.fit_check.status == "ok", result.fit_check


def test_fitted_model_runs_no_extra_fit(monkeypatch):
    calls = []
    original = Zener.fit

    def counting(self, *a, **k):
        calls.append(1)
        return original(self, *a, **k)

    monkeypatch.setattr(Zener, "fit", counting)
    model = Zener()
    x, y = zener_data("relaxation")
    model.fit(x, y, test_mode="relaxation")
    result = model.fit_bayesian(x, y, test_mode="relaxation", fit_check="warn", **KW)
    assert len(calls) == 1
    assert result.fit_check.status == "ok"
    assert result.fit_check.reference_source == "fitted"


def test_failing_reference_fit_is_not_checked(monkeypatch):
    def broken(self, *a, **k):
        raise RuntimeError("no fit today")

    monkeypatch.setattr(Zener, "fit", broken)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = run(Zener(), "relaxation", fit_check="warn")
    assert result.fit_check.status == "not_checked"
    assert "reference fit failed" in result.fit_check.reason
    assert not [w for w in caught if "fit check" in str(w.message)]


def test_second_cold_call_still_gets_verdict():
    model = Zener()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first = run(model, "relaxation", fit_check="warn")
        second = run(model, "relaxation", fit_check="warn")
    assert first.fit_check.status == "suspect"
    assert second.fit_check.status == "suspect"
    assert model._bayesian_result is second


def test_warnings_as_errors_keep_result():
    model = Zener()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message=COLD_NOTICE)
        warnings.filterwarnings("ignore", message="Bayesian fit has questionable")
        with pytest.raises(RuntimeWarning, match="fit check"):
            run(model, "relaxation", fit_check="warn")
    stored = model._bayesian_result
    assert stored is not None and stored.fit_check.status == "suspect"


def test_warm_start_uses_warm_start_nuts_defaults():
    # Intended and pinned: a successful auto start samples with the settings
    # fit() followed by fit_bayesian() gets (bayesian.py, has_explicit_warm_start).
    model = Zener()
    result = run(model, "relaxation", fit_check="off", warm_start=True)
    kernel = result.mcmc.sampler
    assert kernel._target_accept_prob == 0.90
    assert kernel._max_tree_depth == 8
    cold = run(Zener(), "relaxation", fit_check="off").mcmc.sampler
    assert cold._target_accept_prob == 0.99


def _check_partial_initial_values(monkeypatch):
    seen = []
    original = BayesianMixin._build_warm_start_values

    def spy(self, **kw):
        seen.append(kw["initial_values"])
        return original(self, **kw)

    monkeypatch.setattr(BayesianMixin, "_build_warm_start_values", spy)
    result = run(
        Zener(),
        "relaxation",
        fit_check="off",
        warm_start=True,
        initial_values={"Ge": 1e5},
    )
    assert seen == [{"Ge": 1e5}]
    init = result.fit_check.init
    assert init.requested and not init.attempted
    assert "initial_values given" in init.note


def _check_start_outside_the_support():
    model = Zener()
    model.parameters["Ge"].prior = {"type": "uniform", "low": 1.0, "high": 10.0}
    result = run(model, "relaxation", fit_check="warn", warm_start=True)
    init = result.fit_check.init
    assert init.attempted and not init.applied
    assert "outside the sampler's support" in init.note
    assert result.fit_check.status == "not_checked"
    assert "outside the sampler's support" in result.fit_check.reason


def test_partial_initial_values_and_init_fallback(monkeypatch):
    _check_partial_initial_values(monkeypatch)
    _check_start_outside_the_support()


def test_data_gate_gives_not_checked_after_sampling():
    model = Zener()
    x, y = zener_data("relaxation")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = model.fit_bayesian(
            x[:3], y[:3], test_mode="relaxation", fit_check="warn", **KW
        )
    assert result.posterior_samples["Ge"].size == KW["num_samples"] * KW["num_chains"]
    assert result.fit_check.status == "not_checked"
    assert "free parameters" in result.fit_check.reason
    assert not [w for w in caught if "fit check" in str(w.message)]


def test_invalid_fit_check_value_raises_before_sampling():
    model = Zener()
    with pytest.raises(ValueError, match="fit_check"):
        run(model, "relaxation", fit_check="strict")
    assert model._bayesian_result is None


def test_default_is_off_and_old_call_unchanged():
    result = run(Zener(), "relaxation")
    assert result.fit_check.status == "off"


def _epm():
    m = LatticeEPM(L=4)
    t = np.array([0.0, 0.05, 0.5, 1.0])
    y = np.asarray(m.predict(t, test_mode="relaxation", gamma=0.5, smooth=True).y)
    return m, t, y, {"test_mode": "relaxation", "gamma": 0.5}


def _hl():
    m = HebraudLequeux()
    t = np.linspace(0.0, 0.03, 7)
    p = jnp.asarray([m.parameters.get_value(k) for k in m.parameters.keys()])
    m._fit_data_metadata = {"t_max": 0.03}
    y = np.asarray(m.model_function(t, p, test_mode="creep", sigma_applied=1.5))
    return m, t, y, {"test_mode": "creep", "sigma_applied": 1.5, "max_tree_depth": 3}


def _spp():
    gamma_0 = np.logspace(-2, 0, 8)
    kw = {"test_mode": TestMode.OSCILLATION, "yield_type": "static"}
    return SPPYieldStress(), gamma_0, 60.0 * gamma_0**0.7, kw


@pytest.mark.filterwarnings(
    "ignore:NUTS is starting without an NLSQ warm start:RuntimeWarning",
    "ignore:invalid value encountered in divide:RuntimeWarning",
)
@pytest.mark.parametrize("factory", [_epm, _hl, _spp], ids=["epm", "hl", "spp"])
def test_overrides_pass_options_through(factory):
    model, x, y, kw = factory()
    result = model.fit_bayesian(
        x,
        y,
        num_warmup=2,
        num_samples=2,
        num_chains=1,
        progress_bar=False,
        fit_check="off",
        **kw,
    )
    assert result.fit_check.status == "off"


# ---------------------------------------------------------------------------
# Fix round 1
# ---------------------------------------------------------------------------


def _spy_start(monkeypatch):
    seen = []
    original = BayesianMixin._build_warm_start_values

    def spy(self, **kw):
        seen.append(kw["initial_values"])
        return original(self, **kw)

    monkeypatch.setattr(BayesianMixin, "_build_warm_start_values", spy)
    return seen


def test_stale_snapshot_keeps_the_fitted_start(monkeypatch):
    # Fitted on one curve, sampled on another: the copy serves the reference
    # only and never replaces the fitted start.
    x, y = zener_data("relaxation")
    model = Zener().fit(x, y, test_mode="relaxation")
    fitted = values(model)
    seen = _spy_start(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = model.fit_bayesian(
            x,
            1.5 * y,
            test_mode="relaxation",
            fit_check="warn",
            warm_start=True,
            **KW,
        )
    assert seen == [fitted]
    init = result.fit_check.init
    assert init.requested and not init.applied
    assert "already fitted" in init.note
    assert result.fit_check.reference_source == "copy_fit"


def test_stale_snapshot_reference_copy_failure_does_not_claim_a_default_start(
    monkeypatch,
):
    x, y = zener_data("relaxation")
    model = Zener().fit(x, y, test_mode="relaxation")
    fitted = values(model)

    def broken(self, *a, **k):
        raise RuntimeError("no fit today")

    monkeypatch.setattr(Zener, "fit", broken)
    seen = _spy_start(monkeypatch)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = model.fit_bayesian(
            x,
            1.5 * y,
            test_mode="relaxation",
            fit_check="warn",
            warm_start=True,
            **KW,
        )
    assert seen == [fitted]
    assert result.fit_check.status == "not_checked"
    assert not [w for w in caught if "default start values" in str(w.message)]
    assert "default start values" not in (result.fit_check.init.note or "")


def test_app_marked_start_is_not_replaced_by_the_copy(monkeypatch):
    x, y = zener_data("relaxation")
    model = Zener()
    for name, v in {"Ge": 90.0, "Gm": 900.0, "eta": 900.0}.items():
        model.parameters.set_value(name, v)
    model._warm_start_applied = True
    seen = _spy_start(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = model.fit_bayesian(
            x, y, test_mode="relaxation", fit_check="warn", warm_start=True, **KW
        )
    assert seen == [None]  # no start from the copy, none invented
    init = result.fit_check.init
    assert not init.applied and "written onto the model" in init.note
    assert values(model) == {"Ge": 90.0, "Gm": 900.0, "eta": 900.0}


def test_failed_copy_under_warnings_as_errors_still_samples_cold(monkeypatch):
    def broken(self, *a, **k):
        raise RuntimeError("no fit today")

    monkeypatch.setattr(Zener, "fit", broken)
    model = Zener()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message="Bayesian fit has questionable")
        with pytest.raises(RuntimeWarning, match="warm start skipped"):
            run(model, "relaxation", fit_check="warn", warm_start=True)
    stored = model._bayesian_result  # sampled cold, stored before the warning
    assert stored is not None and stored.fit_check.status == "not_checked"
    init = stored.fit_check.init
    assert init.attempted and not init.applied
    assert "reference fit failed" in init.note


def test_clamped_start_is_not_reported_applied():
    # NLSQ pins Ge on its (finite) lower bound; the sampler starts just inside.
    model = Zener()
    model.parameters["Ge"].bounds = (150.0, 1e9)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = run(model, "relaxation", fit_check="off", warm_start=True)
    init = result.fit_check.init
    assert init.attempted and not init.applied
    assert "clamped" in init.note and "Ge" in init.note
    assert [w for w in caught if "clamped to the nearest valid bound" in str(w.message)]


def test_invalid_options_leave_protocol_state_untouched():
    x, y = np.logspace(-2, 0, 8), 60.0 * np.logspace(-2, 0, 8) ** 0.7
    spp = SPPYieldStress()
    assert spp._yield_type == "static"
    with pytest.raises(ValueError, match="fit_check"):
        spp.fit_bayesian(
            x, y, test_mode="oscillation", yield_type="dynamic", fit_check="strict"
        )
    assert spp._yield_type == "static"

    epm = LatticeEPM(L=4)
    with pytest.raises(ValueError, match="fit_check"):
        epm.fit_bayesian(
            np.array([0.0, 1.0]),
            np.array([1.0, 0.5]),
            test_mode="relaxation",
            gamma=0.7,
            fit_check="strict",
        )
    assert not hasattr(epm, "_cached_gamma")
    with pytest.raises(ValueError, match="warm_start"):
        Zener().fit_bayesian(x, y, warm_start="yes")


# ---------------------------------------------------------------------------
# Fix round 2
# ---------------------------------------------------------------------------


def test_all_zero_data_is_not_checked():
    x = np.logspace(-2.0, 2.0, 20)
    result = Zener().fit_bayesian(
        x,
        np.zeros_like(x),
        test_mode="relaxation",
        fit_check="warn",
        num_warmup=50,
        num_samples=50,
        num_chains=1,
        progress_bar=False,
    )
    assert result.fit_check.status == "not_checked"
    assert result.fit_check.reason == "data are identically zero"


def test_setup_failure_keeps_a_fitted_start_without_a_default_start_warning(
    monkeypatch,
):
    x, y = zener_data("relaxation")
    model = Zener().fit(x, y, test_mode="relaxation")
    fitted = values(model)

    def boom(self):
        raise RuntimeError("cannot copy")

    monkeypatch.setattr(Zener, "_fit_check_clone", boom)
    seen = _spy_start(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a default-start warning would abort
        warnings.filterwarnings("ignore", message="Bayesian fit has questionable")
        # the check's own failure is announced (see test_fit_check_error_flag)
        warnings.filterwarnings("ignore", category=FitCheckWarning)
        result = model.fit_bayesian(
            x, y, test_mode="relaxation", fit_check="warn", warm_start=True, **KW
        )
    assert seen == [fitted]
    assert result.fit_check.status == "not_checked"
    assert "setup failed" in result.fit_check.reason
    assert not result.fit_check.init.attempted
    assert "default start" not in (result.fit_check.init.note or "")


def test_setup_failure_keeps_a_caller_start_without_a_default_start_warning(
    monkeypatch,
):
    def boom(self):
        raise RuntimeError("cannot copy")

    monkeypatch.setattr(Zener, "_fit_check_clone", boom)
    seen = _spy_start(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message="Bayesian fit has questionable")
        # the check's own failure is announced (see test_fit_check_error_flag)
        warnings.filterwarnings("ignore", category=FitCheckWarning)
        result = run(
            Zener(),
            "relaxation",
            fit_check="warn",
            warm_start=True,
            initial_values={"Ge": 50.0},
        )
    assert seen == [{"Ge": 50.0}]
    assert result.fit_check.status == "not_checked"
    assert not result.fit_check.init.attempted


def test_uniform_retry_after_a_clamped_start_is_recorded(monkeypatch):
    original = BayesianMixin._build_warm_start_values

    def invalid_first_start(self, **kw):
        start = original(self, **kw)
        start["Gm"] = -1.0  # outside the support: NUTS cannot initialise here
        return start

    monkeypatch.setattr(BayesianMixin, "_build_warm_start_values", invalid_first_start)
    model = Zener()
    model.parameters["Ge"].bounds = (150.0, 1e9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run(model, "relaxation", fit_check="off", warm_start=True)
    init = result.fit_check.init
    assert init.attempted and not init.applied
    assert "clamped" in init.note and "uniform" in init.note


def test_positional_options_are_validated_before_protocol_state_changes():
    epm = LatticeEPM(L=4)
    x, y = np.array([0.0, 1.0]), np.array([1.0, 0.5])
    with pytest.raises(ValueError, match="fit_check"):
        epm.fit_bayesian(x, y, 2, 2, 1, None, "relaxation", 0, "strict", gamma=0.7)
    assert not hasattr(epm, "_cached_gamma")
    with pytest.raises(ValueError, match="warm_start"):
        epm.fit_bayesian(x, y, 2, 2, 1, None, "relaxation", 0, "off", "no", gamma=0.7)
    assert not hasattr(epm, "_cached_gamma")


def test_hl_traced_axis_with_a_changed_time_range_is_not_checked():
    from rheojax.core.fit_check import prepare

    model = HebraudLequeux()
    model._fit_data_metadata = {"t_max": 200.0}
    t = np.linspace(0.005, 0.1, 20)
    y = np.exp(-t)

    def go(**options):
        return prepare(
            model,
            X=t,
            y=y,
            test_mode="relaxation",
            protocol_kwargs={},
            likelihood_space="linear",
            units=None,
            initial_values=None,
            warm_start=False,
            fit_check="warn",
            sampler_options=options,
        )

    prep = go(jit_model_args=True)
    assert prep.skip_reason and "t_max" in prep.skip_reason
    assert "200" in prep.skip_reason
    model._fit_data_metadata = {"t_max": 0.1}
    assert (
        model._fit_check_unavailable(t, "relaxation", {"jit_model_args": True}) is None
    )
    assert model._fit_check_unavailable(t, "relaxation", {}) is None
    model._fit_data_metadata = {"t_max": 200.0}
    assert model._fit_check_unavailable(t, "relaxation", {}) is None  # concrete X
    assert (
        model._fit_check_unavailable(t, "oscillation", {"jit_model_args": True}) is None
    )


# ---------------------------------------------------------------------------
# Fix round 3
# ---------------------------------------------------------------------------


def test_guard_plans_the_start_with_checking_off(monkeypatch):
    # All-zero data cannot be checked: no reference-only copy for it, and the
    # guard stays the check reason.
    x, y = zener_data("relaxation")
    model = Zener().fit(x, y, test_mode="relaxation")
    fitted = values(model)
    calls = []
    original = Zener.fit

    def counting(self, *a, **k):
        calls.append(1)
        return original(self, *a, **k)

    monkeypatch.setattr(Zener, "fit", counting)
    seen = _spy_start(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = model.fit_bayesian(
            x,
            np.zeros_like(x),
            test_mode="relaxation",
            fit_check="warn",
            warm_start=True,
            num_warmup=50,
            num_samples=50,
            num_chains=1,
            progress_bar=False,
        )
    assert calls == []
    assert seen == [fitted]
    assert result.fit_check.status == "not_checked"
    assert result.fit_check.reason == "data are identically zero"


def test_guard_reason_survives_a_failed_automatic_start(monkeypatch):
    def broken(self, *a, **k):
        raise RuntimeError("no fit today")

    monkeypatch.setattr(Zener, "fit", broken)
    x = np.logspace(-2.0, 2.0, 20)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = Zener().fit_bayesian(
            x,
            np.zeros_like(x),
            test_mode="relaxation",
            fit_check="warn",
            warm_start=True,
            num_warmup=50,
            num_samples=50,
            num_chains=1,
            progress_bar=False,
        )
    assert result.fit_check.reason == "data are identically zero"
    init = result.fit_check.init
    assert init.attempted and not init.applied
    assert "reference fit failed" in init.note
    assert [w for w in caught if "warm start skipped" in str(w.message)]


def test_binding_errors_propagate_before_protocol_state_changes():
    epm = LatticeEPM(L=4)
    x, y = np.array([0.0, 1.0]), np.array([1.0, 0.5])
    with pytest.raises(TypeError):
        epm.fit_bayesian(x, y, 2, num_warmup=2, fit_check="strict", gamma=0.7)
    assert not hasattr(epm, "_cached_gamma")
    with pytest.raises(ValueError, match="fit_check"):  # bindable: the option wins
        epm.fit_bayesian(x, y, fit_check="strict", gamma=0.7)
    assert not hasattr(epm, "_cached_gamma")


def test_fully_fixed_model_has_no_start_to_drop(monkeypatch):
    def boom(self):
        raise RuntimeError("cannot copy")

    monkeypatch.setattr(Zener, "_fit_check_clone", boom)
    model = Zener()
    for name in model.parameters:
        model.parameters[name].fixed = True
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = run(model, "relaxation", fit_check="warn", warm_start=True)
    assert not [w for w in caught if "default start values" in str(w.message)]
    assert not result.fit_check.init.attempted
    assert result.fit_check.status == "not_checked"


# ---------------------------------------------------------------------------
# Fix round 4
# ---------------------------------------------------------------------------


def _boom_clone(monkeypatch, cls):
    def boom(self):
        raise RuntimeError("cannot copy")

    monkeypatch.setattr(cls, "_fit_check_clone", boom)


def test_setup_failure_keeps_the_zero_data_guard_reason(monkeypatch):
    _boom_clone(monkeypatch, Zener)
    x = np.logspace(-2.0, 2.0, 20)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = Zener().fit_bayesian(
            x,
            np.zeros_like(x),
            test_mode="relaxation",
            fit_check="warn",
            warm_start=True,
            num_warmup=50,
            num_samples=50,
            num_chains=1,
            progress_bar=False,
        )
    assert result.fit_check.reason == "data are identically zero"
    init = result.fit_check.init
    assert init.attempted and not init.applied
    assert "setup failed" in init.note and "cannot copy" in init.note
    assert [w for w in caught if "warm start skipped" in str(w.message)]


def test_setup_failure_keeps_the_hl_stale_axis_guard_reason(monkeypatch):
    from rheojax.core.fit_check import prepare

    _boom_clone(monkeypatch, HebraudLequeux)
    model = HebraudLequeux()
    model._fit_data_metadata = {"t_max": 200.0}
    t = np.linspace(0.005, 0.1, 20)
    prep = prepare(
        model,
        X=t,
        y=np.exp(-t),
        test_mode="relaxation",
        protocol_kwargs={},
        likelihood_space="linear",
        units=None,
        initial_values=None,
        warm_start=True,
        fit_check="warn",
        sampler_options={"jit_model_args": True},
    )
    assert prep.skip_reason and "t_max" in prep.skip_reason
    assert "setup failed" in (prep.init.note or "")
    assert prep.warnings


def test_guard_free_setup_failure_keeps_the_setup_reason(monkeypatch):
    _boom_clone(monkeypatch, Zener)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run(Zener(), "relaxation", fit_check="warn", warm_start=True)
    assert result.fit_check.status == "not_checked"
    assert result.fit_check.reason.startswith("fit check setup failed")
    assert "cannot copy" in result.fit_check.reason


# --- GeneralizedMaxwell reference fit keeps the sampler's modes ------------


def _single_mode_relaxation():
    t = np.logspace(-2.0, 2.0, 40)
    y = 10.0 + 1000.0 * np.exp(-t / 0.5)
    return t, y * (1 + 0.005 * np.random.default_rng(1).standard_normal(t.size))


def test_gmm_reference_fit_keeps_the_modes_the_public_fit_would_drop(monkeypatch):
    from rheojax.models import GeneralizedMaxwell

    t, y = _single_mode_relaxation()
    public = GeneralizedMaxwell(n_modes=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        public.fit(t, y, test_mode="relaxation")
    assert public._n_modes < 3  # precondition: the default reduces modes here

    seen = []
    original = GeneralizedMaxwell._fit

    def spy(self, *a, **k):
        seen.append(k.get("optimization_factor", "default"))
        return original(self, *a, **k)

    monkeypatch.setattr(GeneralizedMaxwell, "_fit", spy)
    model = GeneralizedMaxwell(n_modes=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = model.fit_bayesian(
            t,
            y,
            test_mode="relaxation",
            fit_check="warn",
            num_warmup=50,
            num_samples=50,
            num_chains=1,
            progress_bar=False,
        )
    check = result.fit_check
    assert check.status in ("ok", "suspect"), check.reason
    assert check.reference_source == "copy_fit"
    assert seen == [None]  # only the internal reference fit, never NUTS
    assert model._n_modes == 3


# ---------------------------------------------------------------------------
# A failure of the check itself is visible; an abstention is not
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fit_check", ["warn", "raise"])
def test_internal_failure_is_flagged_and_warns(fit_check):
    import threading

    model = Zener()
    model._lock = threading.Lock()  # cannot be copied: the check's setup fails
    x, y = zener_data("relaxation")
    with pytest.warns(FitCheckWarning, match="could not run") as caught:
        result = model.fit_bayesian(
            x,
            y,
            test_mode="relaxation",
            fit_check=fit_check,
            warm_start=False,
            initial_values=dict(zip(("Ge", "Gm", "eta"), TRUE)),
            **KW,
        )
    assert sum(issubclass(w.category, FitCheckWarning) for w in caught) == 1
    assert result.fit_check.status == "not_checked"
    assert result.fit_check.error is True
    assert model._bayesian_result is result  # stored before the warning


def test_internal_failure_is_silent_when_off():
    import threading

    model = Zener()
    model._lock = threading.Lock()
    x, y = zener_data("relaxation")
    with warnings.catch_warnings():
        warnings.simplefilter("error", FitCheckWarning)
        result = model.fit_bayesian(
            x,
            y,
            test_mode="relaxation",
            fit_check="off",
            initial_values=dict(zip(("Ge", "Gm", "eta"), TRUE)),
            **KW,
        )
    assert result.fit_check.status == "off"
    assert result.fit_check.error is False


def test_deliberate_abstention_is_not_an_error_and_does_not_warn():
    x = np.logspace(-2.0, 2.0, 20)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FitCheckWarning)
        result = Zener().fit_bayesian(
            x,
            np.zeros_like(x),
            test_mode="relaxation",
            fit_check="warn",
            num_warmup=50,
            num_samples=50,
            num_chains=1,
            progress_bar=False,
        )
    assert result.fit_check.status == "not_checked"
    assert result.fit_check.error is False


def test_error_flag_survives_transport():
    from rheojax.core.bayesian_result import BayesianResult
    from rheojax.core.fit_check import FitCheck

    result = Zener().fit_bayesian(
        np.logspace(-2.0, 2.0, 12),
        np.zeros(12),
        test_mode="relaxation",
        fit_check="warn",
        num_warmup=20,
        num_samples=20,
        num_chains=1,
        progress_bar=False,
    )
    result.fit_check = FitCheck(status="not_checked", reason="boom", error=True)
    assert BayesianResult.from_transport(result.to_transport()).fit_check.error is True
    payload = result.to_transport()
    del payload["fit_check"]["error"]  # a payload written before the field
    assert BayesianResult.from_transport(payload).fit_check.error is False
