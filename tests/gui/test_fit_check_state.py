"""The app carries the core fit-check verdict through state, the sampling path,
the project file and the diagnostics tab (Task 8 of the fit-check plan)."""

from __future__ import annotations

import dataclasses
import json
import os
import zipfile
from datetime import datetime

import numpy as np
import pytest

pytest.importorskip("PySide6")

import rheojax.models  # noqa: F401
from rheojax.core.data import RheoData
from rheojax.core.fit_check import FitCheck, InitProvenance
from rheojax.gui.foundation.project_codec import load_project_v2, save_project_v2
from rheojax.gui.foundation.state import AppState, BayesianResult, FitState
from rheojax.gui.jobs.process_adapter import bayesian_result_from_dict
from rheojax.gui.services.bayesian_service import BayesianService
from rheojax.gui.workspace.fit.step5_visualize import VisualizeStep

_SUSPECT = FitCheck(
    status="suspect",
    reason="samples are further from the data than the reference fit",
    bad_fraction=0.8,
    draws_scored=40,
    sample_error={"real": 2.0},
    reference_error={"real": 0.1},
    reference_source="caller_values",
    init=InitProvenance(requested=True, attempted=True, applied=True, note="n"),
)


def _result_kwargs() -> dict:
    return dict(
        model_name="maxwell",
        dataset_id="d1",
        posterior_samples=None,
        summary=None,
        r_hat={},
        ess={},
        divergences=0,
        credible_intervals={},
        mcmc_time=0.0,
        timestamp=datetime.now(),
    )


def test_state_field_defaults_none():
    r = BayesianResult(**_result_kwargs())
    assert r.fit_check is None
    # last field: positional construction elsewhere keeps working
    assert dataclasses.fields(BayesianResult)[-1].name == "fit_check"
    assert BayesianResult(**_result_kwargs(), fit_check={"status": "ok"}).fit_check == {
        "status": "ok"
    }


def _nuts_dict(**extra) -> dict:
    return {
        "model_name": "maxwell",
        "dataset_id": "d1",
        "posterior_samples": {"G0": np.array([1.0, 2.0])},
        "r_hat": {"G0": 1.0},
        "ess": {"G0": 100.0},
        "divergences": 0,
        "num_chains": 1,
        **extra,
    }


def _save_load(tmp_path, nuts_result):
    state = AppState()
    state.fit = FitState(protocol="relaxation", model_key="maxwell")
    state.fit.nuts_result = nuts_result
    path = tmp_path / "p.rheojax"
    save_project_v2(state, path)
    return path, load_project_v2(path)


def test_codec_round_trip_with_and_without_fit_check(tmp_path):
    verdict = dataclasses.asdict(_SUSPECT)
    path, loaded = _save_load(tmp_path, _nuts_dict(fit_check=verdict))
    assert loaded.fit.nuts_result["fit_check"] == verdict
    assert bayesian_result_from_dict(loaded.fit.nuts_result).fit_check == verdict

    # A project saved before this change has no "fit_check" key (fixture dict).
    legacy = _nuts_dict()
    assert "fit_check" not in legacy
    path, loaded = _save_load(tmp_path, legacy)
    assert "fit_check" not in loaded.fit.nuts_result
    assert bayesian_result_from_dict(loaded.fit.nuts_result).fit_check is None
    with zipfile.ZipFile(path) as zf:  # the archive itself carries no such key
        assert "fit_check" not in json.dumps(json.loads(zf.read("fit.json")))

    # A core result whose fit check was off / not produced carries None.
    _, loaded = _save_load(tmp_path, _nuts_dict(fit_check=None))
    assert bayesian_result_from_dict(loaded.fit.nuts_result).fit_check is None


_X = np.linspace(0.01, 1.0, 12)
_Y = 1.0e3 * np.exp(-_X / 0.5)


def _relaxation(y=_Y) -> RheoData:
    return RheoData(x=_X, y=y, metadata={"test_mode": "relaxation"}, validate=False)


def _nlsq_payload() -> dict:
    """What the NLSQ subprocess hands to the NUTS step (real fit, real snapshot)."""
    import queue
    import threading

    from rheojax.gui.jobs.subprocess_fit import run_fit_isolated

    return run_fit_isolated(
        "maxwell",
        _X,
        _Y,
        test_mode="relaxation",
        initial_params={},
        options={},
        progress_queue=queue.Queue(),
        cancel_event=threading.Event(),
    )


def _sample(fit_reference, *, data=None, warm_start=None, **kwargs):
    return BayesianService().run_mcmc(
        "maxwell",
        data or _relaxation(),
        num_warmup=10,
        num_samples=10,
        num_chains=1,
        max_tree_depth=3,
        warm_start=_NLSQ["parameters"] if warm_start is None else warm_start,
        test_mode="relaxation",
        fit_reference=fit_reference,
        **kwargs,
    )


def _count_fits(monkeypatch) -> dict:
    from rheojax.models.classical.maxwell import Maxwell

    calls = {"fit": 0}
    original = Maxwell.fit

    def counting_fit(self, *a, **k):
        calls["fit"] += 1
        return original(self, *a, **k)

    monkeypatch.setattr(Maxwell, "fit", counting_fit)
    return calls


_NLSQ: dict = {}


@pytest.fixture(scope="module", autouse=True)
def _nlsq_snapshot():
    global _NLSQ
    _NLSQ = _nlsq_payload()
    yield


def test_nlsq_payload_carries_the_fit_time_snapshot():
    ref = _NLSQ["fit_reference"]
    assert set(ref) == {"values", "key", "source", "converged"}
    assert ref["source"] == "fitted"
    assert ref["converged"] in (True, None)
    assert ref["values"] == pytest.approx(_NLSQ["parameters"])
    assert ref["key"] == _NLSQ["metadata"]["fit_reference"]["key"]


def test_service_attaches_snapshot_with_warm_start(monkeypatch):
    if os.environ.get("RHEOJAX_SKIP_MCMC"):
        pytest.skip("MCMC disabled via env")
    calls = _count_fits(monkeypatch)
    result = _sample(_NLSQ["fit_reference"])
    # The transported fit-time reference is accepted: no second fit.
    assert calls["fit"] == 0
    assert result.fit_check is not None
    assert result.fit_check["reference_source"] == "caller_values"
    assert result.fit_check["status"] in ("ok", "suspect")
    assert isinstance(result.fit_check["init"], dict)


def test_service_without_fit_reference_fits_a_copy(monkeypatch):
    # Complete start values alone no longer stand for a reference: nothing says
    # what data or fit they came from.
    if os.environ.get("RHEOJAX_SKIP_MCMC"):
        pytest.skip("MCMC disabled via env")
    calls = _count_fits(monkeypatch)
    result = _sample(None)
    assert calls["fit"] == 1
    assert result.fit_check["reference_source"] == "copy_fit"


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"data": _relaxation(_Y * 1.5)}, id="other-observations"),
        pytest.param(
            {"param_bounds": {"G0": (1.0, 5.0e3), "eta": (1.0, 1.0e6)}},
            id="changed-bounds",
        ),
    ],
)
def test_reference_from_another_problem_is_not_reused(monkeypatch, change):
    if os.environ.get("RHEOJAX_SKIP_MCMC"):
        pytest.skip("MCMC disabled via env")
    calls = _count_fits(monkeypatch)
    result = _sample(_NLSQ["fit_reference"], **change)
    assert calls["fit"] == 1  # the core's mismatch policy: fit a copy
    assert result.fit_check["reference_source"] == "copy_fit"
    assert result.posterior_samples


def test_unconverged_reference_is_not_checked_and_keeps_the_posterior(monkeypatch):
    if os.environ.get("RHEOJAX_SKIP_MCMC"):
        pytest.skip("MCMC disabled via env")
    calls = _count_fits(monkeypatch)
    ref = {**_NLSQ["fit_reference"], "converged": False}
    result = _sample(ref)
    assert calls["fit"] == 0
    assert result.fit_check["status"] == "not_checked"
    assert result.fit_check["reason"] == "reference fit did not converge"
    assert result.posterior_samples


def test_malformed_fit_reference_is_ignored(monkeypatch):
    if os.environ.get("RHEOJAX_SKIP_MCMC"):
        pytest.skip("MCMC disabled via env")
    calls = _count_fits(monkeypatch)
    result = _sample({"key": "x"})  # not a FitReference payload
    assert calls["fit"] == 1
    assert result.posterior_samples


@pytest.fixture
def forced_suspect(monkeypatch):
    """The verdict of the next sampling calls is ``_SUSPECT``, whatever the draws.

    A 10-draw NUTS run is not reliably suspect; these tests are about what the
    service does with a suspect verdict, not about the check's statistics.
    """
    monkeypatch.setattr("rheojax.core.fit_check.finish_check", lambda *a, **k: _SUSPECT)


def _fit_check_warning():
    from rheojax.core.fit_check import FitCheckWarning

    return FitCheckWarning


def test_fit_check_warning_is_a_runtime_warning_and_is_what_core_emits(
    forced_suspect,
):
    if os.environ.get("RHEOJAX_SKIP_MCMC"):
        pytest.skip("MCMC disabled via env")
    import warnings

    cls = _fit_check_warning()
    assert issubclass(cls, RuntimeWarning)
    # Existing expectations (RuntimeWarning, message) keep holding.
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        first = _sample(_NLSQ["fit_reference"])
    assert first.fit_check["status"] == "suspect"
    ours = [w for w in seen if "fit check" in str(w.message)]
    assert ours and all(type(w.message) is cls for w in ours)
    assert all(issubclass(w.category, RuntimeWarning) for w in ours)


@pytest.mark.parametrize("blanket", [False, True], ids=["category", "blanket-error"])
def test_suspect_warning_promoted_to_error_keeps_the_result(blanket, forced_suspect):
    if os.environ.get("RHEOJAX_SKIP_MCMC"):
        pytest.skip("MCMC disabled via env")
    import warnings

    ref = _NLSQ["fit_reference"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert _sample(ref).fit_check["status"] == "suspect"
    before = list(warnings.filters)
    with warnings.catch_warnings():
        if blanket:
            warnings.simplefilter("error")  # PYTHONWARNINGS=error
            # Raised by core's sampler before any result exists (out of scope
            # here); everything else, fit-check warning included, is an error.
            warnings.filterwarnings(
                "ignore", message="Bayesian fit has questionable convergence"
            )
        else:
            warnings.simplefilter("error", _fit_check_warning())
        inside = list(warnings.filters)
        again = _sample(ref)
        assert list(warnings.filters) == inside  # the service never touches them
    assert warnings.filters == before
    assert again.fit_check["status"] == "suspect"
    assert again.posterior_samples


def test_overlapping_calls_with_and_without_the_error_filter_both_return(
    forced_suspect,
):
    """Thread A holds a promoting filter open while thread B runs a whole call
    and A then runs its own; the service leaves the filters alone, so neither
    call loses its result and the filters end where they started. (The
    sampling itself is serialized: NumPyro's handler stack is process-global.)"""
    if os.environ.get("RHEOJAX_SKIP_MCMC"):
        pytest.skip("MCMC disabled via env")
    import threading
    import warnings

    ref = _NLSQ["fit_reference"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert _sample(ref).fit_check["status"] == "suspect"
    entered, b_done = threading.Event(), threading.Event()
    out: dict = {}

    def thread_a():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", _fit_check_warning())
                entered.set()
                b_done.wait(timeout=300)
                out["a"] = _sample(ref)
        except BaseException as exc:  # noqa: BLE001 - reported below
            out["a"] = exc
            entered.set()

    def thread_b():
        try:
            entered.wait(timeout=60)
            out["b"] = _sample(ref)
        except BaseException as exc:  # noqa: BLE001 - reported below
            out["b"] = exc
        finally:
            b_done.set()

    before = list(warnings.filters)
    threads = [threading.Thread(target=thread_a), threading.Thread(target=thread_b)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=300)
    for name in ("a", "b"):
        assert not isinstance(out[name], BaseException), out[name]
        assert out[name].fit_check["status"] == "suspect"
        assert out[name].posterior_samples
    assert warnings.filters == before
    # Other categories keep following whoever set the policy.
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with pytest.raises(UserWarning):
            warnings.warn("unrelated", UserWarning)


@pytest.mark.parametrize(
    "converged",
    ["false", "true", "", 0, 1, np.array([False]), np.bool_(False), [False]],
    ids=lambda v: f"{type(v).__name__}-{v!r}",
)
def test_malformed_convergence_flag_attaches_no_reference(monkeypatch, converged):
    if os.environ.get("RHEOJAX_SKIP_MCMC"):
        pytest.skip("MCMC disabled via env")
    calls = _count_fits(monkeypatch)
    ref = {**_NLSQ["fit_reference"], "converged": converged}
    result = _sample(ref)  # same key and values as the real snapshot
    assert calls["fit"] == 1  # the core fits a copy; nothing is trusted
    assert result.fit_check["reference_source"] == "copy_fit"
    assert result.posterior_samples


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: {**r, "key": 7},
        lambda r: {**r, "values": ["G0"]},
        lambda r: {**r, "values": {**r["values"], "G0": "1.0"}},
        lambda r: {**r, "values": {**r["values"], "G0": float("nan")}},
        lambda r: {**r, "values": {**r["values"], "G0": True}},
        lambda r: {k: v for k, v in r.items() if k != "converged"},
        lambda r: [r],
    ],
    ids=[
        "key-int",
        "values-list",
        "value-str",
        "value-nan",
        "value-bool",
        "no-converged",
        "not-a-mapping",
    ],
)
def test_malformed_snapshot_fields_attach_no_reference(monkeypatch, mutate):
    if os.environ.get("RHEOJAX_SKIP_MCMC"):
        pytest.skip("MCMC disabled via env")
    calls = _count_fits(monkeypatch)
    result = _sample(mutate(_NLSQ["fit_reference"]))
    assert calls["fit"] == 1
    assert result.fit_check["reference_source"] == "copy_fit"


@pytest.mark.parametrize(
    ("converged", "fits", "status", "source"),
    [
        (True, 0, "ok_or_suspect", "caller_values"),
        (None, 0, "ok_or_suspect", "caller_values"),
        (False, 0, "not_checked", "caller_values"),
    ],
)
def test_valid_convergence_flags_keep_their_behaviour(
    monkeypatch, converged, fits, status, source
):
    if os.environ.get("RHEOJAX_SKIP_MCMC"):
        pytest.skip("MCMC disabled via env")
    calls = _count_fits(monkeypatch)
    result = _sample({**_NLSQ["fit_reference"], "converged": converged})
    assert calls["fit"] == fits
    if status == "not_checked":
        assert result.fit_check["status"] == "not_checked"
    else:
        assert result.fit_check["status"] in ("ok", "suspect")
        assert result.fit_check["reference_source"] == source


def test_epm_alias_protocol_reuses_the_fit_time_reference():
    """EPM resolves ``sigma_applied``/``stress`` itself before the core keys the
    check; the transported fit-time key must match through either alias, and a
    different stress is another problem (copy fit)."""
    if os.environ.get("RHEOJAX_SKIP_MCMC"):
        pytest.skip("MCMC disabled via env")
    from rheojax.models import LatticeEPM

    t = np.linspace(0.5, 5.0, 8)
    y = np.full(8, 0.5)
    fitted = LatticeEPM(L=8, dt=0.1)
    # The snapshot ModelService exports, made on the model directly (the
    # service's post-fit predict step does not handle EPM creep yet).
    fitted.fit(t, y, test_mode="creep", sigma_applied=0.5, max_iter=3)
    ref = fitted._fit_reference
    payload = {
        "values": dict(ref.values),
        "key": ref.key,
        "source": ref.source,
        "converged": ref.converged,
    }
    calls = {"fit": 0}
    original = LatticeEPM.fit

    def counting_fit(self, *a, **k):
        calls["fit"] += 1
        return original(self, *a, **k)

    LatticeEPM.fit = counting_fit
    try:

        def sample(**protocol):
            return BayesianService().run_mcmc(
                "lattice_epm",
                RheoData(x=t, y=y, initial_test_mode="creep", metadata={}),
                num_warmup=2,
                num_samples=2,
                num_chains=1,
                warm_start=payload["values"],
                test_mode="creep",
                model_config={"L": 8, "dt": 0.1},
                fit_reference=payload,
                **protocol,
            )

        for alias in ({"sigma_applied": 0.5}, {"stress": 0.5}):
            assert sample(**alias).fit_check["reference_source"] == "caller_values"
            assert calls["fit"] == 0
        other = sample(sigma_applied=0.9)
        assert other.fit_check["reference_source"] == "copy_fit"
        assert calls["fit"] == 1
    finally:
        LatticeEPM.fit = original


def test_fit_reference_reaches_run_mcmc_through_the_nuts_subprocess_body(monkeypatch):
    import queue

    from rheojax.gui.jobs import subprocess_bayesian as sb

    seen = {}

    class _Stop(Exception):
        pass

    def fake_run_mcmc(self, **kwargs):
        seen.update(kwargs)
        raise _Stop

    monkeypatch.setattr(BayesianService, "run_mcmc", fake_run_mcmc)
    ref = _NLSQ["fit_reference"]
    with pytest.raises(_Stop):
        sb._run_bayesian_body(
            "maxwell",
            _X,
            _Y,
            "relaxation",
            1,
            1,
            1,
            _NLSQ["parameters"],
            {},
            0,
            queue.Queue(),
            None,
            fit_reference=ref,
        )
    assert seen["fit_reference"] == ref


def _step_with(qtbot, fit_check):
    st = FitState(
        nlsq_result={"params": {"a": 1.0}, "r_squared": 0.9},
        nuts_result=_nuts_dict(
            fit_check=fit_check,
            verdict={"converged": True, "reasons": []},
        ),
    )
    step = VisualizeStep(st)
    qtbot.addWidget(step)
    return step


def test_suspect_line_shown(qtbot):
    step = _step_with(qtbot, dataclasses.asdict(_SUSPECT))
    text = step.fit_check_line_text()
    assert "fit check" in text and _SUSPECT.reason in text
    assert not step._fit_check_label.isHidden()
    assert step._fit_check_label.text() == text


@pytest.mark.parametrize(
    "fit_check",
    [
        None,
        dataclasses.asdict(FitCheck(status="ok", bad_fraction=0.0, draws_scored=10)),
        dataclasses.asdict(FitCheck(status="not_checked", reason="no free parameter")),
        dataclasses.asdict(FitCheck(status="off")),
    ],
    ids=["none", "ok", "not_checked", "off"],
)
def test_no_suspect_line_unless_suspect(qtbot, fit_check):
    step = _step_with(qtbot, fit_check)
    assert step.fit_check_line_text() == ""
    assert step._fit_check_label.isHidden()


def test_internal_failure_line_shown(qtbot):
    failed = FitCheck(status="not_checked", reason="setup blew up", error=True)
    step = _step_with(qtbot, dataclasses.asdict(failed))
    text = step.fit_check_line_text()
    assert "failed to run" in text and "setup blew up" in text
    assert not step._fit_check_label.isHidden()


def test_suspect_line_hides_when_next_result_is_clean(qtbot):
    step = _step_with(qtbot, dataclasses.asdict(_SUSPECT))
    assert not step._fit_check_label.isHidden()
    step._state.nuts_result = _nuts_dict(verdict={"converged": True, "reasons": []})
    step.refresh()
    assert step._fit_check_label.isHidden()


@pytest.mark.parametrize("with_reference", [True, False])
def test_sample_fn_forwards_the_nlsq_snapshot(monkeypatch, with_reference):
    """NLSQ result -> NUTS sampler call: the snapshot is forwarded when the NLSQ
    result carries one and omitted (old project) when it does not."""
    from rheojax.gui.foundation.library import DatasetLibrary
    from rheojax.gui.workspace.fit.fit_controller import _make_sample_fn

    seen = {}

    def fake_run_bayesian_isolated(*args, **kwargs):
        seen.update(kwargs)
        return {"posterior_samples": {}}

    monkeypatch.setattr(
        "rheojax.gui.workspace.fit.fit_controller.run_bayesian_isolated",
        fake_run_bayesian_isolated,
    )
    lib = DatasetLibrary()
    lib.store_payload("d1", _relaxation())
    ref = {"values": {"G0": 1.0}, "key": "k", "source": "fitted", "converged": True}
    st = FitState(
        protocol="relaxation",
        model_key="maxwell",
        data_ref="d1",
        nlsq_result={
            "params": {"G0": 1.0},
            **({"fit_reference": ref} if with_reference else {}),
        },
    )
    _make_sample_fn(lib, st)({}, {"G0": 1.0}, {})
    assert ("fit_reference" in seen) is with_reference
    if with_reference:
        assert seen["fit_reference"] == ref


# -- round 3: payload truthiness at the hops, parameter coverage ---------------

_ARRAY_PAYLOAD = np.array([1.0, 2.0])  # e.g. restored by the project codec


def test_sample_fn_forwards_a_multi_element_array_untouched(monkeypatch):
    from rheojax.gui.foundation.library import DatasetLibrary
    from rheojax.gui.workspace.fit.fit_controller import _make_sample_fn

    seen = {}
    monkeypatch.setattr(
        "rheojax.gui.workspace.fit.fit_controller.run_bayesian_isolated",
        lambda *a, **k: seen.update(k) or {"posterior_samples": {}},
    )
    lib = DatasetLibrary()
    lib.store_payload("d1", _relaxation())
    st = FitState(
        protocol="relaxation",
        model_key="maxwell",
        data_ref="d1",
        nlsq_result={"params": {"G0": 1.0}, "fit_reference": _ARRAY_PAYLOAD},
    )
    _make_sample_fn(lib, st)({}, {"G0": 1.0}, {})  # no ValueError on truthiness
    assert seen["fit_reference"] is _ARRAY_PAYLOAD


def test_subprocess_body_forwards_a_multi_element_array_untouched(monkeypatch):
    import queue

    from rheojax.gui.jobs import subprocess_bayesian as sb

    seen = {}

    def fake_run_mcmc(self, **kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop")

    monkeypatch.setattr(BayesianService, "run_mcmc", fake_run_mcmc)
    with pytest.raises(RuntimeError, match="stop"):
        sb._run_bayesian_body(
            "maxwell", _X, _Y, "relaxation", 1, 1, 1, None, {}, 0,
            queue.Queue(), None, fit_reference=_ARRAY_PAYLOAD,
        )  # fmt: skip
    assert seen["fit_reference"] is _ARRAY_PAYLOAD


def test_thread_worker_forwards_a_multi_element_array_untouched(monkeypatch):
    from rheojax.gui.jobs.bayesian_worker import BayesianWorker

    seen = {}

    def fake_run_mcmc(self, *args, **kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop")

    monkeypatch.setattr(BayesianService, "run_mcmc", fake_run_mcmc)
    worker = BayesianWorker(
        model_name="maxwell",
        data=_relaxation(),
        num_warmup=1,
        num_samples=1,
        num_chains=1,
        fit_reference=_ARRAY_PAYLOAD,
    )
    worker.run()  # the stop is reported through the error signal
    assert seen["fit_reference"] is _ARRAY_PAYLOAD


def test_array_payload_reaches_the_service_and_falls_back_to_a_copy_fit(monkeypatch):
    if os.environ.get("RHEOJAX_SKIP_MCMC"):
        pytest.skip("MCMC disabled via env")
    calls = _count_fits(monkeypatch)
    result = _sample(_ARRAY_PAYLOAD)
    assert calls["fit"] == 1
    assert result.fit_check["reference_source"] == "copy_fit"


@pytest.mark.parametrize(
    "values",
    [
        pytest.param({}, id="empty"),
        pytest.param({"G0": 1.0e3}, id="subset"),
        pytest.param({"G0": 1.0e3, "eta": 5.0e2, "extra": 1.0}, id="superset"),
        pytest.param({"G0": 1.0e3, "tau": 5.0e2}, id="wrong-name"),
    ],
)
def test_incomplete_parameter_map_with_a_false_flag_is_a_copy_fit(monkeypatch, values):
    # The core reads the failure flag before comparing parameter names, so an
    # unfiltered snapshot would read "not_checked" instead of fitting a copy.
    if os.environ.get("RHEOJAX_SKIP_MCMC"):
        pytest.skip("MCMC disabled via env")
    calls = _count_fits(monkeypatch)
    ref = {**_NLSQ["fit_reference"], "values": values, "converged": False}
    result = _sample(ref)
    assert calls["fit"] == 1
    assert result.fit_check["reference_source"] == "copy_fit"
    assert result.fit_check["status"] != "not_checked" or (
        result.fit_check["reason"] != "reference fit did not converge"
    )


def test_epm_snapshot_from_another_lattice_is_not_reused():
    """An L=8 fit-time snapshot is a reference for L=8 only: an L=16 sampler
    fits a copy instead of accepting it."""
    if os.environ.get("RHEOJAX_SKIP_MCMC"):
        pytest.skip("MCMC disabled via env")
    from rheojax.models import LatticeEPM

    t = np.linspace(0.5, 5.0, 8)
    y = np.full(8, 0.5)
    fitted = LatticeEPM(L=8, dt=0.1)
    fitted.fit(t, y, test_mode="creep", sigma_applied=0.5, max_iter=3)
    ref = fitted._fit_reference
    payload = {
        "values": dict(ref.values),
        "key": ref.key,
        "source": ref.source,
        "converged": ref.converged,
    }

    def sample(L):
        return BayesianService().run_mcmc(
            "lattice_epm",
            RheoData(x=t, y=y, initial_test_mode="creep", metadata={}),
            num_warmup=2,
            num_samples=2,
            num_chains=1,
            warm_start=payload["values"],
            test_mode="creep",
            model_config={"L": L, "dt": 0.1},
            fit_reference=payload,
            sigma_applied=0.5,
        )

    assert sample(8).fit_check["reference_source"] == "caller_values"
    assert sample(16).fit_check["reference_source"] == "copy_fit"
