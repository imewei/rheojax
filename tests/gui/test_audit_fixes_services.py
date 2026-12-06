"""Regression tests for the GUI audit batch (jobs/services layer)."""

from __future__ import annotations

import contextlib
import pickle  # nosec B403

import numpy as np
import pytest

pytest.importorskip("PySide6")

import rheojax.models  # noqa: F401  (registers models)
from rheojax.core.data import RheoData
from rheojax.core.registry import ModelRegistry
from rheojax.gui.jobs import process_adapter
from rheojax.gui.jobs.subprocess_fit import _state_to_numpy
from rheojax.gui.services.bayesian_service import BayesianService
from rheojax.gui.services.model_service import PROTOCOL_KWARGS, ModelService


def test_state_to_numpy_converts_arrays_and_drops_unpicklable():
    import jax.numpy as jnp

    state = {
        "_prony_times": jnp.arange(3.0),
        "_gamma_0": 0.05,
        "_fit_data_metadata": {"gamma0": 0.05},
        "_bad": object(),
    }
    out = _state_to_numpy(state)
    assert isinstance(out["_prony_times"], np.ndarray)
    assert out["_gamma_0"] == 0.05
    assert "_bad" not in out
    pickle.dumps(out)
    assert _state_to_numpy(None) is None and _state_to_numpy({}) is None


def test_run_fit_isolated_returns_fitted_model_state_top_level():
    """NLSQ's protocol state (HL here) must survive the subprocess boundary."""
    import multiprocessing as mp

    from rheojax.gui.jobs.subprocess_fit import run_fit_isolated

    t = np.logspace(-1, 1, 20)
    res = run_fit_isolated(
        "hebraud_lequeux",
        t,
        100.0 * np.exp(-t / 2.0),
        "relaxation",
        {},
        {"max_iter": 10},
        mp.Queue(),
        mp.Event(),
        metadata={"gamma0": 0.05},
    )
    assert res["success"]
    state = res["fitted_model_state"]
    assert state and "_fit_data_metadata" in state
    pickle.dumps(state)


def test_model_service_user_widened_bounds_accept_out_of_default_value():
    t = np.logspace(-2, 1, 15)
    data = RheoData(x=t, y=5e9 * np.exp(-t / 1.0), initial_test_mode="relaxation")
    res = ModelService().fit(
        "maxwell",
        data,
        params={
            "G0": {"value": 5e9, "bounds": (1.0, 1e10), "fixed": False},
            "eta": {"value": 5e9, "bounds": (1e-6, 1e12), "fixed": False},
        },
        test_mode="relaxation",
        max_iter=5,
    )
    assert res.success, res.message


def _capture_fit_bayesian(monkeypatch):
    cls = type(ModelRegistry.create("maxwell"))
    seen: dict = {}

    def _fake(self, *_args, **kwargs):
        seen["bounds"] = {n: p.bounds for n, p in dict(self.parameters).items()}
        seen["prior"] = {n: p.prior for n, p in dict(self.parameters).items()}
        seen["kwargs"] = kwargs
        raise RuntimeError("stop after capture")

    monkeypatch.setattr(cls, "fit_bayesian", _fake)
    return seen


def test_bayesian_service_honours_user_bounds_fixed_and_protocol_kwargs(monkeypatch):
    seen = _capture_fit_bayesian(monkeypatch)
    data = RheoData(
        x=np.array([0.1, 1.0, 10.0]),
        y=np.array([100.0, 50.0, 10.0]),
        initial_test_mode="relaxation",
        metadata={"T": 300.0, "t_max": 5.0, "n_harmonics": 3},
    )
    with contextlib.suppress(Exception):
        BayesianService().run_mcmc(
            "maxwell",
            data,
            num_warmup=1,
            num_samples=1,
            num_chains=1,
            warm_start={"G0": 5e9, "eta": 2.0},
            test_mode="relaxation",
            custom_priors={
                "G0": {"type": "lognormal", "loc": 1.0, "scale": 1.0},
                "eta": {"type": "lognormal", "loc": 1.0, "scale": 1.0},
            },
            param_bounds={"G0": (1.0, 1e10), "eta": (2.0, 2.0)},
        )
    assert seen["bounds"]["G0"] == (1.0, 1e10)
    assert seen["bounds"]["eta"] == (2.0, 2.0)
    assert seen["prior"]["G0"] is not None  # user prior kept
    assert seen["prior"]["eta"] is None  # fixed -> constant, no prior
    # NLSQ-only keys must not reach fit_bayesian (-> NUTS.__init__ TypeError).
    for key in ("T", "t_max", "n_harmonics"):
        assert key not in seen["kwargs"]
    assert {"T", "T_init", "t_max", "n_harmonics", "gamma0"} <= set(PROTOCOL_KWARGS)


def test_bayesian_service_nlsq_only_metadata_does_not_break_real_nuts():
    t = np.logspace(-1, 1, 12)
    data = RheoData(
        x=t,
        y=100.0 * np.exp(-t / 2.0),
        initial_test_mode="relaxation",
        metadata={"test_mode": "relaxation", "T": 298.15, "return_components": True},
    )
    res = BayesianService().run_mcmc(
        "maxwell",
        data,
        num_warmup=10,
        num_samples=10,
        num_chains=1,
        warm_start={"G0": 100.0, "eta": 200.0},
        test_mode="relaxation",
    )
    # Before the fix this raised RuntimeError("... unexpected keyword 'T'").
    assert res.posterior_samples


def test_cancel_after_run_finished_is_a_noop():
    worker = process_adapter.ProcessWorkerAdapter(lambda _q, _e: None)
    worker._cancel_token.close()
    worker._cancel_token = None  # state left by _ensure_process_dead()
    worker.cancel()  # must not raise


def test_make_bayesian_worker_forwards_model_config(monkeypatch):
    monkeypatch.setenv("RHEOJAX_WORKER_ISOLATION", "subprocess")
    data = RheoData(x=np.array([1.0, 2.0]), y=np.array([2.0, 1.0]))
    w = process_adapter.make_bayesian_worker(
        "maxwell", data, model_config={"n_modes": 2}
    )
    assert w._work_fn.keywords["model_config"] == {"n_modes": 2}
