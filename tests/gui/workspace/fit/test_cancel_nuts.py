"""Regression: GUI NUTS Cancel must stop sampling and never apply its result.

Root cause: NumPyro's MCMC.run is one blocking call -- ``progress_callback``
only fires before and after it, and ``_run_on_thread`` ran it on a GUI-process
thread that cannot be interrupted. Cancel therefore only took effect once
sampling had finished (and the finished result was still applied).
"""

from __future__ import annotations

import multiprocessing as mp
import queue
import threading
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")

import rheojax.models  # noqa: F401
from rheojax.gui.foundation.library import DatasetRef
from rheojax.gui.foundation.state import AppState
from rheojax.gui.jobs.cancellation import CancellationError
from rheojax.gui.jobs.subprocess_bayesian import run_bayesian_isolated
from rheojax.gui.workspace.fit.fit_controller import _make_sample_fn
from rheojax.gui.workspace.fit.step4_nuts import NutsStep

_W = np.logspace(-2, 2, 30)
_G = 1e3 * (1j * _W) / (1 + 1j * _W)


def _run_in_thread(num_samples, cancel_event, progress_q, out):
    def _target():
        try:
            out["result"] = run_bayesian_isolated(
                "maxwell",
                _W,
                _G.real,
                test_mode="oscillation",
                num_warmup=20,
                # ~minutes of sampling if never stopped
                num_samples=num_samples,
                num_chains=1,
                warm_start=None,
                priors={},
                seed=0,
                progress_queue=progress_q,
                cancel_event=cancel_event,
                y2_data=_G.imag,
            )
        except BaseException as exc:  # noqa: BLE001
            out["exc"] = exc

    t = threading.Thread(target=_target, daemon=True)
    t.start()
    return t


def test_cancel_during_sampling_stops_promptly_and_leaves_no_child():
    cancel = threading.Event()
    progress: queue.Queue = queue.Queue()
    out: dict = {}
    t = _run_in_thread(2_000_000, cancel, progress, out)

    # First progress message is emitted right before sampling begins.
    progress.get(timeout=120)
    time.sleep(3.0)  # let it get well into compile/sampling
    assert t.is_alive(), "sampling finished before cancel; test is invalid"

    t0 = time.perf_counter()
    cancel.set()
    t.join(timeout=20)
    assert not t.is_alive(), "run_bayesian_isolated blocked until sampling ended"
    assert time.perf_counter() - t0 < 15
    assert isinstance(out.get("exc"), CancellationError)
    assert "result" not in out
    assert mp.active_children() == []


@pytest.mark.usefixtures("qapp")
def test_controller_discards_nuts_result_when_cancel_set_during_sampling(monkeypatch):
    def fake_run_bayesian_isolated(*args, cancel_event, **kwargs):
        del args, kwargs
        cancel_event.set()
        return {"posterior_samples": {"a": np.zeros(3)}}

    monkeypatch.setattr(
        "rheojax.gui.workspace.fit.fit_controller.run_bayesian_isolated",
        fake_run_bayesian_isolated,
    )
    app = AppState()
    app.library.add(
        DatasetRef(
            id="d1",
            name="d1",
            protocol_type="relaxation",
            origin="imported",
            units={},
            row_count=2,
            hash="h",
            provenance={},
            lineage=[],
        )
    )

    class _RheoData:
        x = np.array([1.0, 2.0])
        y = np.array([2.0, 1.0])

    app.library.store_payload("d1", _RheoData())
    app.fit.protocol = "relaxation"
    app.fit.model_key = "maxwell"
    app.fit.model_config = {}
    app.fit.data_ref = "d1"
    sample_fn = _make_sample_fn(app.library, app.fit, app.active_jobs)

    with pytest.raises(CancellationError):
        sample_fn({}, {}, {})
    assert app.active_jobs.by_id == {}


def test_nuts_step_cancelled_run_applies_nothing(qtbot):
    def sample_fn(*_a):
        raise CancellationError("Operation cancelled by user")

    app = AppState()
    step = NutsStep(state=app.fit, sample_fn=sample_fn)
    qtbot.addWidget(step)
    step.run()

    assert app.fit.nuts_result is None
    assert step._result.text() == "Cancelled."
    assert step._run_btn.isEnabled()
