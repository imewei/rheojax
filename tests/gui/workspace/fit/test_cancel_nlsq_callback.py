"""Regression: GUI NLSQ Cancel must stop the fit and never apply its result.

Root causes covered: BaseModel._standard_nlsq_fit's opt_kwargs whitelist
dropped ``callback`` (so the cancel check in run_fit_isolated's progress
callback never ran), NLSQ swallows every callback exception except
StopOptimization, and fit_controller applied whatever came back.
"""

from __future__ import annotations

import queue
import threading

import numpy as np
import pytest

pytest.importorskip("PySide6")

import rheojax.models  # noqa: F401
from rheojax.core.registry import ModelRegistry
from rheojax.gui.foundation.library import DatasetRef
from rheojax.gui.foundation.state import AppState
from rheojax.gui.jobs.cancellation import CancellationError
from rheojax.gui.jobs.subprocess_fit import _FitCancelled, run_fit_isolated
from rheojax.gui.workspace.fit.fit_controller import _make_fit_fn
from rheojax.gui.workspace.fit.step3_nlsq import NlsqStep

_W = np.logspace(-2, 2, 50)
_G = 1e3 * (1j * _W) / (1 + 1j * _W)


def _fit_with(callback):
    ModelRegistry.create("maxwell").fit(
        _W, _G, test_mode="oscillation", callback=callback
    )


def _run_isolated(cancel_event, progress_queue):
    return run_fit_isolated(
        "maxwell",
        _W,
        _G.real,
        test_mode="oscillation",
        initial_params={},
        options={},
        progress_queue=progress_queue,
        cancel_event=cancel_event,
        y2_data=_G.imag,
    )


def test_standard_nlsq_fit_forwards_callback():
    seen = []
    _fit_with(lambda **kw: seen.append(kw["iteration"]))
    assert len(seen) > 1


def test_raising_fit_cancelled_stops_nlsq_early():
    full = []
    _fit_with(lambda **kw: full.append(1))
    calls = []

    def cb(**kw):
        calls.append(1)
        if len(calls) == 2:
            raise _FitCancelled("cancel")

    _fit_with(cb)  # must not raise: NLSQ treats it as a clean early stop
    assert len(calls) == 2 < len(full)


def test_fit_cancelled_is_cancellation_error():
    assert issubclass(_FitCancelled, CancellationError)


def test_run_fit_isolated_reports_progress_when_not_cancelled():
    q: queue.Queue = queue.Queue()
    res = _run_isolated(threading.Event(), q)
    assert res["success"] is True
    assert q.qsize() > 0  # callback signature accepts NLSQ's params=/info=


def test_run_fit_isolated_raises_when_cancelled():
    ev = threading.Event()
    ev.set()
    with pytest.raises(CancellationError):
        _run_isolated(ev, queue.Queue())


def test_controller_discards_result_when_cancel_set_during_fit(monkeypatch, qtbot):
    # Even if the optimizer ignores the cancel signal and returns a "good" fit,
    # the cancelled result must not be applied and the step reports Cancelled.
    def fake_run_fit_isolated(*args, cancel_event, **kwargs):
        cancel_event.set()
        return {"params": {"a": 1.0}, "r_squared": 1.0, "success": True}

    monkeypatch.setattr(
        "rheojax.gui.workspace.fit.fit_controller.run_fit_isolated",
        fake_run_fit_isolated,
    )
    app = AppState()
    app.library.add(
        DatasetRef(
            id="d1",
            name="d1",
            protocol_type="flow_curve",
            origin="imported",
            units={},
            row_count=2,
            hash="h",
            provenance={},
            lineage=[],
        )
    )

    class _RheoData:
        x = [1.0, 2.0]
        y = [1.0, 2.0]

    app.library.store_payload("d1", _RheoData())
    app.fit.protocol = "flow_curve"
    app.fit.model_key = "power_law"
    app.fit.model_config = {}
    app.fit.data_ref = "d1"
    fit_fn = _make_fit_fn(app.library, app.fit, app.active_jobs)
    step = NlsqStep(state=app.fit, fit_fn=fit_fn, active_jobs=app.active_jobs)
    qtbot.addWidget(step)

    step.run()

    assert app.fit.nlsq_result is None
    assert step._result.text() == "Cancelled."
    assert step._run_btn.isEnabled()
    assert app.active_jobs.by_id == {}
