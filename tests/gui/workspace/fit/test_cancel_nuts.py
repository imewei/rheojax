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
    children_before = {p.pid for p in mp.active_children()}
    cancel = threading.Event()
    progress: queue.Queue = queue.Queue()
    out: dict = {}
    t = _run_in_thread(2_000_000, cancel, progress, out)

    # First progress message is emitted right before sampling begins.
    progress.get(timeout=300)  # spawn + JAX import can be slow on a loaded host
    time.sleep(3.0)  # let it get well into compile/sampling
    assert t.is_alive(), "sampling finished before cancel; test is invalid"

    t0 = time.perf_counter()
    cancel.set()
    t.join(timeout=60)
    assert not t.is_alive(), "run_bayesian_isolated blocked until sampling ended"
    assert time.perf_counter() - t0 < 45
    assert isinstance(out.get("exc"), CancellationError)
    assert "result" not in out
    # Only children this test started count; other tests in the same worker may
    # have their own.
    assert {p.pid for p in mp.active_children()} <= children_before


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


# ---------------------------------------------------------------------------
# Review follow-ups for 333b56c4
# ---------------------------------------------------------------------------


def test_adapter_bayesian_entry_runs_in_daemon_child():
    """ProcessWorkerAdapter's daemon child cannot spawn: sample in-process."""
    from functools import partial

    from rheojax.gui.jobs.process_adapter import (
        _bayesian_work_entry,
        _subprocess_entry,
    )

    ctx = mp.get_context("spawn")
    result_q, cancel = ctx.Queue(), ctx.Event()
    work = partial(
        _bayesian_work_entry,
        model_name="maxwell",
        x_data=_W,
        y_data=_G.real,
        test_mode="oscillation",
        num_warmup=20,
        num_samples=20,
        num_chains=1,
        warm_start=None,
        priors={},
        seed=0,
        y2_data=_G.imag,
    )
    proc = ctx.Process(
        target=_subprocess_entry, args=(work, result_q, cancel), daemon=True
    )
    proc.start()
    terminal = None
    deadline = time.monotonic() + 240
    while terminal is None and time.monotonic() < deadline:
        try:
            msg = result_q.get(timeout=1.0)
        except queue.Empty:
            continue
        if msg["type"] != "progress":
            terminal = msg
    proc.join(10)
    if proc.is_alive():
        proc.kill()
    assert terminal is not None and terminal["type"] == "completed", terminal
    assert terminal["result"]["posterior_samples"]


def test_run_bayesian_isolated_keeps_positional_signature():
    import inspect

    from rheojax.gui.jobs.subprocess_bayesian import _run_bayesian_body

    assert list(inspect.signature(run_bayesian_isolated).parameters) == list(
        inspect.signature(_run_bayesian_body).parameters
    )


def test_child_error_keeps_exception_type(monkeypatch):
    from rheojax.gui.jobs import subprocess_bayesian as sb

    def boom(*_a, **_k):
        raise ValueError("boom")

    monkeypatch.setattr(sb, "_run_bayesian_body", boom)
    result_q: queue.Queue = queue.Queue()
    sb._child_main(result_q, queue.Queue(), {})
    assert result_q.get_nowait() == ("err", "ValueError: boom")


class _FakeProc:
    exitcode = 0

    def __init__(self, args, **_kwargs):
        args[0].put(("ok", {"posterior_samples": {}}))  # result already delivered
        self.terminated = False

    def start(self):
        pass

    def is_alive(self):
        return False

    def terminate(self):
        self.terminated = True

    kill = terminate

    def join(self, _timeout=None):
        pass


class _FakeQueue(queue.Queue):
    def close(self):
        pass

    def cancel_join_thread(self):
        pass


class _SetAfterFirstCheck:
    """Cancel that lands after the loop's first look, i.e. racing a result."""

    def __init__(self):
        self.calls = 0

    def is_set(self):
        self.calls += 1
        return self.calls > 1


def _isolated_with_fake_child(monkeypatch, cancel_event):
    import types

    from rheojax.gui.jobs import subprocess_bayesian as sb

    monkeypatch.setattr(
        sb.mp,
        "get_context",
        lambda _m: types.SimpleNamespace(Queue=_FakeQueue, Process=_FakeProc),
    )
    return run_bayesian_isolated(
        "maxwell", _W, _G.real, "oscillation", 1, 1, 1, None, {}, 0,
        queue.Queue(), cancel_event,
    )  # fmt: skip


def test_isolated_discards_result_racing_with_cancel(monkeypatch):
    with pytest.raises(CancellationError):
        _isolated_with_fake_child(monkeypatch, _SetAfterFirstCheck())


def test_isolated_returns_result_when_not_cancelled(monkeypatch):
    out = _isolated_with_fake_child(monkeypatch, threading.Event())
    assert out == {"posterior_samples": {}}


@pytest.mark.usefixtures("qapp")
def test_worker_does_not_complete_when_cancelled_after_sampling(monkeypatch):
    import types

    from rheojax.gui.jobs.bayesian_worker import BayesianWorker
    from rheojax.gui.jobs.cancellation import CancellationToken
    from rheojax.gui.services.bayesian_service import BayesianService

    fake = types.SimpleNamespace(
        posterior_samples={"G0": np.ones(8)},
        summary={},
        diagnostics={},
        inference_data=None,
    )
    monkeypatch.setattr(BayesianService, "run_mcmc", lambda self, *_a, **_k: fake)

    class _D:
        x = _W
        y = _G.real
        test_mode = "oscillation"
        metadata: dict = {}

    token = CancellationToken()
    worker = BayesianWorker(
        "maxwell", _D(), num_warmup=1, num_samples=1, num_chains=1, cancel_token=token
    )
    events: list[str] = []
    worker.signals.completed.connect(lambda *_: events.append("completed"))
    worker.signals.cancelled.connect(lambda: events.append("cancelled"))
    # Cancel in response to the "Sampling complete" progress signal.
    worker.signals.progress.connect(
        lambda _p, _t, msg: token.cancel() if msg == "Sampling complete" else None
    )
    worker.run()
    assert events == ["cancelled"]


def test_isolated_discards_result_when_cancel_lands_during_child_exit_wait(
    monkeypatch,
):
    cancel = threading.Event()

    class _CancelOnJoin(_FakeProc):
        def join(self, timeout=None):
            cancel.set()  # Cancel pressed while the finished child is exiting

    import types

    from rheojax.gui.jobs import subprocess_bayesian as sb

    monkeypatch.setattr(
        sb.mp,
        "get_context",
        lambda _m: types.SimpleNamespace(Queue=_FakeQueue, Process=_CancelOnJoin),
    )
    with pytest.raises(CancellationError):
        run_bayesian_isolated(
            "maxwell", _W, _G.real, "oscillation", 1, 1, 1, None, {}, 0,
            queue.Queue(), cancel,
        )  # fmt: skip


class _ScriptedQueue:
    """Result queue that replays *msgs* via get() or, if *drain*, get_nowait()."""

    def __init__(self, msgs, drain=False):
        self._msgs, self._drain = list(msgs), drain

    def get(self, timeout=None):
        if self._drain or not self._msgs:
            raise queue.Empty
        return self._msgs.pop(0)

    def get_nowait(self):
        if not self._msgs:
            raise queue.Empty
        return self._msgs.pop(0)


def _adapter_events(drain):
    from rheojax.gui.jobs.process_adapter import ProcessWorkerAdapter

    worker = ProcessWorkerAdapter(lambda *_: None)
    events: list[str] = []
    worker.signals.completed.connect(lambda *_: events.append("completed"))
    worker.signals.cancelled.connect(lambda: events.append("cancelled"))
    # Cancel arrives (direct connection) while the result is already queued.
    worker.signals.progress.connect(lambda *_: worker._cancel_token.cancel())
    msgs = [
        {"type": "progress", "percent": 1, "total": 2, "message": "x"},
        {"type": "completed", "result": {"posterior_samples": {}}},
    ]
    if drain:
        worker._process = type("P", (), {"is_alive": lambda s: False, "exitcode": 0})()
        worker.signals.progress.emit(1, 2, "x")  # Cancel before the child is reaped
        worker._poll_loop(_ScriptedQueue(msgs[1:], drain=True))
    else:
        worker._poll_loop(_ScriptedQueue(msgs))
    return events


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("drain", [False, True])
def test_adapter_does_not_complete_when_cancel_races_queued_result(drain):
    assert _adapter_events(drain) == ["cancelled"]
