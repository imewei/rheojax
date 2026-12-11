import threading

import pytest

pytest.importorskip("PySide6")

from rheojax.core.data import RheoData
from rheojax.gui.foundation.library import DatasetLibrary, DatasetRef
from rheojax.gui.foundation.state import PipelineStepConfig
from rheojax.gui.services.pipeline_execution_service import PipelineExecutionService


def _ref(id_, ptype):
    return DatasetRef(
        id=id_,
        name=id_,
        protocol_type=ptype,
        origin="imported",
        units={},
        row_count=3,
        hash="h",
        provenance={},
        lineage=[],
    )


@pytest.fixture(autouse=True)
def _subprocess_isolation(monkeypatch):
    monkeypatch.setenv("RHEOJAX_WORKER_ISOLATION", "subprocess")


def test_execute_raises_on_thread_isolation_mode(qtbot, monkeypatch):
    monkeypatch.setenv("RHEOJAX_WORKER_ISOLATION", "thread")
    lib = DatasetLibrary()
    lib.add(_ref("d1", "relaxation"))
    data = RheoData(
        x=[0.1, 1.0, 10.0], y=[100.0, 50.0, 10.0], initial_test_mode="relaxation"
    )
    lib.store_payload("d1", data)
    svc = PipelineExecutionService()
    steps = [
        PipelineStepConfig(
            id="s1",
            step_type="fit",
            config={"model_name": "maxwell", "run_nuts": False},
        )
    ]
    with pytest.raises(RuntimeError, match="subprocess"):
        svc.execute(
            steps=steps,
            initial_context={"data": data, "dataset_id": "d1"},
            library=lib,
            stop_requested=threading.Event(),
        )


def test_execute_runs_nlsq_only_fit_step(qtbot):
    lib = DatasetLibrary()
    lib.add(_ref("d1", "relaxation"))
    data = RheoData(
        x=[0.1, 1.0, 10.0], y=[100.0, 50.0, 10.0], initial_test_mode="relaxation"
    )
    lib.store_payload("d1", data)
    svc = PipelineExecutionService()
    steps = [
        PipelineStepConfig(
            id="s1",
            step_type="fit",
            config={"model_name": "maxwell", "run_nuts": False},
        )
    ]
    result = svc.execute(
        steps=steps,
        initial_context={"data": data, "dataset_id": "d1"},
        library=lib,
        stop_requested=threading.Event(),
    )
    assert result.status == "completed"
    fit_result = result.step_results["s1"]
    assert fit_result.nlsq.status == "completed"
    assert fit_result.nuts is None


@pytest.mark.slow
def test_execute_runs_nlsq_then_nuts_fit_step(qtbot):
    lib = DatasetLibrary()
    lib.add(_ref("d1", "relaxation"))
    data = RheoData(
        x=[0.1, 1.0, 10.0], y=[100.0, 50.0, 10.0], initial_test_mode="relaxation"
    )
    lib.store_payload("d1", data)
    svc = PipelineExecutionService()
    steps = [
        PipelineStepConfig(
            id="s1",
            step_type="fit",
            config={
                "model_name": "maxwell",
                "run_nuts": True,
                "nuts_config": {"num_warmup": 50, "num_samples": 50, "num_chains": 1},
            },
        )
    ]
    result = svc.execute(
        steps=steps,
        initial_context={"data": data, "dataset_id": "d1"},
        library=lib,
        stop_requested=threading.Event(),
    )
    fit_result = result.step_results["s1"]
    assert fit_result.nlsq.status == "completed"
    assert fit_result.nuts is not None
    assert fit_result.nuts.status in (
        "completed",
        "failed",
    )  # real subprocess MCMC -- allow
    # either, just verify it RAN
    # independently of nlsq


def test_execute_forwards_max_tree_depth_to_bayesian_worker(qtbot, monkeypatch):
    """Regression: _execute_pipeline_fit built the NUTS worker call without
    max_tree_depth, so batch/pipeline fits always used the sampler default
    even when the user configured a custom value in nuts_config."""
    from PySide6.QtCore import QObject, Signal

    from rheojax.gui.jobs import process_adapter

    captured: dict = {}

    class _FakeSignals(QObject):
        completed = Signal(object)
        failed = Signal(object)
        cancelled = Signal()

    class _FakeWorker:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.signals = _FakeSignals()

        def run(self):
            self.signals.completed.emit({"posterior_samples": {}})

    monkeypatch.setattr(
        process_adapter, "make_bayesian_worker", lambda **kw: _FakeWorker(**kw)
    )

    lib = DatasetLibrary()
    lib.add(_ref("d1", "relaxation"))
    data = RheoData(
        x=[0.1, 1.0, 10.0], y=[100.0, 50.0, 10.0], initial_test_mode="relaxation"
    )
    lib.store_payload("d1", data)
    svc = PipelineExecutionService()
    steps = [
        PipelineStepConfig(
            id="s1",
            step_type="fit",
            config={
                "model_name": "maxwell",
                "model_config": {},
                "run_nuts": True,
                "nuts_config": {
                    "num_warmup": 50,
                    "num_samples": 50,
                    "num_chains": 1,
                    "max_tree_depth": 7,
                },
            },
        )
    ]
    result = svc.execute(
        steps=steps,
        initial_context={"data": data, "dataset_id": "d1"},
        library=lib,
        stop_requested=threading.Event(),
    )
    assert result.step_results["s1"].nuts.status == "completed"
    assert captured["max_tree_depth"] == 7
    # NUTS must see the same model construction / NLSQ state as the fit step.
    assert captured["model_config"] == {}
    assert "fitted_model_state" in captured


def test_execute_runs_transform_step(qtbot):
    lib = DatasetLibrary()
    lib.add(_ref("d1", "oscillation"))
    data = RheoData(
        x=[0.1, 1.0, 10.0], y=[1.0, 2.0, 3.0], initial_test_mode="oscillation"
    )
    lib.store_payload("d1", data)

    svc = PipelineExecutionService()
    steps = [
        PipelineStepConfig(
            id="s1", step_type="transform", config={"name": "smooth_derivative"}
        )
    ]
    result = svc.execute(
        steps=steps,
        initial_context={"data": data, "dataset_id": "d1"},
        library=lib,
        stop_requested=threading.Event(),
    )
    assert result.status == "completed"
    assert "s1" in result.step_results


def test_execute_runs_export_step(qtbot, tmp_path):
    lib = DatasetLibrary()
    lib.add(_ref("d1", "oscillation"))
    data = RheoData(
        x=[0.1, 1.0, 10.0], y=[1.0, 2.0, 3.0], initial_test_mode="oscillation"
    )
    lib.store_payload("d1", data)
    svc = PipelineExecutionService()
    out_path = str(tmp_path / "out.csv")
    steps = [
        PipelineStepConfig(
            id="s1", step_type="export", config={"path": out_path, "format": "csv"}
        )
    ]
    result = svc.execute(
        steps=steps,
        initial_context={"data": data, "dataset_id": "d1"},
        library=lib,
        stop_requested=threading.Event(),
    )
    assert result.status == "completed"
    assert result.step_results["s1"]["paths"] == [out_path]
    assert (tmp_path / "out.csv").exists()


def test_execute_reports_failed_when_export_raises(qtbot, tmp_path, monkeypatch):
    lib = DatasetLibrary()
    lib.add(_ref("d1", "oscillation"))
    data = RheoData(
        x=[0.1, 1.0, 10.0], y=[1.0, 2.0, 3.0], initial_test_mode="oscillation"
    )
    lib.store_payload("d1", data)
    svc = PipelineExecutionService()

    from rheojax.gui.services.export_service import ExportService

    def _raise(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(ExportService, "export_data", _raise)

    out_path = str(tmp_path / "out.csv")
    steps = [
        PipelineStepConfig(
            id="s1", step_type="export", config={"path": out_path, "format": "csv"}
        )
    ]
    result = svc.execute(
        steps=steps,
        initial_context={"data": data, "dataset_id": "d1"},
        library=lib,
        stop_requested=threading.Event(),
    )
    assert result.status == "failed"
    assert "disk full" in result.error
    assert "s1" not in result.step_results
    assert not (tmp_path / "out.csv").exists()


def test_execute_returns_cancelled_when_stop_requested_set(qtbot):
    lib = DatasetLibrary()
    data = RheoData(x=[0.1, 1.0], y=[1.0, 2.0], initial_test_mode="oscillation")
    svc = PipelineExecutionService()
    stop = threading.Event()
    stop.set()
    steps = [
        PipelineStepConfig(id="s1", step_type="export", config={"path": "unused.csv"})
    ]
    result = svc.execute(
        steps=steps,
        initial_context={"data": data, "dataset_id": "d1"},
        library=lib,
        stop_requested=stop,
    )
    assert result.status == "cancelled"
    assert result.step_results == {}


def test_transform_output_persisted_when_export_step_follows(qtbot, tmp_path):
    lib = DatasetLibrary()
    lib.add(_ref("d1", "oscillation"))
    data = RheoData(
        x=[0.1, 1.0, 10.0], y=[1.0, 2.0, 3.0], initial_test_mode="oscillation"
    )
    lib.store_payload("d1", data)
    svc = PipelineExecutionService()
    steps = [
        PipelineStepConfig(
            id="s1", step_type="transform", config={"name": "smooth_derivative"}
        ),
        PipelineStepConfig(
            id="s2",
            step_type="export",
            config={"path": str(tmp_path / "out.csv"), "format": "csv"},
        ),
    ]
    result = svc.execute(
        steps=steps,
        initial_context={"data": data, "dataset_id": "d1"},
        library=lib,
        stop_requested=threading.Event(),
    )
    assert result.status == "completed"
    # exactly one new library entry beyond the original "d1"
    new_ids = {r.id for r in lib.all()} - {"d1"}
    assert len(new_ids) == 1


def test_transform_output_not_persisted_when_no_later_step_consumes_it(qtbot):
    lib = DatasetLibrary()
    lib.add(_ref("d1", "oscillation"))
    data = RheoData(
        x=[0.1, 1.0, 10.0], y=[1.0, 2.0, 3.0], initial_test_mode="oscillation"
    )
    lib.store_payload("d1", data)
    svc = PipelineExecutionService()
    steps = [
        PipelineStepConfig(
            id="s1", step_type="transform", config={"name": "smooth_derivative"}
        )
    ]
    svc.execute(
        steps=steps,
        initial_context={"data": data, "dataset_id": "d1"},
        library=lib,
        stop_requested=threading.Event(),
    )
    assert {r.id for r in lib.all()} == {"d1"}


def test_terminal_transform_after_unrelated_fit_step_is_not_persisted(qtbot):
    # A terminal transform preceded only by an unrelated fit step (not another transform)
    # has nothing downstream reading its output -- it must NOT be persisted, even though
    # len(steps) > 1.
    lib = DatasetLibrary()
    lib.add(_ref("d1", "relaxation"))
    data = RheoData(
        x=[0.1, 1.0, 10.0], y=[100.0, 50.0, 10.0], initial_test_mode="relaxation"
    )
    lib.store_payload("d1", data)
    svc = PipelineExecutionService()
    steps = [
        PipelineStepConfig(
            id="s1",
            step_type="fit",
            config={"model_name": "maxwell", "run_nuts": False},
        ),
        PipelineStepConfig(
            id="s2", step_type="transform", config={"name": "smooth_derivative"}
        ),
    ]
    result = svc.execute(
        steps=steps,
        initial_context={"data": data, "dataset_id": "d1"},
        library=lib,
        stop_requested=threading.Event(),
    )
    assert result.status == "completed"
    assert result.step_results["s2"]["dataset_id"] is None
    assert {r.id for r in lib.all()} == {"d1"}


def test_transform_output_persisted_when_a_second_transform_follows(qtbot):
    # A transform->transform chain must also count as "consumed downstream" -- the first
    # transform's output is exactly what the second transform reads from context["data"].
    lib = DatasetLibrary()
    lib.add(_ref("d1", "oscillation"))
    data = RheoData(
        x=[0.1, 1.0, 10.0], y=[1.0, 2.0, 3.0], initial_test_mode="oscillation"
    )
    lib.store_payload("d1", data)
    svc = PipelineExecutionService()
    steps = [
        PipelineStepConfig(
            id="s1", step_type="transform", config={"name": "smooth_derivative"}
        ),
        PipelineStepConfig(
            id="s2", step_type="transform", config={"name": "smooth_derivative"}
        ),
    ]
    result = svc.execute(
        steps=steps,
        initial_context={"data": data, "dataset_id": "d1"},
        library=lib,
        stop_requested=threading.Event(),
    )
    assert result.status == "completed"
    new_ids = {r.id for r in lib.all()} - {"d1"}
    assert len(new_ids) == 2  # both transforms' outputs persisted


def test_second_transform_lineage_points_at_first_transforms_output_not_original(qtbot):
    # context["dataset_id"] must be updated to the newly-persisted id after each persisted
    # transform, so a later step's infer_output_protocol() lookup (and any lineage it records)
    # reflects the immediately-preceding derived dataset, not the original input dataset.
    lib = DatasetLibrary()
    lib.add(_ref("d1", "oscillation"))
    data = RheoData(
        x=[0.1, 1.0, 10.0], y=[1.0, 2.0, 3.0], initial_test_mode="oscillation"
    )
    lib.store_payload("d1", data)
    svc = PipelineExecutionService()
    steps = [
        PipelineStepConfig(
            id="s1", step_type="transform", config={"name": "smooth_derivative"}
        ),
        PipelineStepConfig(
            id="s2", step_type="transform", config={"name": "smooth_derivative"}
        ),
    ]
    result = svc.execute(
        steps=steps,
        initial_context={"data": data, "dataset_id": "d1"},
        library=lib,
        stop_requested=threading.Event(),
    )
    first_new_id = result.step_results["s1"]["dataset_id"]
    second_ref = lib.get(result.step_results["s2"]["dataset_id"])
    assert second_ref.lineage == [first_new_id]  # not ["d1"]


def test_execute_reports_failed_when_nlsq_phase_fails(qtbot, monkeypatch):
    # A failed NLSQ phase must not be swallowed into an overall "completed" run just
    # because _execute_pipeline_fit() itself didn't raise.
    from PySide6.QtCore import QObject, Signal

    class _FakeSignals(QObject):
        completed = Signal(object)
        failed = Signal(str)
        cancelled = Signal()

    class _FakeFailingWorker:
        def __init__(self):
            self.signals = _FakeSignals()

        def run(self):
            self.signals.failed.emit("boom: nlsq blew up")

    import rheojax.gui.jobs.process_adapter as process_adapter

    monkeypatch.setattr(
        process_adapter, "make_fit_worker", lambda **kwargs: _FakeFailingWorker()
    )

    lib = DatasetLibrary()
    lib.add(_ref("d1", "relaxation"))
    data = RheoData(
        x=[0.1, 1.0, 10.0], y=[100.0, 50.0, 10.0], initial_test_mode="relaxation"
    )
    lib.store_payload("d1", data)
    svc = PipelineExecutionService()
    steps = [
        PipelineStepConfig(
            id="s1",
            step_type="fit",
            config={"model_name": "maxwell", "run_nuts": False},
        )
    ]
    result = svc.execute(
        steps=steps,
        initial_context={"data": data, "dataset_id": "d1"},
        library=lib,
        stop_requested=threading.Event(),
    )
    assert result.status == "failed"
    assert "boom" in result.error


def test_duplicate_step_ids_rejected(qtbot):
    lib = DatasetLibrary()
    svc = PipelineExecutionService()
    steps = [
        PipelineStepConfig(id="s1", step_type="export", config={"path": "a.csv"}),
        PipelineStepConfig(id="s1", step_type="export", config={"path": "b.csv"}),
    ]
    with pytest.raises(ValueError, match="duplicate"):
        svc.execute(
            steps=steps,
            initial_context={"data": object(), "dataset_id": "d1"},
            library=lib,
            stop_requested=threading.Event(),
        )


_REF = {
    "values": {"G": 1.5, "eta": 2.5},
    "key": "snapshot-key",
    "source": "fitted",
    "converged": True,
}


def test_fit_step_forwards_the_nlsq_fit_reference_to_the_nuts_worker(
    qtbot, monkeypatch
):
    from rheojax.gui.jobs import process_adapter
    from rheojax.gui.workspace.pipeline.models import PhaseResult

    captured: dict = {}
    monkeypatch.setattr(
        process_adapter, "make_bayesian_worker", lambda **kw: captured.update(kw)
    )
    phases = iter(
        [
            PhaseResult(
                status="completed",
                result={
                    "parameters": {"G": 1.5},
                    "fitted_model_state": {"state": 1},
                    "fit_reference": _REF,
                },
            ),
            PhaseResult(status="completed", result={}),
        ]
    )
    monkeypatch.setattr(
        PipelineExecutionService,
        "_run_worker_phase",
        staticmethod(lambda worker: next(phases)),
    )
    lib = DatasetLibrary()
    lib.add(_ref("d1", "relaxation"))
    data = RheoData(
        x=[0.1, 1.0, 10.0], y=[100.0, 50.0, 10.0], initial_test_mode="relaxation"
    )
    lib.store_payload("d1", data)
    steps = [
        PipelineStepConfig(
            id="s1",
            step_type="fit",
            config={
                "model_name": "maxwell",
                "model_config": {},
                "run_nuts": True,
                "nuts_config": {"num_warmup": 5, "num_samples": 5, "num_chains": 1},
            },
        )
    ]
    PipelineExecutionService().execute(
        steps=steps,
        initial_context={"data": data, "dataset_id": "d1"},
        library=lib,
        stop_requested=threading.Event(),
    )
    assert captured["fit_reference"] == _REF
    assert captured["fitted_model_state"] == {"state": 1}


@pytest.mark.parametrize("warm_start", [True, False])
def test_bayesian_step_forwards_the_fit_reference_only_when_warm_started(warm_start):
    from types import SimpleNamespace

    captured: dict = {}

    class _Service:
        def run_mcmc(self, **kwargs):
            captured.update(kwargs)
            return "result"

    svc = PipelineExecutionService()
    svc._bayesian_service = _Service()
    context = {
        "data": RheoData(
            x=[0.1, 1.0, 10.0], y=[100.0, 50.0, 10.0], initial_test_mode="relaxation"
        ),
        "model_name": "maxwell",
        "fit_result": SimpleNamespace(
            parameters={"G": 1.5},
            metadata={"fitted_model_state": {"state": 1}, "fit_reference": _REF},
        ),
    }
    svc._execute_bayesian({"warm_start": warm_start, "num_warmup": 5}, context)
    if warm_start:
        assert captured["fit_reference"] == _REF
        assert captured["fitted_model_state"] == {"state": 1}
    else:
        assert "fit_reference" not in captured
        assert "fitted_model_state" not in captured
        assert captured["warm_start"] is None
