"""Regressions for Pipeline-mode execution and transform/import forms."""

import dataclasses
import os
import threading

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PySide6")

from rheojax.core.data import RheoData
from rheojax.gui.dialogs.column_mapper import ColumnMapperDialog
from rheojax.gui.foundation.library import DatasetLibrary, DatasetRef
from rheojax.gui.foundation.pipeline_bridge import pipeline_context_from_library
from rheojax.gui.foundation.state import PipelineStepConfig, TransformState
from rheojax.gui.services.data_service import DataService
from rheojax.gui.services.pipeline_execution_service import PipelineExecutionService
from rheojax.gui.services.transform_service import TransformService
from rheojax.gui.workspace.pipeline.batch_runner import PipelineBatchRunner
from rheojax.gui.workspace.pipeline.models import FitStepResult, PhaseResult
from rheojax.gui.workspace.transform.step5_export import TransformExportStep
from rheojax.gui.workspace.transform.transform_controller import (
    _make_run_fn,
    infer_output_protocol,
)
from rheojax.io import load_hdf5, save_hdf5
from rheojax.transforms.mutation_number import MutationNumber


def _library(*ids, protocol="relaxation"):
    lib = DatasetLibrary()
    t = np.logspace(-2, 1, 64)
    for id_ in ids:
        lib.add(
            DatasetRef(
                id=id_,
                name=id_,
                protocol_type=protocol,
                origin="imported",
                units={},
                row_count=64,
                hash="",
                provenance={},
                lineage=[],
            )
        )
        lib.store_payload(
            id_,
            RheoData(
                x=t,
                y=1e3 * np.exp(-t),
                x_units="s",
                y_units="Pa",
                domain="time",
                initial_test_mode=protocol,
                metadata={"test_mode": protocol},
            ),
        )
    return lib


def _export(step_id, path):
    return PipelineStepConfig(
        id=step_id, step_type="export", config={"path": str(path), "format": "csv"}
    )


def _run_batch(steps, ids):
    service = PipelineExecutionService()
    records, errors = {}, []
    service.dataset_run_finished.connect(lambda d, r: records.__setitem__(d, r))
    service.pipeline_failed.connect(errors.append)
    PipelineBatchRunner(service, steps, ids, _library(*ids), threading.Event()).run()
    return records, errors


# --- colliding export destinations ----------------------------------------


@pytest.mark.parametrize(
    "paths, ids",
    [
        (["results.csv"], ["a", "b"]),
        (["out_{id}.csv", "./out_{id}.csv"], ["a"]),
        (["b.csv", "{id}.csv"], ["a", "b"]),
    ],
)
def test_batch_rejects_colliding_export_destinations(
    qtbot, tmp_path, monkeypatch, paths, ids
):
    monkeypatch.chdir(tmp_path)
    steps = [_export(f"s{i}", p) for i, p in enumerate(paths)]

    records, errors = _run_batch(steps, ids)

    assert not list(tmp_path.iterdir()), "nothing may be written"
    assert set(records) == set(ids)
    assert all(r["status"] == "failed" for r in records.values())
    assert "{id}" in records[ids[0]]["error"]
    assert len(errors) == 1


def test_batch_still_overwrites_files_from_an_earlier_run(qtbot, tmp_path):
    (tmp_path / "a.csv").write_text("old")

    records, _ = _run_batch([_export("s", tmp_path / "{id}.csv")], ["a", "b"])

    assert all(r["status"] == "completed" for r in records.values())
    assert (tmp_path / "a.csv").read_text() != "old"


# --- Mutation Number algorithm names --------------------------------------


def _power_law_data():
    t = np.logspace(-2, 1, 200)
    return RheoData(
        x=t,
        y=1e3 * (1 + t) ** -2.5,
        domain="time",
        metadata={"test_mode": "relaxation"},
    )


def test_mutation_number_form_offers_only_implemented_algorithms():
    spec = TransformService().get_transform_params("mutation_number")
    assert spec["integration_method"]["choices"] == ["trapz", "simpson"]
    assert spec["extrapolation_model"]["choices"] == ["exponential", "powerlaw"]


def test_stored_power_law_means_powerlaw():
    data = _power_law_data()
    old = MutationNumber(extrapolate=True, extrapolation_model="power_law")
    new = MutationNumber(extrapolate=True, extrapolation_model="powerlaw")
    assert old.calculate(data) == pytest.approx(new.calculate(data))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"extrapolate": True, "extrapolation_model": "linear"},
        {"integration_method": "romberg"},
    ],
)
def test_unknown_mutation_number_algorithm_raises(kwargs):
    with pytest.raises(ValueError, match="Unknown"):
        MutationNumber(**kwargs)


def test_inactive_extrapolation_model_is_ignored():
    data = _power_law_data()
    inactive = MutationNumber(extrapolate=False, extrapolation_model="linear")
    assert inactive.calculate(data) == MutationNumber().calculate(data)


@pytest.mark.parametrize(
    "stored, shown", [("power_law", "powerlaw"), ("linear", "linear")]
)
def test_form_shows_the_stored_choice_that_will_run(qtbot, stored, shown):
    from rheojax.gui.workspace.transform.step2_slots import SlotsStep

    state = TransformState(
        transform_key="mutation_number", config={"extrapolation_model": stored}
    )
    step = SlotsStep(state, DatasetLibrary())
    qtbot.addWidget(step)
    step.refresh()

    assert step._param_form.get_values()["extrapolation_model"] == shown
    assert state.config["extrapolation_model"] == shown


# --- Pipeline fit eligibility ---------------------------------------------


def _transform(name, step_id="t", **config):
    return PipelineStepConfig(
        id=step_id, step_type="transform", config={"name": name, **config}
    )


def _run_transform_then_fit(monkeypatch, *transforms):
    from rheojax.gui.workspace.pipeline.models import FitStepResult, PhaseResult

    fitted = []
    service = PipelineExecutionService()

    def _fake_fit(step, context, stop_requested=None):
        fitted.append(context["data"])
        return FitStepResult(nlsq=PhaseResult(status="completed"), nuts=None)

    monkeypatch.setattr(service, "_execute_pipeline_fit", _fake_fit)
    lib = _library("d")
    result = service.execute(
        steps=[
            *transforms,
            PipelineStepConfig(
                id="fit", step_type="fit", config={"model_name": "maxwell"}
            ),
        ],
        initial_context={"data": lib.load_payload("d"), "dataset_id": "d"},
        library=lib,
        stop_requested=threading.Event(),
    )
    return result, fitted


@pytest.mark.parametrize(
    "name",
    ["fft_analysis", "owchirp", "smooth_derivative", "spectrum_inversion"],
)
def test_pipeline_does_not_fit_ineligible_output(qtbot, monkeypatch, name):
    config = {"source": "relaxation"} if name == "spectrum_inversion" else {}

    result, fitted = _run_transform_then_fit(monkeypatch, _transform(name, **config))

    assert result.step_results["t"]["protocol_type"] == ""
    assert result.status == "failed"
    assert name in result.error
    assert not fitted


def test_pipeline_fits_a_conversion_that_declares_its_protocol(qtbot, monkeypatch):
    result, fitted = _run_transform_then_fit(
        monkeypatch, _transform("prony_conversion")
    )

    assert result.status == "completed", result.error
    assert result.step_results["t"]["protocol_type"] == "oscillation"
    assert fitted[0].metadata["test_mode"] == "oscillation"


def test_output_protocol_keeps_superposition_and_declared_modes():
    lib = _library("d", protocol="oscillation")
    assert infer_output_protocol(lib, "mastercurve", {"datasets": ["d"]}) == (
        "oscillation"
    )
    startup = RheoData(x=[1.0], y=[1.0], metadata={"test_mode": "startup"})
    assert (
        infer_output_protocol(lib, "lve_envelope", {"input": "d"}, startup) == "startup"
    )
    assert infer_output_protocol(lib, "owchirp", {"input": "d"}) == ""


@pytest.mark.parametrize("handler", ["_execute_fit", "_execute_bayesian"])
def test_legacy_path_does_not_fit_ineligible_output(qtbot, handler):
    service = PipelineExecutionService()
    context = {"data": _library("d").load_payload("d"), "model_name": "maxwell"}
    service._execute_transform({"name": "fft"}, context)

    with pytest.raises(ValueError, match="fft"):
        getattr(service, handler)({"model": "maxwell"}, context)


# --- column mapper ---------------------------------------------------------


def _mapper(qtbot, tmp_path, header):
    from rheojax.gui.dialogs.column_mapper import ColumnMapperDialog

    path = tmp_path / "data.csv"
    path.write_text(f"{header}\n1,100,0.5,25\n2,200,0.4,25\n", encoding="utf-8")
    dialog = ColumnMapperDialog(str(path))
    qtbot.addWidget(dialog)
    return dialog


@pytest.mark.parametrize("label", ["loss tangent", "Loss factor"])
def test_mapper_does_not_take_tan_delta_as_y2(qtbot, tmp_path, label):
    dialog = _mapper(qtbot, tmp_path, f"w,stress,{label},temp")
    assert "y2" not in dialog.get_mapping()


@pytest.mark.parametrize(
    "label", ["G''", "G″", "E''", "Epp", "gpp", "Loss Modulus (Pa)"]
)
def test_mapper_still_detects_loss_modulus(qtbot, tmp_path, label):
    dialog = _mapper(qtbot, tmp_path, f"w,stress,{label},temp")
    assert dialog.get_mapping()["y2"] == label


def test_mapper_optional_columns_can_be_unset(qtbot, tmp_path):
    dialog = _mapper(qtbot, tmp_path, "w,G',G'',temp")
    assert {"y2", "temperature"} <= set(dialog.get_mapping())

    for combo in (dialog.y2_combo, dialog.temp_combo):
        combo.setCurrentIndex(combo.findText("None"))

    assert dialog.get_mapping() == {"x": "w", "y": "G'"}


def test_column_suggestions_skip_tan_delta(tmp_path):
    from rheojax.gui.services.data_service import DataService

    path = tmp_path / "data.csv"
    path.write_text(
        "omega,loss tangent,Loss factor,Loss Modulus,E″,Step Parameter\n1,2,3,4,5,6\n",
        encoding="utf-8",
    )
    suggested = DataService().get_column_suggestions(path)["y2_suggestions"]
    assert suggested == ["Loss Modulus", "E″"]


# --- Mastercurve and OWChirp forms -----------------------------------------


def _temperature_curves():
    omega = np.logspace(-1, 1, 20)
    return [
        RheoData(
            x=omega,
            y=1e3 * omega**0.5,
            domain="frequency",
            metadata={"temperature": T, "test_mode": "oscillation"},
        )
        for T in (298.15, 318.15)
    ]


def test_mastercurve_form_has_arrhenius_energy_and_no_manual(qtbot):
    from rheojax.gui.widgets.parameter_form import ParameterFormBuilder

    spec = TransformService().get_transform_params("mastercurve")
    assert spec["shift_method"]["choices"] == ["wlf", "arrhenius"]
    assert "J/mol" in spec["E_a"]["label"]

    form = ParameterFormBuilder(spec)
    qtbot.addWidget(form)
    assert form.get_values()["E_a"] is None
    form._widgets["E_a"].setValue(80_000.0)
    assert form.get_values()["E_a"] == 80_000.0


def test_mastercurve_arrhenius_uses_the_given_energy():
    _, extra = TransformService().apply_transform(
        "mastercurve",
        _temperature_curves(),
        {"shift_method": "arrhenius", "E_a": 80_000.0, "auto_shift": False},
    )
    expected = np.exp(80_000.0 / 8.314 * (1 / 318.15 - 1 / 298.15))
    assert extra["shift_factors"][318.15] == pytest.approx(expected)


@pytest.mark.parametrize("method", ["manual", "arrhenius"])
def test_mastercurve_auto_shift_ignores_the_inactive_method(method):
    TransformService().apply_transform(
        "mastercurve",
        _temperature_curves(),
        {"shift_method": method, "auto_shift": True},
    )


def test_owchirp_bounds_are_labelled_hz():
    spec = TransformService().get_transform_params("owchirp")
    for name in ("min_frequency", "max_frequency"):
        assert "Hz" in spec[name]["label"]
        assert "Hz" in spec[name]["description"]
        assert "rad/s" not in spec[name]["description"]


def _run(monkeypatch, lib, dataset_id, *transforms):
    """A Pipeline-mode run seeded from the library, with the fit itself faked."""
    service = PipelineExecutionService()
    fitted = []

    def _fake_fit(step, context, stop_requested=None):
        fitted.append(context["data"])
        return FitStepResult(nlsq=PhaseResult(status="completed"), nuts=None)

    monkeypatch.setattr(service, "_execute_pipeline_fit", _fake_fit)
    fit_step = PipelineStepConfig(
        id="fit", step_type="fit", config={"model_name": "maxwell"}
    )
    result = service.execute(
        steps=[*transforms, fit_step],
        initial_context=pipeline_context_from_library(lib, [dataset_id]),
        library=lib,
        stop_requested=threading.Event(),
    )
    return result, fitted


def _fft(step_id, direction, window="none"):
    return PipelineStepConfig(
        id=step_id,
        step_type="transform",
        config={
            "name": "fft_analysis",
            "direction": direction,
            "window": window,
            "detrend": False,
        },
    )


def test_stored_spectrum_stays_unfittable_in_a_later_run(qtbot, monkeypatch):
    lib = _library("d")
    first, _ = _run(monkeypatch, lib, "d", _fft("f", "forward"))
    spectrum = first.step_results["f"]["dataset_id"]

    result, fitted = _run(monkeypatch, lib, spectrum)

    assert result.status == "failed"
    assert "fft_analysis" in result.error
    assert not fitted
    assert spectrum not in [r.id for r in lib.datasets_of_type("relaxation")]


def test_derived_dataset_saved_without_transform_provenance_is_refused(
    qtbot, monkeypatch
):
    lib = _library("old", protocol="")
    ref = dataclasses.replace(
        lib.get("old"), origin="derived", provenance={"pipeline_step": "t"}
    )
    payload = lib.load_payload("old")
    lib.add(ref, overwrite=True)
    lib.store_payload("old", payload)

    result, fitted = _run(monkeypatch, lib, "old")

    assert result.status == "failed"
    assert "Cannot fit" in result.error
    assert not fitted


@pytest.mark.parametrize("protocol", ["", None])
def test_import_without_protocol_still_fits(qtbot, monkeypatch, protocol):
    lib = _library("d")
    payload = lib.load_payload("d")
    lib.add(
        dataclasses.replace(lib.get("d"), protocol_type=protocol), overwrite=True
    )
    lib.store_payload("d", payload)

    result, fitted = _run(monkeypatch, lib, "d")
    assert (result.status, len(fitted)) == ("completed", 1)

    # ...and so does a verified round trip of it, including once stored.
    chain, fitted = _run(
        monkeypatch, lib, "d", _fft("f", "forward"), _fft("i", "inverse")
    )
    assert (chain.status, len(fitted)) == ("completed", 1)
    replay, fitted = _run(monkeypatch, lib, chain.step_results["i"]["dataset_id"])
    assert (replay.status, len(fitted)) == ("completed", 1)


def test_verified_fft_round_trip_is_fittable(qtbot, monkeypatch):
    lib = _library("d")
    # Uniform sampling: the forward FFT does not resample, so the inverse is exact.
    t = np.linspace(0.02, 12.0, 128)
    lib.store_payload(
        "d",
        RheoData(x=t, y=1e3 * np.exp(-t), metadata={"test_mode": "relaxation"}),
    )

    result, fitted = _run(
        monkeypatch, lib, "d", _fft("f", "forward"), _fft("i", "inverse")
    )

    assert result.status == "completed"
    assert len(fitted) == 1
    np.testing.assert_allclose(fitted[0].y, 1e3 * np.exp(-t), rtol=1e-9)
    assert result.step_results["f"]["protocol_type"] == ""
    inverse = result.step_results["i"]["dataset_id"]
    assert lib.get(inverse).protocol_type == "relaxation"


def test_stored_spectrum_inverts_back_after_a_project_round_trip(
    qtbot, monkeypatch, tmp_path
):
    lib = _library("d")
    first, _ = _run(monkeypatch, lib, "d", _fft("f", "forward"))
    spectrum = first.step_results["f"]["dataset_id"]
    save_hdf5(lib.load_payload(spectrum), str(tmp_path / "s.h5"))
    lib.store_payload(spectrum, load_hdf5(str(tmp_path / "s.h5")))

    result, fitted = _run(monkeypatch, lib, spectrum, _fft("i", "inverse"))

    assert (result.status, len(fitted)) == ("completed", 1)


@pytest.mark.parametrize(
    "before",
    [
        # The inverse of a windowed spectrum is the windowed signal, not G(t).
        [_fft("f", "forward", window="hann")],
        # An exact round trip of dG/dt is still dG/dt, whatever metadata says.
        [_transform("smooth_derivative"), _fft("f", "forward")],
    ],
)
def test_unverified_fft_inverse_is_not_fitted(qtbot, monkeypatch, before):
    result, fitted = _run(
        monkeypatch, _library("d"), "d", *before, _fft("i", "inverse")
    )

    assert result.status == "failed"
    assert "Cannot fit" in result.error
    assert not fitted


def test_transform_mode_stores_a_verified_inverse_with_its_protocol(qtbot):
    lib = _library("d")
    run = _make_run_fn(lib)

    def _apply(dataset_id, direction):
        state = TransformState(transform_key="fft_analysis")
        state.slots = {"input": dataset_id}
        state.config = _fft("x", direction).config
        del state.config["name"]
        state.result = run("fft_analysis", state.slots, state.config)
        step = TransformExportStep(state, lib)
        qtbot.addWidget(step)

        def _commit(ref, payload, overwrite):
            lib.add(ref, overwrite=overwrite)
            lib.store_payload(ref.id, payload)

        step.dataset_commit_requested.connect(_commit)
        return step.save_to_library()

    spectrum = _apply("d", "forward")
    inverse = _apply(spectrum, "inverse")

    assert lib.get(spectrum).protocol_type == ""
    assert lib.get(spectrum).fit_protocol == ""
    assert lib.get(inverse).protocol_type == "relaxation"


def test_superposing_unassigned_data_does_not_block_fitting(qtbot):
    lib = _library("d", protocol="")
    out = infer_output_protocol(lib, "mastercurve", {"datasets": ["d"]})
    assert out is None

    state = TransformState(transform_key="mastercurve")
    state.slots = {"datasets": ["d"]}
    state.result = {"protocol_type": out, "output": lib.load_payload("d")}
    step = TransformExportStep(state, lib)
    qtbot.addWidget(step)
    saved = []
    step.dataset_commit_requested.connect(lambda ref, p, o: saved.append(ref))
    step.save_to_library()

    assert saved[0].protocol_type == ""
    assert saved[0].fit_protocol is None


@pytest.mark.parametrize(
    "header", ["G''/G'", "G'' / G'", "G'/G''", "E''/E'", "(G'')/(G')", "Gpp/Gp"]
)
def test_quotient_header_is_not_guessed_as_a_modulus(qtbot, tmp_path, header):
    path = tmp_path / "ratio.csv"
    path.write_text(f"omega (rad/s),Value,{header}\n1,100,0.4\n2,150,0.3\n")
    dialog = ColumnMapperDialog(str(path))
    qtbot.addWidget(dialog)

    mapping = dialog.get_mapping()
    assert mapping.get("y2") != header
    assert mapping.get("y") != header
    assert dialog.y2_combo.findText(header) >= 0  # still selectable by hand
    suggestions = DataService().get_column_suggestions(path)
    assert header not in suggestions["y_suggestions"]
    assert header not in suggestions["y2_suggestions"]


@pytest.mark.parametrize(
    "header", ["G''/Pa", "G''/GPa", "G'' (N/m^2)", "Loss modulus (dyn/cm^2)"]
)
def test_unit_slash_is_not_a_quotient(qtbot, tmp_path, header):
    path = tmp_path / "units.csv"
    path.write_text(f"omega (rad/s),G' (Pa),{header}\n1,100,40\n2,150,50\n")
    dialog = ColumnMapperDialog(str(path))
    qtbot.addWidget(dialog)

    assert dialog.get_mapping()["y2"] == header
    assert header in DataService().get_column_suggestions(path)["y2_suggestions"]
