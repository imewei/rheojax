"""FittingOptionsDialog: options must reach the fit backend unchanged."""

from __future__ import annotations

import numpy as np
import pytest

from rheojax.gui.dialogs.fitting_options import FittingOptionsDialog


@pytest.mark.parametrize("value", [1e-12, 3e-13, 1e-15, 5e-11, 2.5e-9, 1e-3])
def test_tolerances_keep_small_values(qtbot, value):
    dialog = FittingOptionsDialog()
    qtbot.addWidget(dialog)
    dialog.ftol_spin.setValue(value)
    dialog.xtol_spin.setValue(value)
    options = dialog.get_options()
    assert options["ftol"] == pytest.approx(value, rel=1e-9)
    assert options["xtol"] == pytest.approx(value, rel=1e-9)


def test_tolerances_round_trip_through_persisted_options(qtbot):
    first = FittingOptionsDialog()
    qtbot.addWidget(first)
    first.ftol_spin.setValue(3e-12)
    first.xtol_spin.setValue(1e-14)
    reopened = FittingOptionsDialog(current_options=first.get_options())
    qtbot.addWidget(reopened)
    options = reopened.get_options()
    assert options["ftol"] == pytest.approx(3e-12, rel=1e-9)
    assert options["xtol"] == pytest.approx(1e-14, rel=1e-9)


def test_tolerance_accepts_typed_scientific_notation(qtbot):
    dialog = FittingOptionsDialog()
    qtbot.addWidget(dialog)
    dialog.ftol_spin.lineEdit().setText("4e-12")
    dialog.ftol_spin.interpretText()
    assert dialog.get_options()["ftol"] == pytest.approx(4e-12, rel=1e-9)


def test_tolerance_step_down_never_collapses_to_zero(qtbot):
    dialog = FittingOptionsDialog()
    qtbot.addWidget(dialog)
    dialog.ftol_spin.setValue(1e-8)
    dialog.ftol_spin.stepBy(-1)
    assert 0 < dialog.ftol_spin.value() < 1e-8


def test_method_choices_are_only_dispatched_values(qtbot):
    dialog = FittingOptionsDialog()
    qtbot.addWidget(dialog)
    data = [
        dialog.algo_combo.itemData(i, 0x0100) for i in range(dialog.algo_combo.count())
    ]
    assert data == ["auto", "scipy"]
    assert not hasattr(dialog, "use_bounds_check")
    assert "use_bounds" not in dialog.get_options()
    assert "algorithm" not in dialog.get_options()  # default is omitted


def test_scipy_method_round_trips_and_reaches_nlsq_optimize(qtbot, monkeypatch):
    from rheojax.models import Maxwell
    from rheojax.utils import optimization

    dialog = FittingOptionsDialog()
    qtbot.addWidget(dialog)
    dialog.algo_combo.set_current_data("scipy")
    options = dialog.get_options()
    assert options["algorithm"] == "scipy"
    reopened = FittingOptionsDialog(current_options=options)
    qtbot.addWidget(reopened)
    assert reopened.get_options()["algorithm"] == "scipy"

    # Dispatch: the GUI option, translated as ModelService does, must select
    # the scipy branch inside nlsq_optimize.
    calls = []
    real = optimization._run_scipy_least_squares

    def spy(*args, **kwargs):
        calls.append(True)
        return real(*args, **kwargs)

    monkeypatch.setattr(optimization, "_run_scipy_least_squares", spy)
    t = np.logspace(-2, 2, 40)
    y = 1e3 * np.exp(-t / 0.5)
    fit_kwargs = {k: v for k, v in options.items() if k == "algorithm"}
    fit_kwargs["method"] = fit_kwargs.pop("algorithm")  # ModelService mapping
    Maxwell().fit(t, y, test_mode="relaxation", **fit_kwargs)
    assert calls


def test_legacy_nlsq_global_selects_global_workflow(qtbot):
    dialog = FittingOptionsDialog(current_options={"algorithm": "NLSQ Global"})
    qtbot.addWidget(dialog)
    options = dialog.get_options()
    assert options["workflow"] == "auto_global"
    assert "algorithm" not in options
