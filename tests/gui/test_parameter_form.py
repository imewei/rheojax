"""Tests for ParameterFormBuilder widget."""

import os

import pytest

# Skip entirely if no display and no offscreen platform
if not os.environ.get("QT_QPA_PLATFORM"):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication

from rheojax.gui.widgets.parameter_form import ParameterFormBuilder


@pytest.fixture(scope="module")
def qapp():
    """Ensure QApplication exists."""
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


@pytest.fixture
def sample_specs():
    return {
        "temperature": {
            "type": "float",
            "default": 25.0,
            "range": (-100.0, 300.0),
            "label": "Temperature",
            "description": "Reference temperature",
        },
        "auto_detect": {
            "type": "bool",
            "default": True,
            "label": "Auto-detect",
            "description": "Enable auto-detection",
        },
        "method": {
            "type": "choice",
            "default": "wlf",
            "choices": ["wlf", "arrhenius", "manual"],
            "label": "Method",
            "description": "Calculation method",
        },
        "order": {
            "type": "int",
            "default": 1,
            "range": (1, 4),
            "label": "Order",
            "description": "Derivative order",
        },
    }


def test_form_creates_from_specs(qapp, sample_specs):
    """ParameterFormBuilder creates widgets from param specs."""
    form = ParameterFormBuilder(sample_specs)
    values = form.get_values()
    assert values["temperature"] == 25.0
    assert values["auto_detect"] is True
    assert values["method"] == "wlf"
    assert values["order"] == 1


def test_form_handles_empty_specs(qapp):
    """Empty spec dict produces empty form."""
    form = ParameterFormBuilder({})
    assert form.get_values() == {}


def test_form_respects_ranges(qapp):
    """Float/int widgets enforce specified ranges."""
    specs = {
        "val": {
            "type": "float",
            "default": 5.0,
            "range": (0.0, 10.0),
            "label": "Value",
        }
    }
    form = ParameterFormBuilder(specs)
    widget = form._widgets["val"]
    assert widget.minimum() == 0.0
    assert widget.maximum() == 10.0


def test_form_values_changed_signal(qapp, sample_specs):
    """values_changed signal fires on parameter modification."""
    form = ParameterFormBuilder(sample_specs)
    changed = []
    form.values_changed.connect(lambda: changed.append(True))
    form._widgets["temperature"].setValue(50.0)
    assert len(changed) >= 1
    assert form.get_values()["temperature"] == 50.0


def test_form_with_real_transform_specs(qapp):
    """Form works with actual TransformService specs."""
    from rheojax.gui.services.transform_service import TransformService

    service = TransformService()
    for key in service.get_available_transforms():
        specs = service.get_transform_params(key)
        form = ParameterFormBuilder(specs)
        values = form.get_values()
        assert len(values) == len(specs), f"Widget count mismatch for {key}"


def test_optional_float_none_default_round_trips(qapp):
    specs = {
        "C1": {
            "type": "float",
            "default": None,
            "optional": True,
            "label": "C1",
            "range": (0.1, 100.0),
        }
    }
    form = ParameterFormBuilder(specs)
    widget = form._widgets["C1"]
    assert form.get_values()["C1"] is None
    assert widget.text() == widget.specialValueText() != ""
    widget.setValue(8.0)
    assert form.get_values()["C1"] == 8.0
    widget.setValue(widget.minimum())
    assert form.get_values()["C1"] is None


def test_optional_float_with_value_default(qapp):
    specs = {
        "C2": {
            "type": "float",
            "default": 90.0,
            "optional": True,
            "label": "C2",
            "range": (1.0, 1000.0),
        }
    }
    assert ParameterFormBuilder(specs).get_values()["C2"] == 90.0


def test_optional_float_narrow_range_keeps_lower_bound(qapp):
    specs = {
        "x": {
            "type": "float",
            "default": 1.0,
            "optional": True,
            "label": "x",
            "range": (1.0, 1.001),
        }
    }
    form = ParameterFormBuilder(specs)
    assert form.get_values()["x"] == 1.0  # not swallowed by the "auto" sentinel
    form._widgets["x"].setValue(form._widgets["x"].minimum())
    assert form.get_values()["x"] is None


def test_optional_float_below_advertised_minimum_is_clamped(qapp):
    specs = {
        "C1": {
            "type": "float",
            "default": None,
            "optional": True,
            "label": "C1",
            "range": (0.1, 100.0),
        }
    }
    form = ParameterFormBuilder(specs)
    form._widgets["C1"].setValue(0.05)
    assert form.get_values()["C1"] >= 0.1


@pytest.mark.parametrize("lo", [1e-12, 1e-9, 1e-3, 0.1])
def test_small_positive_minimum_is_not_rounded_to_zero(qapp, lo):
    specs = {
        "p": {"type": "float", "default": lo * 10, "range": (lo, 1e3), "label": "p"}
    }
    form = ParameterFormBuilder(specs)
    widget = form._widgets["p"]
    assert widget.minimum() == pytest.approx(lo, rel=1e-12)
    widget.setValue(lo)
    assert form.get_values()["p"] == pytest.approx(lo, rel=1e-12)
    widget.setValue(0.0)  # positive-only parameter: 0 is clamped to the minimum
    assert form.get_values()["p"] == pytest.approx(lo, rel=1e-12)


def test_small_value_typed_in_scientific_notation_round_trips(qapp):
    specs = {
        "p": {"type": "float", "default": 1.0, "range": (1e-12, 1e3), "label": "p"}
    }
    form = ParameterFormBuilder(specs)
    widget = form._widgets["p"]
    widget.lineEdit().setText("2.5e-9")
    widget.interpretText()
    assert form.get_values()["p"] == pytest.approx(2.5e-9, rel=1e-12)
    assert widget.text() == "2.5e-09"


def test_optional_small_positive_minimum_is_a_value_not_auto(qapp):
    specs = {
        "tau0": {
            "type": "float",
            "default": None,
            "optional": True,
            "label": "tau0",
            "range": (1e-9, 1e3),
        }
    }
    form = ParameterFormBuilder(specs)
    widget = form._widgets["tau0"]
    assert form.get_values()["tau0"] is None
    widget.setValue(1e-9)  # the advertised minimum is a legitimate entry
    assert form.get_values()["tau0"] == pytest.approx(1e-9, rel=1e-12)
    widget.setValue(1e-10)  # below the advertised minimum snaps up, not accepted
    assert form.get_values()["tau0"] == pytest.approx(1e-9, rel=1e-12)
    widget.lineEdit().setText("1e-12")
    widget.interpretText()
    assert form.get_values()["tau0"] == pytest.approx(1e-9, rel=1e-12)
    widget.setValue(widget.minimum())
    assert form.get_values()["tau0"] is None


def test_real_transform_specs_with_positive_minimum_are_enterable(qapp):
    from rheojax.gui.services.transform_service import TransformService

    service = TransformService()
    checked = 0
    for key in service.get_available_transforms():
        for name, spec in service.get_transform_params(key).items():
            if spec["type"] != "float" or "range" not in spec:
                continue
            lo = spec["range"][0]
            if not 0 < lo < 0.01:
                continue
            form = ParameterFormBuilder({name: spec})
            widget = form._widgets[name]
            widget.setValue(lo)
            assert widget.value() == pytest.approx(lo, rel=1e-12), (key, name)
            checked += 1
    assert checked >= 1


def test_wide_positive_range_steps_relative_to_value(qapp):
    specs = {
        "p": {"type": "float", "default": 1e-6, "range": (1e-6, 1e6), "label": "p"}
    }
    form = ParameterFormBuilder(specs)
    widget = form._widgets["p"]
    widget.stepBy(1)
    assert widget.value() < 1e-4
