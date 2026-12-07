"""Auto-generated parameter forms from spec dictionaries.

Given a dict of parameter specs (type, default, range, label, choices),
builds a QFormLayout with the appropriate widget per type and emits
values_changed on any modification.
"""

from __future__ import annotations

import math
from typing import Any

from rheojax.gui.compat import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QSpinBox,
    QWidget,
    Signal,
)
from rheojax.gui.resources.styles.tokens import Spacing, Typography
from rheojax.gui.utils.layout_helpers import set_zero_margins
from rheojax.gui.widgets.dropdown import RheoComboBox
from rheojax.gui.widgets.scientific_spinbox import ScientificDoubleSpinBox
from rheojax.logging import get_logger

logger = get_logger(__name__)


class ParameterFormBuilder(QWidget):
    """Dynamically build a parameter form from spec dicts.

    Parameters
    ----------
    specs : dict[str, dict]
        Mapping of param_name -> spec. Each spec has:
        - type: "float" | "int" | "bool" | "choice"
        - default: default value
        - label: human-readable label
        - range: (min, max) for float/int (optional)
        - choices: list[str] for choice type
        - description: tooltip text (optional)
        - optional: float only; default may be None, shown as "auto" at the
          bottom of the spin box and returned as None by get_values()
    parent : QWidget, optional
        Parent widget.

    Signals
    -------
    values_changed()
        Emitted when any parameter value changes.
    """

    values_changed = Signal()

    def __init__(
        self, specs: dict[str, dict[str, Any]], parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._specs = specs
        self._widgets: dict[str, QWidget] = {}
        self._optional: dict[str, float] = {}  # name -> advertised minimum
        self._build_form()

    def _build_form(self) -> None:
        layout = QFormLayout(self)
        set_zero_margins(layout)
        layout.setSpacing(Spacing.SM)
        layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)

        for name, spec in self._specs.items():
            ptype = spec["type"]
            label = spec.get("label", name)
            tooltip = spec.get("description", "")

            if ptype == "float":
                widget = ScientificDoubleSpinBox()
                widget.blockSignals(True)
                default = spec["default"]
                lo, hi = spec.get("range", (0.0, 1e6))
                if default is not None:
                    lo = min(lo, default)
                    hi = max(hi, default)
                # Step size: ~1% of range or based on magnitude
                step = 10 ** (math.floor(math.log10(max(abs(hi - lo), 1e-10))) - 2)
                widget.setSingleStep(step)
                if lo > 0 and hi / lo > 1e4:
                    # Positive range spanning decades: a fixed step would jump
                    # from the minimum straight past most of the range.
                    widget.setStepType(QDoubleSpinBox.StepType.AdaptiveDecimalStepType)
                if spec.get("optional"):
                    # Qt idiom: the minimum shows specialValueText and means None.
                    # The sentinel sits one step below the advertised minimum, so
                    # the minimum itself stays a real, enterable value.
                    self._optional[name] = lo
                    widget.set_entry_minimum(lo)
                    lo = lo - step
                    widget.setSpecialValueText(spec.get("none_text", "auto"))
                widget.setRange(lo, hi)
                widget.setValue(lo if default is None else default)
                widget.blockSignals(False)
                widget.valueChanged.connect(self._on_change)
            elif ptype == "int":
                widget = QSpinBox()
                widget.blockSignals(True)
                default = int(spec["default"])
                lo, hi = spec.get("range", (0, 1000))
                lo = min(int(lo), default)
                hi = max(int(hi), default)
                widget.setRange(lo, hi)
                widget.setValue(int(spec["default"]))
                widget.blockSignals(False)
                widget.valueChanged.connect(self._on_change)
            elif ptype == "bool":
                widget = QCheckBox()
                widget.blockSignals(True)
                widget.setChecked(bool(spec["default"]))
                widget.blockSignals(False)
                widget.stateChanged.connect(self._on_change)
            elif ptype == "choice":
                widget = RheoComboBox()
                widget.set_items_safely(
                    spec.get("choices", []), selected_data=str(spec["default"])
                )
                widget.currentTextChanged.connect(self._on_change)
            else:
                logger.warning("Unknown param type", param=name, type=ptype)
                continue

            widget.setToolTip(tooltip)
            widget.setStyleSheet(f"font-size: {Typography.SIZE_MD_SM}pt;")
            self._widgets[name] = widget
            layout.addRow(label + ":", widget)

    def _on_change(self, *_args: object) -> None:
        self.values_changed.emit()

    def get_values(self) -> dict[str, Any]:
        """Read current values from all widgets.

        Returns
        -------
        dict[str, Any]
            Mapping of param_name -> current value.
        """
        values: dict[str, Any] = {}
        for name, widget in self._widgets.items():
            if isinstance(widget, QDoubleSpinBox):
                if name in self._optional and widget.value() == widget.minimum():
                    values[name] = None
                elif name in self._optional:
                    # shortcut: values in the sentinel gap clamp to the advertised minimum
                    values[name] = max(widget.value(), self._optional[name])
                else:
                    values[name] = widget.value()
            elif isinstance(widget, QSpinBox):
                values[name] = widget.value()
            elif isinstance(widget, QCheckBox):
                values[name] = widget.isChecked()
            elif isinstance(widget, QComboBox):
                values[name] = widget.currentText()
        return values


__all__ = ["ParameterFormBuilder"]
