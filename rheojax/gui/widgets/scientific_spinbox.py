"""Double spin box that displays and accepts scientific notation.

``QDoubleSpinBox`` stores values rounded to a fixed number of decimals, so a
tolerance such as 1e-12 or a positive minimum such as 1e-9 collapses to 0 at
the usual 2-10 decimals. This subclass keeps full precision (20 decimals) and
formats with significant digits instead.
"""

from __future__ import annotations

import math
import re

from rheojax.gui.compat import QDoubleSpinBox, QtGui

_State = QtGui.QValidator.State
_PARTIAL = re.compile(r"[+-]?\d*\.?\d*([eE][+-]?\d*)?")


class ScientificDoubleSpinBox(QDoubleSpinBox):
    """``QDoubleSpinBox`` with significant-digit text and exponent input.

    ``set_entry_minimum`` marks the lowest value that may be typed when the
    widget minimum is a sentinel (special-value text) below the real range.
    """

    DECIMALS = 20
    # class-level: Qt calls validate() from the base constructor
    _entry_minimum: float | None = None

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setDecimals(self.DECIMALS)

    def set_entry_minimum(self, value: float | None) -> None:
        self._entry_minimum = value

    def setValue(self, value: float) -> None:  # noqa: N802
        # Values between the sentinel minimum and the entry minimum are not
        # real entries; snap them up instead of showing an out-of-range value.
        low = self._entry_minimum
        if low is not None and self.minimum() < value < low:
            value = low
        super().setValue(value)

    def textFromValue(self, value: float) -> str:  # noqa: N802
        return f"{value:.10g}"

    def valueFromText(self, text: str) -> float:  # noqa: N802
        text = text.strip()
        special = self.specialValueText()
        if special and text == special:
            return self.minimum()
        try:
            value = float(text)
        except ValueError:
            return self.value()
        if not math.isfinite(value):
            return self.value()
        if self._entry_minimum is not None:
            value = max(value, self._entry_minimum)
        return value

    def validate(self, text: str, pos: int):
        stripped = text.strip()
        special = self.specialValueText()
        if special and stripped == special:
            return (_State.Acceptable, text, pos)
        if special and stripped and special.startswith(stripped):
            return (_State.Intermediate, text, pos)
        try:
            value = float(stripped)
        except ValueError:
            # Partial entries such as "", "-", "1e", "1e-" can still be completed
            if _PARTIAL.fullmatch(stripped):
                return (_State.Intermediate, text, pos)
            return (_State.Invalid, text, pos)
        if not math.isfinite(value):
            return (_State.Invalid, text, pos)
        low = self._entry_minimum if self._entry_minimum is not None else self.minimum()
        if low <= value <= self.maximum():
            return (_State.Acceptable, text, pos)
        return (_State.Intermediate, text, pos)


__all__ = ["ScientificDoubleSpinBox"]
