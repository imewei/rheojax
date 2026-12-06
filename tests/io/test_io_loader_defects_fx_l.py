"""Regression tests: TRIOS TXT mode/units, cp1252 CSV, compliance auto-detect."""

from __future__ import annotations

import numpy as np
import pytest

from rheojax.io.readers.auto import auto_load
from rheojax.io.readers.csv_reader import load_csv
from rheojax.io.readers.trios.txt import load_trios, load_trios_chunked

# ---------------------------------------------------------------- TRIOS TXT

_HEADER = "Filename\tx.txt\n"


def _creep_txt(step_block: str, cols: str, units: str, rows: list[str]) -> str:
    return (
        _HEADER
        + "[step]\n"
        + step_block
        + cols
        + "\n"
        + units
        + "\n"
        + "\n".join(rows)
        + "\n"
    )


def _label_less(step: str) -> str:
    """Label-less TA LIMS form: bare step name right after [step]."""
    return step + "\n"


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        ("Creep - 1", "creep"),
        ("Stress Relaxation - 1", "relaxation"),
        ("Flow ramp - 1", "rotation"),
        ("Arbitrary Wave - 1", "oscillation"),
    ],
)
def test_txt_step_name_sets_test_mode(tmp_path, step, expected):
    # Time + Stress columns would previously always be called "creep".
    f = tmp_path / "s.txt"
    f.write_text(
        _creep_txt(
            _label_less(step),
            "Time\tStress",
            "s\tPa",
            ["0\t1.0", "1\t2.0", "2\t3.0"],
        )
    )
    assert load_trios(str(f)).metadata["test_mode"] == expected


def test_txt_time_strain_without_step_name_is_creep(tmp_path):
    # Mirrors trios.common.detect_test_type: time+strain -> creep,
    # time+stress -> relaxation.
    f1 = tmp_path / "a.txt"
    f1.write_text(
        _creep_txt("", "Time\tStrain", "s\t%", ["0\t1.0", "1\t2.0", "2\t3.0"])
    )
    f2 = tmp_path / "b.txt"
    f2.write_text(
        _creep_txt("", "Time\tStress", "s\tPa", ["0\t1.0", "1\t2.0", "2\t3.0"])
    )
    assert load_trios(str(f1)).metadata["test_mode"] == "creep"
    assert load_trios(str(f2)).metadata["test_mode"] == "relaxation"


def test_txt_real_path_converts_units(tmp_path):
    f = tmp_path / "c.txt"
    f.write_text(
        _creep_txt(
            _label_less("Creep - 1"),
            "Time\tStrain",
            "min\t%",
            ["0\t0", "1\t50", "2\t100"],
        )
    )
    d = load_trios(str(f))
    np.testing.assert_allclose(d.x, [0.0, 60.0, 120.0])
    np.testing.assert_allclose(d.y, [0.0, 0.5, 1.0])
    assert d.x_units == "s"
    assert d.y_units == "dimensionless"


def test_txt_chunked_path_mode_and_units(tmp_path):
    f = tmp_path / "ch.txt"
    rows = [f"Data point\t{t}\t{s}" for t, s in [(0, 0), (1, 50), (2, 100)]]
    f.write_text(
        _HEADER
        + "[step]\nStep name\tCreep - 1\nNumber of points\t3\n"
        + "Variables\tTime\tStrain\nUnits\tmin\t%\n"
        + "\n".join(rows)
        + "\n"
    )
    chunks = list(load_trios_chunked(str(f), chunk_size=2))
    x = np.concatenate([np.asarray(c.x) for c in chunks])
    y = np.concatenate([np.asarray(c.y) for c in chunks])
    np.testing.assert_allclose(x, [0.0, 60.0, 120.0])
    np.testing.assert_allclose(y, [0.0, 0.5, 1.0])
    assert all(c.metadata["test_mode"] == "creep" for c in chunks)
    assert chunks[0].x_units == "s"


# ---------------------------------------------------------------- CSV cp1252


def test_csv_cp1252_units_row_loads(tmp_path):
    f = tmp_path / "ec.csv"
    f.write_bytes(
        "Shear Rate;Viscosity;Torque\n[1/s];[Pa·s];[µNm]\n0,1;0,0442;0,0181\n"
        "1;0,0304;0,124\n10;0,02;0,3\n".encode("cp1252")
    )
    d = load_csv(str(f), x_col="Shear Rate", y_col="Viscosity")
    np.testing.assert_allclose(d.x, [0.1, 1.0, 10.0])
    np.testing.assert_allclose(d.y, [0.0442, 0.0304, 0.02])
    assert auto_load(str(f)).metadata["test_mode"] == "rotation"


def test_csv_corrupt_numeric_cell_still_rejected(tmp_path):
    f = tmp_path / "bad.csv"
    f.write_bytes(b"time,stress\n1.0,5\xff5\n2.0,6.0\n")
    with pytest.raises(ValueError, match="Encoding corruption"):
        load_csv(str(f), x_col="time", y_col="stress")


# ---------------------------------------------------------------- compliance


def test_auto_load_tab_separated_creep_compliance(tmp_path):
    f = tmp_path / "creep.csv"
    f.write_text("Time\tCreep Compliance\n0.2\t3.3e-06\n0.3\t3.6e-06\n0.4\t3.9e-06\n")
    d = auto_load(str(f))
    np.testing.assert_allclose(d.x, [0.2, 0.3, 0.4])
    np.testing.assert_allclose(d.y, [3.3e-06, 3.6e-06, 3.9e-06])
    assert d.metadata["test_mode"] == "creep"
