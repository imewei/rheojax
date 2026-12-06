"""Regression tests for io defects D1-D11 (guard, TRIOS TXT, writers, auto)."""

from __future__ import annotations

import numpy as np
import pytest

from rheojax.io._exceptions import UnsupportedDataError
from rheojax.io.readers.auto import auto_load
from rheojax.io.readers.trios.txt import load_trios, load_trios_chunked

# ---------------------------------------------------------------- D1


@pytest.mark.parametrize(
    "text",
    [
        '"Shear Rate","Viscosity"\n1,10\n2,9\n3,8\n',
    ],
)
def test_d1_shear_rate_header_not_flagged_tensile(tmp_path, text):
    f = tmp_path / "shear.csv"
    f.write_text(text)
    assert len(auto_load(str(f)).x) == 3


def test_d1_trios_metadata_compression_line_not_flagged(tmp_path):
    f = tmp_path / "trios_meta.txt"
    f.write_text(
        "Axial force for sample compression\t0.00000 N\n"
        "Control axial force type\tCompression\n"
        "[step]\nCreep - 1\nTime\tStress\nmin\tPa\n0\t1.0\n1\t1.1\n2\t1.2\n"
    )
    assert len(auto_load(str(f)).x) == 3


def test_d1_real_tensile_header_still_rejected(tmp_path):
    f = tmp_path / "dma.csv"
    f.write_text("frequency,E',E''\n1,1e6,1e5\n2,2e6,2e5\n")
    with pytest.raises(UnsupportedDataError):
        auto_load(str(f))


# ---------------------------------------------------------------- D2


def test_d2_labelless_ta_lims_export(tmp_path):
    f = tmp_path / "lims.txt"
    rows = "\n".join(f"{0.1 * i}\t{10 - i}\t{i}" for i in range(1, 6))
    f.write_text(
        "Filename\tx.tri\n\n[step]\nFlow ramp - 1\n"
        f"Shear rate\tViscosity\tTorque\n1/s\tPa.s\tµN.m\n{rows}\n"
    )
    d = load_trios(f)
    assert len(d.x) == 5
    assert d.x[0] == pytest.approx(0.1)
    assert d.x_units == "1/s"


def test_d2_trailing_empty_cells_and_date_column(tmp_path):
    f = tmp_path / "creep.txt"
    f.write_text(
        "[step]\nCreep - 1\nTime\tStress\tDate and time\tModulus\nmin\tPa\t\tPa\n"
        "0\t1.0\t10/17/2022 10:27:02 AM\n1\t1.1\t10/17/2022 10:27:03 AM\n"
    )
    d = load_trios(f)
    assert len(d.x) == 2


# ---------------------------------------------------------------- D6/D7


def _two_segment_file(path, n=30):
    parts = ["Filename\tx.tri\n"]
    for s in range(2):
        parts.append(f"[step]\nStep name\tFlow ramp {s}\nNumber of points\t{n}\n")
        parts.append("Variables\tShear rate\tShear stress\n\t1/s\tPa\n")
        parts += [f"Data point {i + 1}\t{i + 1.0}\t{(i + 1.0) * 2}\n" for i in range(n)]
    path.write_text("".join(parts))


def test_d6_chunked_keeps_last_row_of_every_segment(tmp_path):
    f = tmp_path / "two.txt"
    _two_segment_file(f)
    for seg in (0, 1):
        chunks = list(load_trios_chunked(f, chunk_size=7, segment_index=seg))
        x = np.concatenate([c.x for c in chunks])
        assert len(x) == 30
        assert x[-1] == 30.0


def test_d7_auto_chunk_returns_all_segments(tmp_path, monkeypatch):
    import rheojax.io.readers.trios.txt as txt

    f = tmp_path / "two.txt"
    _two_segment_file(f)
    monkeypatch.setattr(txt, "AUTO_CHUNK_THRESHOLD_MB", 0.0)
    chunked = load_trios(f)
    full = load_trios(f, auto_chunk=False)
    assert isinstance(chunked, list) and len(chunked) == len(full) == 2
    for a, b in zip(chunked, full, strict=True):
        np.testing.assert_allclose(a.x, b.x)
        np.testing.assert_allclose(a.y, b.y)


# ---------------------------------------------------------------- D3 / D4


def _meta_rheodata():
    from rheojax.core.data import RheoData

    md = {
        "shift_factors": {25.0: 1.0, 30.0: 0.5},
        "fft_complex": np.array([1 + 2j, 3 - 1j]).tolist(),
        "z": 1 + 2j,
    }
    return RheoData(
        x=np.array([1.0, 2.0, 3.0]),
        y=np.array([1.0, 2.0, 3.0]),
        metadata=md,
        validate=False,
    )


def test_d3_hdf5_float_keyed_metadata(tmp_path):
    from rheojax.io.writers import load_hdf5, save_hdf5

    path = tmp_path / "mc.h5"
    save_hdf5(_meta_rheodata(), str(path))
    md = load_hdf5(str(path)).metadata
    # Float keys are now preserved (stored as JSON with a type marker).
    assert md["shift_factors"] == {25.0: 1.0, 30.0: 0.5}


def test_d4_npz_roundtrip_preserves_complex_and_key_types(tmp_path):
    from rheojax.io.writers import load_npz, save_npz

    path = tmp_path / "m.npz"
    save_npz(_meta_rheodata(), str(path))
    md = load_npz(str(path)).metadata
    assert md["shift_factors"] == {25.0: 1.0, 30.0: 0.5}
    assert md["fft_complex"] == [1 + 2j, 3 - 1j]
    assert md["z"] == 1 + 2j


# ---------------------------------------------------------------- D8


def test_d8_auto_load_csv_reads_rheocompass(tmp_path):
    from pathlib import Path

    src = Path(__file__).parents[1] / "fixtures" / "rheocompass" / "creep_test.csv"
    d = auto_load(str(src))
    d = d[0] if isinstance(d, list) else d
    assert len(d.x) == 10


# ---------------------------------------------------------------- D11


def test_d11_ambiguous_comma_thousands_warns(tmp_path):
    from rheojax.io._exceptions import RheoJaxValidationWarning
    from rheojax.io.readers.csv_reader import _to_float

    with pytest.warns(RheoJaxValidationWarning, match="thousands"):
        out = _to_float(np.array(["1,234", "2,500"]))
    np.testing.assert_allclose(out, [1.234, 2.5])  # EU reading unchanged


# ------------------------------------------- axial-force header vs metadata


@pytest.mark.parametrize(
    "name,text,ext",
    [
        (
            "csv_axial_first",
            "Axial force (N),Compressive modulus (Pa),Compression strain (%)\n1,2,3\n",
            ".csv",
        ),
        (
            "csv_time_axial",
            "Time (s),Axial force (N),Compressive stress (Pa)\n1,2,3\n",
            ".csv",
        ),
        ("tab_header", "Axial force\tCompressive stress\nN\tPa\n1\t2\n", ".txt"),
        (
            "separate_mode_line",
            "Axial force\t0.1 N\nGeometry type\tParallel plate\nMode\tCompression\n",
            ".txt",
        ),
    ],
)
def test_axial_force_header_does_not_hide_compression(tmp_path, name, text, ext):
    from rheojax.io.readers._utils import check_file_for_unsupported_data

    f = tmp_path / f"{name}{ext}"
    f.write_text(text)
    with pytest.raises(UnsupportedDataError):
        check_file_for_unsupported_data(f)


def test_axial_force_control_type_metadata_accepted(tmp_path):
    from rheojax.io.readers._utils import check_file_for_unsupported_data

    f = tmp_path / "meta.txt"
    f.write_text(
        "Control axial force type\tCompression\nAxial force for sample "
        "compression\t0.0 N\n[step]\nAngular frequency\tStorage modulus\n1\t2\n"
    )
    check_file_for_unsupported_data(f)  # must not raise


# ---------------------------------------- TRIOS creep set-point stress column


def test_creep_example_y_is_strain():
    from pathlib import Path

    p = Path(__file__).parents[2] / "examples/data/creep/creep_experiment.txt"
    d = load_trios(str(p))
    d = d[0] if isinstance(d, list) else d
    # Strain (converted % -> dimensionless), not the constant Stress set-point
    assert d.y_units == "dimensionless"
    assert d.x_units == "s"


def test_creep_constant_stress_with_normal_stress_column(tmp_path):
    """Exact-constant Stress must not fall through to 'Normal stress'."""
    t = np.linspace(0, 10, 20)
    strain = 0.1 * t + 1.0
    rows = "\n".join(
        f"{ti}\t0.5\t{0.01 * (1 + i % 3)}\t{si}"
        for i, (ti, si) in enumerate(zip(t, strain))
    )
    f = tmp_path / "creep.txt"
    f.write_text(
        "[step]\nCreep - 1\nTime\tStress\tNormal stress\tStrain\n"
        "s\tPa\tPa\t%\n" + rows + "\n"
    )
    d = load_trios(str(f))
    d = d[0] if isinstance(d, list) else d
    assert d.y_units == "dimensionless"
    np.testing.assert_allclose(np.asarray(d.y), strain * 0.01)
