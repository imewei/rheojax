"""Regression tests: Anton Paar units/temperature, SPP FSF export, auto CSV preview."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from rheojax.core.data import RheoData
from rheojax.core.jax_config import safe_import_jax
from rheojax.io.readers import auto_load, load_anton_paar
from rheojax.io.spp_export import (
    export_spp_csv,
    export_spp_hdf5,
    export_spp_txt,
    to_matlab_dict,
)
from rheojax.transforms.spp_decomposer import SPPDecomposer

jax, jnp = safe_import_jax()


# ---------------------------------------------------------------- Anton Paar


def _ap_file(tmp_path: Path, temp_unit: str, temps: list[str]) -> Path:
    rows = "\n".join(
        f"{i + 1}\t{t_}\t100\t{temps[i]}\t{0.1 * (i + 1)}"
        for i, t_ in enumerate([0.1, 0.2, 0.5, 1.0])
    )
    text = (
        "Project:\tT\nTest:\tCreep Test\nTemperature:\t25.0 °C\n\n"
        "Interval and data points:\t1\t4\nTest Type:\tCreep\n"
        "Interval data:\tPoint No.\tTime\tShear Stress\tTemperature\tShear Strain\n"
        f"\t[ ]\t[s]\t[Pa]\t[{temp_unit}]\t[%]\n"
        f"{rows}\n"
    )
    p = tmp_path / "ap.csv"
    p.write_text(text, encoding="utf-8")
    return p


def test_anton_paar_unitless_column_keeps_unit_alignment(tmp_path):
    p = _ap_file(tmp_path, "°C", ["25"] * 4)
    d = load_anton_paar(p)
    assert d.x_units == "s"
    assert np.allclose(d.x, [0.1, 0.2, 0.5, 1.0])


@pytest.mark.parametrize(
    ("unit", "vals", "expected_k"),
    [
        ("°C", ["25"] * 4, 298.15),
        ("K", ["298.15"] * 4, 298.15),
        ("°F", ["77"] * 4, 298.15),
    ],
)
def test_anton_paar_per_point_temperature_unit(tmp_path, unit, vals, expected_k):
    d = load_anton_paar(_ap_file(tmp_path, unit, vals))
    assert np.allclose(d.metadata["temperature_data"], expected_k)
    assert np.allclose(d.metadata["temperature_celsius_data"], 25.0)


# ----------------------------------------------------------------- SPP FSF


@pytest.fixture(scope="module")
def decomposer_results():
    omega, gamma_0 = 1.5, 0.5
    t = jnp.linspace(0, 2 * jnp.pi / omega, 1500)
    strain = gamma_0 * jnp.sin(omega * t)
    stress = 80.0 * strain + 5.0 * jnp.sin(3 * omega * t)
    data = RheoData(
        x=np.asarray(t, dtype=float),
        y=np.asarray(stress, dtype=float),
        domain="time",
        metadata={
            "test_mode": "oscillation",
            "omega": omega,
            "gamma_0": gamma_0,
            "strain": strain,
        },
    )
    dec = SPPDecomposer(omega=omega, gamma_0=gamma_0, n_harmonics=3)
    dec.transform(data)
    res = dict(dec.results_)
    assert "T_vec" not in res
    assert res["fsf_data_out"].shape[1] == 9
    return res, omega, gamma_0


def test_spp_export_all_formats_write_fsf_from_fsf_data_out(
    decomposer_results, tmp_path
):
    res, omega, gamma_0 = decomposer_results
    fsf = np.asarray(res["fsf_data_out"])

    export_spp_txt(tmp_path / "s", res, omega=omega)
    txt = list(tmp_path.glob("*_FSFRAME.txt"))
    assert len(txt) == 1

    # CSV/HDF5/MATLAB need the waveform keys the decomposer does not store;
    # reuse mock arrays but keep the real fsf_data_out (no T/N/B vectors).
    from tests.io.test_spp_export import _make_mock_spp_results

    res = _make_mock_spp_results(len(fsf)) | {"fsf_data_out": fsf}
    for k in ("T_vec", "N_vec", "B_vec"):
        res.pop(k)

    export_spp_hdf5(tmp_path / "s.h5", res, omega=omega, gamma_0=gamma_0)
    with h5py.File(tmp_path / "s.h5") as f:
        np.testing.assert_allclose(f["frenet_serret/T_vec"][:], fsf[:, 0:3])
        np.testing.assert_allclose(f["frenet_serret/N_vec"][:], fsf[:, 3:6])
        np.testing.assert_allclose(f["frenet_serret/B_vec"][:], fsf[:, 6:9])

    export_spp_csv(tmp_path / "s.csv", res, include_fsf=True)
    header = (tmp_path / "s.csv").read_text().splitlines()[0]
    assert "T_x" in header and "B_z" in header

    out = to_matlab_dict(res, omega)
    assert any("fsf" in k.lower() for k in out)
    fsf_key = next(k for k in out if "fsf" in k.lower())
    np.testing.assert_allclose(out[fsf_key]["data"], fsf)


def test_spp_export_rejects_malformed_fsf_data_out(tmp_path):
    from tests.io.test_spp_export import _make_mock_spp_results

    res = _make_mock_spp_results(20)
    for k in ("T_vec", "N_vec", "B_vec"):
        res.pop(k)
    res["fsf_data_out"] = np.zeros((20, 8))
    with pytest.raises(ValueError, match="fsf_data_out"):
        to_matlab_dict(res, 1.0)


# --------------------------------------------------------- auto_load preview


def test_auto_load_csv_with_comment_preamble(tmp_path):
    p = tmp_path / "c.csv"
    p.write_text("# instrument: X\n# date: today\ntime,stress\n1,10\n2,20\n3,30\n")
    d = auto_load(p)
    assert np.allclose(d.x, [1, 2, 3]) and np.allclose(d.y, [10, 20, 30])


def test_auto_load_csv_utf16_bom(tmp_path):
    p = tmp_path / "u.csv"
    p.write_text("time,stress\n1,10\n2,20\n3,30\n", encoding="utf-16")
    d = auto_load(p)
    assert np.allclose(d.x, [1, 2, 3]) and np.allclose(d.y, [10, 20, 30])


# ------------------------------------------------- headerless '#' preamble


def test_auto_load_headerless_csv_with_hash_preamble():
    path = (
        Path(__file__).resolve().parents[2]
        / "examples/data/mastercurves/time_master/prony_terms_KPf_MD.csv"
    )
    data = auto_load(path)
    data = data[0] if isinstance(data, list) else data
    expected = np.loadtxt(path, delimiter=",", comments="#")
    np.testing.assert_allclose(np.asarray(data.x), expected[:, 0])
    np.testing.assert_allclose(np.asarray(data.y), expected[:, 1])


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16"])
def test_load_csv_header_none_skips_hash_preamble(tmp_path: Path, encoding: str):
    f = tmp_path / "h.csv"
    f.write_text("# E0 = 5\n# a, b\n1.0,10\n2.0,20\n3.0,30\n", encoding=encoding)
    from rheojax.io.readers import load_csv

    d = load_csv(f, x_col=0, y_col=1, header=None)
    np.testing.assert_allclose(np.asarray(d.x), [1, 2, 3])
    np.testing.assert_allclose(np.asarray(d.y), [10, 20, 30])
