"""Regressions from the round-20 audit review."""

import numpy as np
import pytest

from rheojax.core.data import RheoData
from rheojax.transforms.owchirp import OWChirp


def _two_tone():
    t = np.arange(1000) / 100.0
    y = np.sin(2 * np.pi * t) + 0.24 * np.sin(6 * np.pi * t + 0.25)
    return t, y


@pytest.mark.parametrize("fundamental", [1.0, None])
def test_owchirp_harmonics_ignore_time_order(fundamental):
    t, y = _two_tone()
    transform = OWChirp(frequency_range=(0.5, 5.5))
    data = RheoData(x=t[::-1], y=y[::-1], domain="time")
    out = transform.get_harmonics(data, fundamental_freq=fundamental)
    assert out["fundamental"][1] == pytest.approx(1.0, rel=1e-3)
    assert out["third"][1] == pytest.approx(0.24, rel=1e-3)


def test_owchirp_keeps_harmonics_on_the_band_edges():
    t, y = _two_tone()
    out = OWChirp(frequency_range=(1.0, 3.0)).get_harmonics(
        RheoData(x=t, y=y, domain="time")
    )
    assert out["fundamental"][1] == pytest.approx(1.0, rel=1e-3)
    assert out["third"][1] == pytest.approx(0.24, rel=1e-3)


def test_explicit_locale_accepts_a_dtype(tmp_path):
    import pandas as pd

    from rheojax.io.readers.csv_reader import load_csv
    from rheojax.io.readers.excel_reader import load_excel

    csv = tmp_path / "a.csv"
    csv.write_text("t;G\n1;1,5\n2;2,25\n3;3,75\n")
    xlsx = tmp_path / "a.xlsx"
    pd.DataFrame({"t": [1, 2, 3], "G": ["1,5", "2,25", "3,75"]}).to_excel(
        xlsx, index=False
    )
    for data in (
        load_csv(csv, x_col="t", y_col="G", delimiter=";", decimal=",", dtype=float),
        load_excel(xlsx, x_col="t", y_col="G", decimal=",", dtype=float),
    ):
        np.testing.assert_allclose(np.asarray(data.y), [1.5, 2.25, 3.75])


def test_gmm_log_floor_survives_save_and_load(tmp_path):
    from rheojax.core.fit_result import FitResult
    from rheojax.io.writers.hdf5_writer import (
        load_fit_result_hdf5,
        save_fit_result_hdf5,
    )
    from rheojax.models.multimode.generalized_maxwell import GeneralizedMaxwell

    t = np.geomspace(1e-3, 200, 50)
    G = 1000 * np.exp(-t) + 2 * np.exp(-t / 35)
    G[-8:] = 0.0
    model = GeneralizedMaxwell(n_modes=1)
    model.fit(t, G, test_mode="relaxation", use_log_residuals=True)
    opt = model.get_nlsq_result()
    result = FitResult(
        model_name="generalized_maxwell",
        model_class_name="GeneralizedMaxwell",
        protocol="relaxation",
        params={},
        params_units={},
        n_params=3,
        optimization_result=opt,
        fitted_curve=np.asarray(model.predict(t)),
        X=t,
        y=G,
    )
    loaded = []
    for suffix in ("json", "npz"):
        path = str(tmp_path / f"r.{suffix}")
        result.save(path)
        loaded.append(FitResult.load(path))
    save_fit_result_hdf5(result, tmp_path / "r.h5")
    loaded.append(load_fit_result_hdf5(tmp_path / "r.h5"))
    for other in loaded:
        assert other.optimization_result.r_squared == pytest.approx(opt.r_squared)


@pytest.mark.parametrize(
    "header, quotient",
    [
        ("G''/G'", True),
        ("G''/Gp", True),
        ("G''/G0", True),
        ("Loss modulus / Storage modulus", True),
        ("G' (Pa)", False),
        ("G''/GPa", False),
        ("G' / kPa", False),
        ("G' (N/m^2)", False),
        ("E' [dyn/cm²]", False),
        ("J (m^2/N)", False),
        ("Angular frequency (rad/s)", False),
    ],
)
def test_quotient_headers(header, quotient):
    from rheojax.io.readers._utils import is_quotient_header

    assert is_quotient_header(header) is quotient


@pytest.mark.parametrize(
    "provenance, name, protocol, expected",
    [
        ({"transform_key": "owchirp"}, "out", "relaxation", ""),
        ({"pipeline_step": "s1"}, "owchirp_abc", "relaxation", ""),
        ({"transform_key": "mastercurve"}, "out", "oscillation", "oscillation"),
        ({"pipeline_step": "s1"}, "mastercurve_abc", "oscillation", "oscillation"),
        ({"transform_key": "owchirp", "fit_eligible": True}, "o", "creep", "creep"),
        ({"model_key": "maxwell"}, "fit_out", "relaxation", "relaxation"),
    ],
)
def test_reopened_project_retypes_legacy_transform_outputs(
    tmp_path, provenance, name, protocol, expected
):
    pytest.importorskip("PySide6")
    from rheojax.gui.foundation.library import DatasetRef
    from rheojax.gui.foundation.project_codec import load_project_v2, save_project_v2
    from rheojax.gui.foundation.state import AppState

    state = AppState()
    state.library.add(
        DatasetRef(
            id="d1",
            name=name,
            protocol_type=protocol,
            origin="derived",
            units={},
            row_count=0,
            hash="",
            provenance=provenance,
        )
    )
    save_project_v2(state, tmp_path / "p.rheojax")
    ref = load_project_v2(tmp_path / "p.rheojax").library.get("d1")
    assert ref.protocol_type == expected
