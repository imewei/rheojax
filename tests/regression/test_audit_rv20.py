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


def test_owchirp_auto_detection_ignores_shuffled_rows():
    t, y = _two_tone()
    order = np.random.default_rng(21).permutation(t.size)
    out = OWChirp(frequency_range=(0.5, 5.5)).get_harmonics(
        RheoData(x=t[order], y=y[order], domain="time")
    )
    assert out["fundamental"][0] == pytest.approx(1.0, rel=1e-3)
    assert out["third"][1] == pytest.approx(0.24, rel=1e-3)


def test_owchirp_supplied_frequency_outside_the_band_reads_zero():
    t = np.arange(1000) / 100.0
    data = RheoData(x=t, y=np.sin(2 * np.pi * 0.9995 * t), domain="time")
    out = OWChirp(frequency_range=(1.0, 3.0)).get_harmonics(
        data, fundamental_freq=0.9995
    )
    assert out["fundamental"][1] == 0.0


def test_owchirp_wide_band_does_not_stretch_its_lower_edge():
    t = np.arange(2401.0)
    data = RheoData(x=t, y=np.sin(2 * np.pi * 0.0095 * t), domain="time")
    out = OWChirp(frequency_range=(0.01, 1e6)).get_harmonics(
        data, fundamental_freq=0.0095
    )
    assert out["fundamental"][1] == 0.0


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
        ("G' / N/m^2", False),
        ("G' / N\u00b7m\u207b\u00b2", False),
        ("G'' / N m^-2", False),
        ("G'' / dyn/cm\u00b2", False),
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


@pytest.mark.parametrize(
    "provenance, name",
    [
        ({"transform_key": "prony_conversion"}, "out"),
        ({"pipeline_step": "s1"}, "prony_conversion_abc"),
    ],
)
def test_reopened_conversion_takes_its_declared_mode(tmp_path, provenance, name):
    pytest.importorskip("PySide6")
    from rheojax.gui.foundation.library import DatasetRef
    from rheojax.gui.foundation.project_codec import load_project_v2, save_project_v2
    from rheojax.gui.foundation.state import AppState

    state = AppState()
    state.library.add(
        DatasetRef(
            id="d1",
            name=name,
            protocol_type="relaxation",  # copied from the input
            origin="derived",
            units={},
            row_count=2,
            hash="",
            provenance=provenance,
        )
    )
    state.library.store_payload(
        "d1",
        RheoData(
            x=np.array([1.0, 2.0]),
            y=np.array([1.0, 2.0]),
            metadata={"test_mode": "oscillation"},
        ),
    )
    save_project_v2(state, tmp_path / "p.rheojax")
    loaded = load_project_v2(tmp_path / "p.rheojax").library
    assert loaded.get("d1").protocol_type == "oscillation"
    assert loaded.load_payload("d1") is not None


_QUICK = {"num_warmup": 20, "num_samples": 20, "num_chains": 1}


@pytest.mark.parametrize("initial_values", [None, {}])
def test_cold_start_bayesian_warns(initial_values):
    from rheojax.models import Maxwell

    t = np.linspace(0.1, 2.0, 12)
    with pytest.warns(RuntimeWarning, match="without an NLSQ warm start"):
        Maxwell().fit_bayesian(
            t,
            np.exp(-t),
            test_mode="relaxation",
            initial_values=initial_values,
            progress_bar=False,
            **_QUICK,
        )


def test_gui_warm_start_does_not_warn():
    pytest.importorskip("PySide6")
    import warnings

    from rheojax.gui.services.bayesian_service import BayesianService
    from rheojax.models import _ensure_all_registered

    _ensure_all_registered()
    t = np.linspace(0.1, 2.0, 12)
    data = RheoData(x=t, y=np.exp(-t), metadata={"test_mode": "relaxation"})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        BayesianService().run_mcmc(
            "maxwell", data, warm_start={"G0": 1.0, "eta": 1.0}, **_QUICK
        )
    assert not [w for w in caught if "warm start" in str(w.message)]


@pytest.mark.parametrize(
    "bounds", [None, {"G0": (1.0, 1.0)}, {"G0": (1.0, 1.00000000005)}]
)
def test_gui_partial_warm_start_still_warns(bounds):
    pytest.importorskip("PySide6")
    from rheojax.gui.services.bayesian_service import BayesianService
    from rheojax.models import _ensure_all_registered

    _ensure_all_registered()
    t = np.linspace(0.1, 2.0, 12)
    data = RheoData(x=t, y=np.exp(-t), metadata={"test_mode": "relaxation"})
    with pytest.warns(RuntimeWarning, match="without an NLSQ warm start"):
        BayesianService().run_mcmc(
            "maxwell", data, param_bounds=bounds, warm_start={"G0": 1.0}, **_QUICK
        )
