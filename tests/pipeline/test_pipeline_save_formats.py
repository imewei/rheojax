"""Pipeline.save: Excel predictions content and suffix-based format inference."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rheojax.core.data import RheoData
from rheojax.pipeline import Pipeline


def _noisy_maxwell_saos() -> tuple[RheoData, np.ndarray]:
    w = np.logspace(-1, 2, 24)
    g0, eta = 1000.0, 1000.0
    tau = eta / g0
    gp = g0 * (w * tau) ** 2 / (1 + (w * tau) ** 2)
    gpp = g0 * (w * tau) / (1 + (w * tau) ** 2)
    noise = 1 + 0.1 * np.where(np.arange(w.size) % 2 == 0, 1.0, -1.0)
    y = (gp + 1j * gpp) * noise
    data = RheoData(
        x=w,
        y=y,
        domain="frequency",
        x_units="rad/s",
        y_units="Pa",
        initial_test_mode="oscillation",
        validate=False,
    )
    return data, w


@pytest.mark.unit
def test_excel_predictions_are_model_predictions_not_measurements(tmp_path):
    data, w = _noisy_maxwell_saos()
    p = Pipeline(data=data).fit("maxwell")
    out = tmp_path / "r.xlsx"
    p.save(out, format="excel")

    sheets = pd.read_excel(out, sheet_name=None)
    pred = sheets["Predictions"]
    expected = np.asarray(p._last_model.predict(w))
    assert np.allclose(pred["G' (Storage)"], expected.real)
    assert np.allclose(pred["G'' (Loss)"], expected.imag)
    assert not np.allclose(pred["G' (Storage)"], np.asarray(data.y).real)
    # aligned x column
    assert np.allclose(pred[pred.columns[0]], w)
    assert "rad/s" in pred.columns[0]


@pytest.mark.unit
def test_excel_predictions_omitted_without_matching_fit(tmp_path):
    data, _ = _noisy_maxwell_saos()
    # no fit at all
    out = tmp_path / "nofit.xlsx"
    Pipeline(data=data).save(out, format="excel")
    assert "Predictions" not in pd.read_excel(out, sheet_name=None)

    # fit, then the data changes: the fit no longer matches
    p = Pipeline(data=data).fit("maxwell")
    p.data = RheoData(
        x=np.asarray(data.x)[:10],
        y=np.asarray(data.y)[:10],
        domain="frequency",
        x_units="rad/s",
        y_units="Pa",
        initial_test_mode="oscillation",
        validate=False,
    )
    out2 = tmp_path / "stale.xlsx"
    p.save(out2, format="excel")
    assert "Predictions" not in pd.read_excel(out2, sheet_name=None)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "signature"),
    [("o.xlsx", b"PK"), ("o.h5", b"\x89HDF"), ("o.hdf5", b"\x89HDF")],
)
def test_save_infers_format_from_suffix(tmp_path, name, signature):
    data, _ = _noisy_maxwell_saos()
    out = tmp_path / name
    Pipeline(data=data).save(out)
    assert out.read_bytes().startswith(signature)


@pytest.mark.unit
def test_save_infers_csv_from_suffix(tmp_path):
    data, _ = _noisy_maxwell_saos()
    out = tmp_path / "o.csv"
    Pipeline(data=data).save(out)
    assert list(pd.read_csv(out).columns) == ["x", "y_real", "y_imag"]


@pytest.mark.unit
def test_save_conflicting_format_and_suffix_raises(tmp_path):
    data, _ = _noisy_maxwell_saos()
    out = tmp_path / "o.xlsx"
    with pytest.raises(ValueError, match="does not match"):
        Pipeline(data=data).save(out, format="hdf5")
    assert not out.exists()


@pytest.mark.unit
def test_save_unknown_suffix_defaults_to_hdf5(tmp_path):
    data, _ = _noisy_maxwell_saos()
    out = tmp_path / "o.dat"
    Pipeline(data=data).save(out)
    assert out.read_bytes().startswith(b"\x89HDF")
