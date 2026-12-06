"""Shared test-mode and oscillation-observable contract across fit/batch/bayesian."""

from __future__ import annotations

import json

import numpy as np
import pytest

from rheojax.cli._common import oscillation_shape_error, resolve_test_mode
from rheojax.cli.cmd_batch import main as batch_main
from rheojax.cli.fit import main as fit_main
from rheojax.core.data import RheoData


class _Data:
    def __init__(self, mode, metadata=None):
        self.test_mode = mode
        self.metadata = metadata or {}


@pytest.mark.unit
@pytest.mark.parametrize("mode", [None, "unknown"])
def test_resolve_treats_none_and_unknown_as_undetected(mode):
    assert resolve_test_mode(None, _Data(mode)) == (None, True)


@pytest.mark.unit
def test_resolve_explicit_and_inferred():
    assert resolve_test_mode("creep", _Data("unknown")) == ("creep", False)
    assert resolve_test_mode(None, _Data("relaxation")) == ("relaxation", True)


@pytest.mark.unit
def test_oscillation_contract():
    n = 5
    assert oscillation_shape_error(np.ones(n), "oscillation")
    assert oscillation_shape_error(np.ones((n, 1)), "oscillation")
    assert oscillation_shape_error(np.ones((n, 3)), "oscillation")
    assert oscillation_shape_error(np.ones((n, 2)), "oscillation") is None
    assert oscillation_shape_error(np.ones(n) + 1j, "oscillation") is None
    assert oscillation_shape_error(np.ones(n), "relaxation") is None
    # explicit magnitude opt-in: only a real (N,) column is valid
    assert oscillation_shape_error(np.ones(n), "oscillation", magnitude=True) is None
    assert oscillation_shape_error(np.ones((n, 2)), "oscillation", magnitude=True)
    assert oscillation_shape_error(np.ones(n) + 1j, "oscillation", magnitude=True)


@pytest.fixture
def csv_mag(tmp_path):
    w = np.logspace(-1, 2, 12)
    g0, eta = 1000.0, 1000.0
    tau = eta / g0
    gp = g0 * (w * tau) ** 2 / (1 + (w * tau) ** 2)
    gpp = g0 * (w * tau) / (1 + (w * tau) ** 2)
    p = tmp_path / "mag.csv"
    rows = ["freq,Gmag"] + [f"{a},{b}" for a, b in zip(w, np.hypot(gp, gpp))]
    p.write_text("\n".join(rows) + "\n")
    return p


@pytest.mark.unit
def test_fit_and_batch_agree_on_single_column_oscillation(csv_mag, capsys):
    argv = ["--model", "maxwell", "--test-mode", "oscillation", "--x-col", "freq"]
    assert fit_main([str(csv_mag), *argv, "--y-col", "Gmag"]) == 1
    capsys.readouterr()
    rc = batch_main([str(csv_mag), *argv, "--y-col", "Gmag", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert rc != 0
    assert out[0]["status"] != "success"


@pytest.mark.unit
def test_explicit_magnitude_fits_exact_maxwell(csv_mag, capsys):
    argv = ["--model", "maxwell", "--test-mode", "oscillation", "--x-col", "freq"]
    argv += ["--y-col", "Gmag", "--magnitude", "--json"]
    assert fit_main([str(csv_mag), *argv]) == 0
    params = json.loads(capsys.readouterr().out)["parameters"]
    assert params["G0"] == pytest.approx(1000.0, rel=1e-3)
    assert params["eta"] == pytest.approx(1000.0, rel=1e-3)

    assert batch_main([str(csv_mag), *argv]) == 0
    res = json.loads(capsys.readouterr().out)[0]
    assert res["status"] == "success"
    assert res["parameters"]["G0"] == pytest.approx(1000.0, rel=1e-3)
    assert res["parameters"]["eta"] == pytest.approx(1000.0, rel=1e-3)


@pytest.mark.unit
def test_magnitude_flag_rejects_two_column_data(tmp_path, capsys):
    p = tmp_path / "gpgpp.csv"
    p.write_text("freq,Gp,Gpp\n" + "\n".join(f"{w},1,1" for w in (1, 2, 3, 4)) + "\n")
    rc = fit_main(
        [str(p), "-m", "maxwell", "-t", "oscillation", "--x-col", "freq"]
        + ["--y-cols", "Gp,Gpp", "--magnitude"]
    )
    assert rc == 1
    assert "--magnitude" in capsys.readouterr().err


@pytest.fixture
def ambiguous_csv(tmp_path):
    p = tmp_path / "amb.csv"
    y = 2 + np.sin(np.arange(12))
    p.write_text("a,b\n" + "\n".join(f"{i + 1},{v}" for i, v in enumerate(y)) + "\n")
    return p


@pytest.mark.unit
def test_undetectable_mode_gives_actionable_error(ambiguous_csv, capsys, monkeypatch):
    data = RheoData(
        x=np.arange(1.0, 13.0),
        y=2 + np.sin(np.arange(12)),
        domain="time",
        validate=False,
    )
    assert str(data.test_mode) == "unknown"
    monkeypatch.setattr("rheojax.io.auto_load", lambda path, **k: data)
    rc = fit_main([str(ambiguous_csv), "--model", "maxwell", "--x-col", "a"])
    assert rc == 1
    assert "Use --test-mode" in capsys.readouterr().err
    rc = batch_main([str(ambiguous_csv), "--model", "maxwell", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert rc != 0
    assert "Use --test-mode" in out[0]["error"]


@pytest.fixture
def csv_mag_bayes(tmp_path):
    f = np.logspace(-2, 2, 40)
    g = 1000.0 * np.abs(1j * f / (1 + 1j * f))
    p = tmp_path / "mag_bayes.csv"
    p.write_text("freq,Gmag\n" + "\n".join(f"{a},{b}" for a, b in zip(f, g)) + "\n")
    return p


@pytest.mark.unit
def test_bayesian_explicit_magnitude_runs_nuts(csv_mag_bayes, capsys):
    """Real NUTS run: |prediction| is compared to the real |G*| column."""
    from rheojax.cli.bayesian import main as bayes_main

    argv = ["--model", "maxwell", "--test-mode", "oscillation", "--x-col", "freq"]
    argv += ["--y-col", "Gmag", "--warmup", "50", "--samples", "50"]
    argv += ["--chains", "1", "--json"]
    assert bayes_main([str(csv_mag_bayes), *argv]) == 1  # unlabeled: rejected
    capsys.readouterr()
    assert bayes_main([str(csv_mag_bayes), *argv, "--magnitude"]) == 0
    summary = json.loads(capsys.readouterr().out)["summary"]
    assert summary["G0"]["mean"] == pytest.approx(1000.0, rel=0.02)
    assert summary["eta"]["mean"] == pytest.approx(1000.0, rel=0.05)
