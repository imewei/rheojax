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
