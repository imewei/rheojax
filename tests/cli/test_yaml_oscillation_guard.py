"""YAML `run` path applies the same oscillation-observable guard as `fit`."""

from __future__ import annotations

import numpy as np
import pytest

from rheojax.cli._common import oscillation_shape_error
from rheojax.cli._yaml_runner import run_pipeline


def _write_saos(path):
    w = np.logspace(-1, 2, 20)
    gp = 1000.0 * w**2 / (1 + w**2)
    gpp = 1000.0 * w / (1 + w**2)
    path.write_text(
        "omega,Gp,Gpp,Gmag\n"
        + "\n".join(f"{a},{b},{c},{np.hypot(b, c)}" for a, b, c in zip(w, gp, gpp))
        + "\n"
    )


def _config(tmp_path, load_extra="", fit_extra="", defaults="test_mode: oscillation"):
    if not (tmp_path / "saos.csv").exists():
        _write_saos(tmp_path / "saos.csv")
    cfg = tmp_path / "p.yaml"
    cfg.write_text(
        f"""version: "1"
name: t
defaults:
  {defaults}
steps:
  - type: load
    file: saos.csv
    x_col: omega
{load_extra}
  - type: fit
    model: maxwell
{fit_extra}
"""
    )
    return cfg


@pytest.fixture(autouse=True)
def _in_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


@pytest.mark.unit
def test_storage_modulus_column_rejected(tmp_path, capsys):
    cfg = _config(tmp_path, load_extra="    y_col: Gp")
    assert run_pipeline(str(cfg)) == 1
    assert "magnitude" in capsys.readouterr().err


@pytest.mark.unit
def test_inherited_mode_from_load_step_rejected(tmp_path, capsys):
    cfg = _config(
        tmp_path, load_extra="    y_col: Gp\n    test_mode: oscillation", defaults="{}"
    )
    assert run_pipeline(str(cfg)) == 1
    assert "magnitude" in capsys.readouterr().err


@pytest.mark.unit
def test_explicit_fit_mode_rejected(tmp_path, capsys):
    cfg = _config(
        tmp_path,
        load_extra="    y_col: Gp",
        fit_extra="    test_mode: oscillation",
        defaults="{}",
    )
    assert run_pipeline(str(cfg)) == 1
    assert "magnitude" in capsys.readouterr().err


@pytest.mark.unit
def test_two_column_input_accepted(tmp_path):
    cfg = _config(tmp_path, load_extra="    y_cols: [Gp, Gpp]")
    assert run_pipeline(str(cfg)) == 0


@pytest.mark.unit
def test_explicit_magnitude_accepted_and_fits(tmp_path, capsys):
    cfg = _config(
        tmp_path, load_extra="    y_col: Gmag", fit_extra="    magnitude: true"
    )
    assert run_pipeline(str(cfg)) == 0


@pytest.mark.unit
def test_magnitude_via_defaults_accepted(tmp_path):
    cfg = _config(
        tmp_path,
        load_extra="    y_col: Gmag",
        defaults="test_mode: oscillation\n  magnitude: true",
    )
    assert run_pipeline(str(cfg)) == 0


@pytest.mark.unit
def test_magnitude_on_two_column_data_rejected(tmp_path, capsys):
    cfg = _config(
        tmp_path, load_extra="    y_cols: [Gp, Gpp]", fit_extra="    magnitude: true"
    )
    assert run_pipeline(str(cfg)) == 1
    assert "expects a single real" in " ".join(capsys.readouterr().err.split())


@pytest.mark.unit
def test_non_boolean_magnitude_rejected_by_schema(tmp_path, capsys):
    cfg = _config(
        tmp_path, load_extra="    y_col: Gmag", fit_extra='    magnitude: "yes"'
    )
    assert run_pipeline(str(cfg)) == 1


@pytest.mark.unit
def test_generalized_maxwell_rejects_magnitude(tmp_path, capsys):
    cfg = _config(
        tmp_path, load_extra="    y_col: Gmag", fit_extra="    magnitude: true"
    )
    cfg.write_text(cfg.read_text().replace("maxwell", "generalized_maxwell", 1))
    assert run_pipeline(str(cfg)) == 1
    assert "generalized_maxwell" in capsys.readouterr().err


@pytest.mark.unit
def test_stacked_gp_gpp_layout_still_valid():
    x = np.arange(5.0)
    assert oscillation_shape_error(np.ones(10), "oscillation", x=x) is None
    assert oscillation_shape_error(np.ones(5), "oscillation", x=x)
    assert oscillation_shape_error(np.ones(5), "oscillation", True, x=x) is None


@pytest.mark.unit
def test_non_oscillation_modes_untouched(tmp_path):
    p = tmp_path / "relax.csv"
    p.write_text(
        "t,G\n"
        + "\n".join(f"{t},{1000 * np.exp(-t)}" for t in np.linspace(0.1, 5, 15))
        + "\n"
    )
    cfg = tmp_path / "r.yaml"
    cfg.write_text(
        'version: "1"\nname: r\ndefaults:\n  test_mode: relaxation\nsteps:\n'
        "  - type: load\n    file: relax.csv\n    x_col: t\n    y_col: G\n"
        "  - type: fit\n    model: maxwell\n"
    )
    assert run_pipeline(str(cfg)) == 0
