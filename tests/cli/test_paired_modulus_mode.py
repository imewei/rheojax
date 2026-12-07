"""Paired-modulus oscillation data keeps the oscillation protocol everywhere."""

from __future__ import annotations

import json

import numpy as np
import pytest

from rheojax.cli._yaml_runner import config_to_builder
from rheojax.cli._yaml_schema import load_config
from rheojax.cli.bayesian import main as bayes_main
from rheojax.cli.fit import main as fit_main

W = np.logspace(-2, 2, 20)
G = 1e4 * (1j * W * 0.1) / (1 + 1j * W * 0.1)


@pytest.fixture
def paired_csv(tmp_path):
    p = tmp_path / "paired.csv"
    p.write_text(
        "omega,Gp,Gpp\n"
        + "\n".join(f"{w},{g.real},{g.imag}" for w, g in zip(W, G))
        + "\n"
    )
    return p


@pytest.mark.unit
@pytest.mark.parametrize("tagged", [True, False])
def test_cli_fit_recovers_oscillation_parameters(paired_csv, capsys, tagged):
    argv = [str(paired_csv), "-m", "maxwell", "--x-col", "omega", "--y-cols", "Gp,Gpp"]
    argv += ["--json"] + (["--test-mode", "oscillation"] if tagged else [])
    assert fit_main(argv) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["test_mode"] == "oscillation"
    assert out["parameters"]["G0"] == pytest.approx(1e4, rel=1e-3)
    assert out["parameters"]["eta"] == pytest.approx(1e3, rel=1e-3)


@pytest.mark.unit
@pytest.mark.parametrize("tagged", [True, False])
def test_cli_bayesian_samples_oscillation(paired_csv, capsys, tagged):
    argv = [str(paired_csv), "-m", "maxwell", "--x-col", "omega", "--y-cols", "Gp,Gpp"]
    argv += ["--warmup", "40", "--samples", "40", "--chains", "1", "--json"]
    argv += ["--test-mode", "oscillation"] if tagged else []
    assert bayes_main(argv) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["test_mode"] == "oscillation"
    assert out["summary"]["G0"]["mean"] == pytest.approx(1e4, rel=0.05)


@pytest.mark.unit
@pytest.mark.parametrize("tagged", [True, False])
def test_yaml_runner_fits_oscillation(paired_csv, tmp_path, monkeypatch, tagged):
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "p.yaml"
    mode = "    test_mode: oscillation\n" if tagged else ""
    cfg.write_text(
        'version: "1"\nname: t\nsteps:\n  - type: load\n    file: paired.csv\n'
        f"    x_col: omega\n    y_cols: [Gp, Gpp]\n{mode}"
        "  - type: fit\n    model: maxwell\n"
    )
    pipeline = config_to_builder(load_config(cfg)).build()
    assert pipeline._last_model.parameters["G0"].value == pytest.approx(1e4, rel=1e-3)
    assert pipeline._last_model.parameters["eta"].value == pytest.approx(1e3, rel=1e-3)
