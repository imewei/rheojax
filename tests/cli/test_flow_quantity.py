"""CLI and YAML fits pick or check the flow-curve quantity the model needs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from rheojax.cli._yaml_runner import config_to_builder
from rheojax.cli._yaml_schema import load_config
from rheojax.cli.bayesian import main as bayes_main
from rheojax.cli.cmd_batch import main as batch_main
from rheojax.cli.fit import main as fit_main

FLOW_TXT = str(Path(__file__).parent.parent / "fixtures" / "trios" / "flow_ramp.txt")


def _fit(capsys, *argv):
    rc = fit_main([FLOW_TXT, "--json", *argv])
    cap = capsys.readouterr()
    return rc, cap


@pytest.mark.unit
def test_stress_model_on_txt_loads_the_stress_column(capsys):
    rc, cap = _fit(capsys, "-m", "bingham")
    assert rc == 0, cap.err
    p = json.loads(cap.out)["parameters"]
    # stress = 24.66 + 0.79*rate is the best Bingham line through the power-law ramp
    assert p["sigma_y"] == pytest.approx(24.66, rel=1e-2)


@pytest.mark.unit
def test_viscosity_model_on_txt_loads_the_viscosity_column(capsys):
    rc, cap = _fit(capsys, "-m", "power_law")
    assert rc == 0, cap.err
    p = json.loads(cap.out)["parameters"]
    assert p["n"] == pytest.approx(0.5, abs=1e-2)
    assert p["K"] == pytest.approx(10.0, rel=1e-2)


@pytest.mark.unit
@pytest.mark.parametrize(
    "model,col,held,wanted",
    [
        ("bingham", "Viscosity", "viscosity", "stress"),
        ("power_law", "Shear Stress", "stress", "viscosity"),
    ],
)
def test_explicit_y_col_of_the_wrong_quantity_is_rejected(
    capsys, model, col, held, wanted
):
    rc, cap = _fit(capsys, "-m", model, "--y-col", col)
    assert rc == 1
    assert f"fits flow-curve {wanted}" in cap.err
    assert f"data holds {held}" in cap.err


@pytest.mark.unit
def test_csv_stress_for_viscosity_model_is_rejected(tmp_path, capsys):
    rate = np.geomspace(0.1, 10, 12)
    csv = tmp_path / "flow.csv"
    csv.write_text(
        "Shear Rate (1/s),Shear Stress (Pa)\n"
        + "\n".join(f"{r},{10 * r**0.5}" for r in rate)
        + "\n"
    )
    rc = fit_main([str(csv), "-m", "power_law", "--test-mode", "flow_curve", "--json"])
    assert rc == 1
    assert "fits flow-curve viscosity" in capsys.readouterr().err


@pytest.mark.unit
def test_bayesian_cli_rejects_wrong_quantity(capsys):
    rc = bayes_main(
        [
            FLOW_TXT,
            "-m",
            "bingham",
            "--y-col",
            "Viscosity",
            "--warmup",
            "5",
            "--samples",
            "5",
            "--chains",
            "1",
            "--json",
        ]
    )
    assert rc == 1
    assert "fits flow-curve stress" in capsys.readouterr().err


@pytest.mark.unit
def test_batch_selects_quantity_and_reports_mismatch(tmp_path, capsys):
    rc = batch_main([FLOW_TXT, "-m", "bingham", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert out[0]["status"] == "success"
    assert out[0]["parameters"]["sigma_y"] == pytest.approx(24.66, rel=1e-2)

    rc = batch_main([FLOW_TXT, "-m", "bingham", "--y-col", "Viscosity", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert rc != 0
    assert "fits flow-curve stress" in out[0]["error"]


@pytest.mark.unit
def test_yaml_quantity_key_selects_the_column(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "flow_ramp.txt").write_text(Path(FLOW_TXT).read_text())
    cfg = tmp_path / "p.yaml"
    cfg.write_text(
        'version: "1"\nname: t\nsteps:\n  - type: load\n    file: flow_ramp.txt\n'
        "    quantity: stress\n  - type: fit\n    model: bingham\n"
    )
    pipeline = config_to_builder(load_config(cfg)).build()
    assert pipeline._last_model.parameters["sigma_y"].value == pytest.approx(
        24.66, rel=1e-2
    )


@pytest.mark.unit
def test_yaml_wrong_quantity_fails_with_a_clear_message(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "flow_ramp.txt").write_text(Path(FLOW_TXT).read_text())
    cfg = tmp_path / "p.yaml"
    cfg.write_text(
        'version: "1"\nname: t\nsteps:\n  - type: load\n    file: flow_ramp.txt\n'
        "  - type: fit\n    model: bingham\n"
    )
    with pytest.raises(ValueError, match="fits flow-curve stress"):
        config_to_builder(load_config(cfg)).build()
