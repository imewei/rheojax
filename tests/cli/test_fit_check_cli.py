"""``--fit-check`` on ``rheojax bayesian`` and ``fit_check`` in YAML pipelines."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest
import yaml

from rheojax.cli._yaml_runner import run_pipeline
from rheojax.cli.bayesian import create_parser, main
from rheojax.core.fit_check import FitCheck
from rheojax.core.jax_config import safe_import_jax
from rheojax.core.test_modes import TestMode
from rheojax.models import Zener

_, jnp = safe_import_jax()

pytestmark = pytest.mark.filterwarnings(
    "ignore:Bayesian fit has questionable convergence:RuntimeWarning",
    "ignore:NUTS is starting without an NLSQ warm start",
)

TRUE = np.array([100.0, 1000.0, 1000.0])  # Ge, Gm, eta; far from model defaults
SAMPLING = ["--warmup", "100", "--samples", "100", "--chains", "1"]


@pytest.fixture
def relaxation_csv(tmp_path):
    t = np.logspace(-2.0, 2.0, 30)
    pred = np.asarray(
        Zener().model_function(t, jnp.asarray(TRUE), TestMode.RELAXATION)
    ).real
    y = pred * (1 + 0.01 * np.random.default_rng(0).standard_normal(t.size))
    path = tmp_path / "relax.csv"
    path.write_text(
        "time,G_t\n" + "\n".join(f"{a:.17g},{b:.17g}" for a, b in zip(t, y)) + "\n"
    )
    return path


def _cli(csv, *extra):
    return [
        str(csv),
        "--model",
        "zener",
        "--test-mode",
        "relaxation",
        "--x-col",
        "time",
        "--y-col",
        "G_t",
        "--json",
        *SAMPLING,
        *extra,
    ]


def test_parser_default_and_rejects_bad_value(capsys):
    assert create_parser().parse_args(["d.csv", "--model", "m"]).fit_check == "off"
    with pytest.raises(SystemExit):
        create_parser().parse_args(["d.csv", "--model", "m", "--fit-check", "bogus"])
    assert "invalid choice" in capsys.readouterr().err


def test_cli_json_has_fit_check(relaxation_csv, tmp_path):
    out = tmp_path / "out.json"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        code = main(
            _cli(
                relaxation_csv,
                "--fit-check",
                "warn",
                "--no-warm-start",
                "--output",
                str(out),
            )
        )
    assert code == 0
    check = json.loads(out.read_text())["fit_check"]
    assert check["status"] == "suspect"
    assert check["bad_fraction"] > 0.02
    assert check["reason"]


def test_cli_raise_writes_output_then_exits_nonzero(relaxation_csv, tmp_path, capsys):
    out = tmp_path / "out.json"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        code = main(
            _cli(
                relaxation_csv,
                "--fit-check",
                "raise",
                "--no-warm-start",
                "--output",
                str(out),
            )
        )
    assert code == 1
    assert json.loads(out.read_text())["fit_check"]["status"] == "suspect"
    assert "fit check" in capsys.readouterr().err


def test_cli_off_reports_off(relaxation_csv, tmp_path):
    out = tmp_path / "out.json"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert main(_cli(relaxation_csv, "--output", str(out))) == 0
    assert json.loads(out.read_text())["fit_check"]["status"] == "off"


def test_cli_raise_not_checked_exits_zero(relaxation_csv, tmp_path, monkeypatch):
    """Only a suspect verdict fails the command; an unchecked one does not."""
    original = Zener.fit_bayesian

    def unchecked(self, *a, **k):
        result = original(self, *a, **k)
        result.fit_check = FitCheck(status="not_checked", reason="too few data")
        return result

    monkeypatch.setattr(Zener, "fit_bayesian", unchecked)
    out = tmp_path / "out.json"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        code = main(_cli(relaxation_csv, "--fit-check", "raise", "--output", str(out)))
    assert code == 0
    assert json.loads(out.read_text())["fit_check"]["status"] == "not_checked"


def _yaml(tmp_path, fit_check, export):
    """Pipeline config; paths are relative because the schema requires it."""
    cfg = {
        "version": "1",
        "name": "fit check",
        "steps": [
            {"type": "load", "file": "relax.csv", "x_col": "time", "y_col": "G_t"},
            {"type": "fit", "model": "zener", "test_mode": "relaxation"},
            {
                "type": "bayesian",
                "test_mode": "relaxation",
                "num_warmup": 100,
                "num_samples": 100,
                "num_chains": 1,
                "fit_check": fit_check,
            },
        ],
    }
    if export:
        cfg["steps"].append({"type": "export", "output": export})
    path = tmp_path / "pipeline.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.fixture
def in_tmp(relaxation_csv, monkeypatch):
    monkeypatch.chdir(relaxation_csv.parent)
    return relaxation_csv.parent


@pytest.fixture
def cold_start(monkeypatch):
    """Start NUTS far from the NLSQ optimum so the fit check finds it suspect."""
    original = Zener.fit_bayesian

    def cold(self, *a, **k):
        k["initial_values"] = {"Ge": 1e4, "Gm": 1e5, "eta": 1e3}
        return original(self, *a, **k)

    monkeypatch.setattr(Zener, "fit_bayesian", cold)


def test_yaml_accepts_fit_check_key(in_tmp):
    from rheojax.cli._yaml_schema import load_config, validate_config

    path = _yaml(in_tmp, "warn", None)
    validate_config(load_config(path))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert run_pipeline(path) == 0


def test_yaml_raise_runs_export_then_fails(in_tmp, cold_start, capsys):
    path = _yaml(in_tmp, "raise", "bundle.xlsx")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        code = run_pipeline(path)
    assert code == 1
    assert (in_tmp / "bundle.xlsx").exists()
    captured = capsys.readouterr()
    assert "Pipeline execution failed: fit check" in captured.out + captured.err


def test_yaml_bad_fit_check_fails_before_running(in_tmp, capsys):
    code = run_pipeline(_yaml(in_tmp, "bogus", None))
    captured = capsys.readouterr()
    assert code == 1
    assert "fit_check must be 'warn', 'raise' or 'off'" in captured.out + captured.err
