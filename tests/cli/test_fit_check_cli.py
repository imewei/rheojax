"""``--fit-check`` on ``rheojax bayesian`` and ``fit_check`` in YAML pipelines."""

from __future__ import annotations

import json
import re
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
    # not given: not passed to fit_bayesian, reported as off
    assert create_parser().parse_args(["d.csv", "--model", "m"]).fit_check is None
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
    path = _yaml(in_tmp, "raise", "bundle")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        code = run_pipeline(path)
    assert code == 1
    captured = capsys.readouterr()
    assert "Pipeline execution failed: fit check" in captured.out + captured.err
    # the draws of the suspect run are on disk, not only the summaries
    with np.load(in_tmp / "bundle" / "results" / "posterior_samples.npz") as npz:
        assert {"Ge", "Gm", "eta"} <= set(npz.files)
        assert all(npz[name].size == 100 for name in ("Ge", "Gm", "eta"))


def test_yaml_bad_fit_check_fails_before_running(in_tmp, capsys):
    code = run_pipeline(_yaml(in_tmp, "bogus", None))
    captured = capsys.readouterr()
    assert code == 1
    assert "fit_check must be 'warn', 'raise' or 'off'" in captured.out + captured.err


def _text_cli(csv, *extra):
    return [a for a in _cli(csv, *extra) if a != "--json"]


def test_text_output_shows_suspect_verdict_details(relaxation_csv, tmp_path):
    out = tmp_path / "out.txt"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        code = main(
            _text_cli(
                relaxation_csv,
                "--fit-check",
                "warn",
                "--no-warm-start",
                "--output",
                str(out),
            )
        )
    assert code == 0
    text = out.read_text()
    assert "Fit check: suspect" in text
    assert "  Reason: " in text
    assert re.search(r"Bad draw fraction: [\d.]+ \(100 draws scored\)", text)
    assert re.search(r"Sample error \(median RMS\): real=[\d.e+-]+", text)
    assert re.search(r"Reference error \(RMS\): real=[\d.e+-]+", text)
    assert "Warm start: requested=" in text


def test_text_output_shows_not_checked_reason(relaxation_csv, tmp_path, monkeypatch):
    original = Zener.fit_bayesian

    def unchecked(self, *a, **k):
        result = original(self, *a, **k)
        result.fit_check = FitCheck(
            status="not_checked", reason="too few data for the check"
        )
        return result

    monkeypatch.setattr(Zener, "fit_bayesian", unchecked)
    out = tmp_path / "out.txt"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert main(_text_cli(relaxation_csv, "--output", str(out))) == 0
    text = out.read_text()
    assert "Fit check: not_checked" in text
    assert "Reason: too few data for the check" in text


# Hand-written YAML: PyYAML reads a plain `off` as the boolean False.
PLAIN_OFF_STEP = """\
version: "1"
name: plain off
steps:
  - type: load
    file: relax.csv
  - type: fit
    model: zener
  - type: bayesian
    fit_check: off
    warm_start: false
"""

PLAIN_OFF_DEFAULTS = """\
version: "1"
name: plain off
defaults:
  fit_check: off
steps:
  - type: load
    file: relax.csv
  - type: fit
    model: zener
  - type: bayesian
    warm_start: false
"""


def _bayesian_kwargs(text, tmp_path):
    from rheojax.cli._yaml_runner import config_to_builder
    from rheojax.cli._yaml_schema import load_config

    path = tmp_path / "plain.yaml"
    path.write_text(text)
    return dict(
        next(
            k for t, k in config_to_builder(load_config(path)).steps if t == "bayesian"
        )
    )


@pytest.mark.parametrize("text", [PLAIN_OFF_STEP, PLAIN_OFF_DEFAULTS])
def test_yaml_plain_off_means_off(text, tmp_path):
    kwargs = _bayesian_kwargs(text, tmp_path)
    assert kwargs["fit_check"] == "off"
    assert kwargs["warm_start"] is False  # other booleans are untouched


def test_yaml_true_is_not_a_fit_check_mode(tmp_path):
    with pytest.raises(ValueError, match="fit_check must be 'warn', 'raise' or 'off'"):
        _bayesian_kwargs(
            PLAIN_OFF_STEP.replace("fit_check: off", "fit_check: true"), tmp_path
        )


TRANSFORM_BOOL = """\
version: "1"
name: transform keeps its own flag
steps:
  - type: load
    file: relax.csv
  - type: transform
    name: mastercurve
    fit_check: false
  - type: fit
    model: zener
  - type: bayesian
    fit_check: off
"""


def _loaded(text, tmp_path):
    from rheojax.cli._yaml_schema import load_config

    path = tmp_path / "transform.yaml"
    path.write_text(text)
    return load_config(path)


def _transform_kwargs(config):
    from rheojax.cli._yaml_runner import config_to_builder

    return next(k for t, k in config_to_builder(config).steps if t == "transform")


def test_transform_boolean_passes_through_loader_and_runner(tmp_path):
    config = _loaded(TRANSFORM_BOOL, tmp_path)
    assert config.steps[1]["fit_check"] is False
    assert _transform_kwargs(config)["fit_check"] is False
    # the Bayesian step in the same file is still normalised
    assert config.steps[3]["fit_check"] == "off"


def test_override_of_transform_boolean_stays_boolean(tmp_path):
    from rheojax.cli._yaml_runner import apply_overrides

    config = apply_overrides(
        _loaded(TRANSFORM_BOOL, tmp_path), ["steps.1.fit_check=false"]
    )
    assert _transform_kwargs(config)["fit_check"] is False


def test_override_off_in_bayesian_step_is_off(tmp_path):
    from rheojax.cli._yaml_runner import apply_overrides, config_to_builder

    config = apply_overrides(
        _loaded(TRANSFORM_BOOL, tmp_path), ["steps.3.fit_check=false"]
    )
    kwargs = next(k for t, k in config_to_builder(config).steps if t == "bayesian")
    assert kwargs["fit_check"] == "off"


@pytest.mark.parametrize(
    "text",
    [
        PLAIN_OFF_STEP.replace("fit_check: off", "fit_check: bogus"),
        PLAIN_OFF_DEFAULTS.replace("fit_check: off", "fit_check: bogus"),
    ],
    ids=["step", "defaults"],
)
def test_validate_and_dry_run_reject_a_bad_fit_check(text, tmp_path, capsys):
    import argparse

    from rheojax.cli._yaml_runner import run_pipeline
    from rheojax.cli.cmd_pipeline import run_validate

    path = tmp_path / "bad.yaml"
    path.write_text(text)
    assert run_validate(argparse.Namespace(config=path)) == 1
    assert run_pipeline(path, dry_run=True) == 1
    assert "fit_check must be 'warn', 'raise' or 'off'" in capsys.readouterr().err


def test_override_to_a_bad_fit_check_is_rejected_before_the_run(tmp_path, capsys):
    from rheojax.cli._yaml_runner import run_pipeline

    path = tmp_path / "ok.yaml"
    path.write_text(PLAIN_OFF_STEP)
    assert run_pipeline(path, ["steps.2.fit_check=bogus"], dry_run=True) == 1
    assert "fit_check must be" in capsys.readouterr().err


def test_text_report_marks_an_internal_failure():
    import dataclasses

    from rheojax.cli.bayesian import _fit_check_lines

    failed = FitCheck(status="not_checked", reason="setup blew up", error=True)
    lines = _fit_check_lines(dataclasses.asdict(failed))
    assert any("the check itself failed" in line for line in lines)
    plain = FitCheck(status="not_checked", reason="too few data")
    assert not any(
        "the check itself failed" in line
        for line in _fit_check_lines(dataclasses.asdict(plain))
    )


def _lock_the_model(monkeypatch):
    """Make the check's setup fail (a lock cannot be copied): an internal failure."""
    import threading

    original = Zener.fit_bayesian

    def locked(self, *a, **k):
        self._lock = threading.Lock()
        return original(self, *a, **k)

    monkeypatch.setattr(Zener, "fit_bayesian", locked)


@pytest.mark.parametrize("promoted", [False, True], ids=["plain", "promoted"])
def test_internal_check_failure_keeps_the_result_and_exits_zero(
    relaxation_csv, tmp_path, monkeypatch, capsys, promoted
):
    from rheojax.core.fit_check import FitCheckWarning

    _lock_the_model(monkeypatch)
    out = tmp_path / "out.json"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if promoted:  # -W error::rheojax.core.fit_check.FitCheckWarning
            warnings.simplefilter("error", FitCheckWarning)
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
    assert code == 0
    check = json.loads(out.read_text())["fit_check"]
    assert check["status"] == "not_checked" and check["error"] is True
    if promoted:
        assert "could not run" in capsys.readouterr().err


def test_promoted_suspect_warn_keeps_the_result_and_exits_zero(
    relaxation_csv, tmp_path
):
    from rheojax.core.fit_check import FitCheckWarning

    out = tmp_path / "out.json"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.simplefilter("error", FitCheckWarning)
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
    # Only a FitCheckError (suspect under "raise") fails the command.
    assert code == 0
    assert json.loads(out.read_text())["fit_check"]["status"] == "suspect"


def test_promoted_warning_without_a_stored_result_writes_nothing_and_fails(
    relaxation_csv, tmp_path, monkeypatch
):
    from rheojax.core.fit_check import FitCheckWarning

    def warns(self, *a, **k):
        self._bayesian_result = None
        raise FitCheckWarning("fit check could not run")

    monkeypatch.setattr(Zener, "fit_bayesian", warns)
    out = tmp_path / "out.json"
    code = main(_cli(relaxation_csv, "--fit-check", "warn", "--output", str(out)))
    assert code == 1
    assert not out.exists()


def test_yaml_failure_after_a_held_fit_check_error_shows_both(
    in_tmp, cold_start, capsys, monkeypatch
):
    from rheojax.pipeline import Pipeline

    def failing_export(_self, *_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(Pipeline, "export", failing_export)
    path = _yaml(in_tmp, "raise", "bundle")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        code = run_pipeline(path)
    captured = capsys.readouterr()
    shown = " ".join((captured.out + captured.err).split())
    assert code == 1
    assert "disk full" in shown
    assert "An earlier fit check failed" in shown
