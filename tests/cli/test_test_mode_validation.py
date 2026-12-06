"""CLI-1: --test-mode / YAML test_mode must be validated, not silently ignored."""

from __future__ import annotations

import pytest

from rheojax.cli import bayesian, cmd_batch, cmd_load, fit
from rheojax.cli._yaml_schema import PipelineConfig, validate_config


@pytest.mark.parametrize("module", [fit, bayesian, cmd_batch, cmd_load])
def test_parser_rejects_typo(module, capsys):
    argv = ["x.csv", "--test-mode", "creeep"]
    if module is not cmd_load:
        argv += ["--model", "maxwell"]
    with pytest.raises(SystemExit) as exc:
        module.create_parser().parse_args(argv)
    assert exc.value.code != 0  # nosec B101
    assert "invalid test mode" in capsys.readouterr().err  # nosec B101


@pytest.mark.parametrize("module", [fit, bayesian, cmd_batch, cmd_load])
def test_parser_accepts_valid_mode_case_insensitive(module):
    argv = ["x.csv", "--test-mode", "Creep"]
    if module is not cmd_load:
        argv += ["--model", "maxwell"]
    assert module.create_parser().parse_args(argv).test_mode == "creep"  # nosec B101


def _cfg(**defaults):
    return PipelineConfig(
        version="1",
        name="t",
        defaults=defaults,
        steps=[
            {"type": "load", "file": "a.csv"},
            {"type": "fit", "model": "maxwell"},
        ],
    )


def test_yaml_default_test_mode_typo_is_error():
    errors = validate_config(_cfg(test_mode="creeep"))
    assert any("invalid test_mode" in e for e in errors)  # nosec B101


def test_yaml_valid_test_mode_passes():
    assert validate_config(_cfg(test_mode="creep")) == []  # nosec B101


def test_yaml_unknown_defaults_key_is_error():
    """defaults.model is not mergeable into any step; must not be dropped silently."""
    errors = validate_config(_cfg(model="zener"))
    assert any("unsupported key" in e and "model" in e for e in errors)  # nosec B101


@pytest.mark.parametrize(
    "step",
    [
        {"type": "fit", "model": "no_such_model"},
        {"type": "transform", "name": "no_such_transform"},
    ],
)
def test_yaml_unknown_model_or_transform_is_error(step):
    """`pipeline validate` must reject what `run` rejects."""
    cfg = _cfg()
    cfg.steps = [{"type": "load", "file": "a.csv"}, step]
    errors = validate_config(cfg)
    assert any("not found in registry" in e for e in errors)  # nosec B101
