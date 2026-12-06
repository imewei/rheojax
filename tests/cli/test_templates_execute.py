"""Every shipped `pipeline init` template runs end to end on matching data."""

from __future__ import annotations

import numpy as np
import pytest
import yaml

from rheojax.cli._templates import get_template, list_templates
from rheojax.cli._yaml_runner import run_pipeline


def _write_data(root):
    t = np.linspace(0.05, 5.0, 25)
    relax = "time,G_t\n" + "\n".join(f"{a},{1000 * np.exp(-a)}" for a in t) + "\n"
    creep = "time,gamma\n" + "\n".join(f"{a},{0.001 + 0.001 * a}" for a in t) + "\n"
    w = np.logspace(-1, 2, 30)
    gp, gpp = 1000 * w**2 / (1 + w**2), 1000 * w / (1 + w**2)
    saos = "omega,G_prime,G_double_prime\n" + "\n".join(
        f"{a},{b},{c}" for a, b, c in zip(w, gp, gpp)
    )
    (root / "data").mkdir()
    (root / "data.csv").write_text(relax)
    (root / "data" / "sample.csv").write_text(relax)
    (root / "creep.csv").write_text(creep)
    (root / "saos.csv").write_text(saos + "\n")
    (root / "tts_data.csv").write_text(saos + "\n")


@pytest.mark.unit
@pytest.mark.parametrize("name", [t["name"] for t in list_templates()])
def test_template_runs_end_to_end(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write_data(tmp_path)
    cfg = tmp_path / "pipeline.yaml"
    cfg.write_text(get_template(name))
    steps = yaml.safe_load(cfg.read_text())["steps"]
    # shrink NUTS so the test exercises wiring, not sampling quality
    overrides = []
    for i, step in enumerate(steps):
        if step["type"] == "bayesian":
            overrides += [
                f"steps.{i}.num_warmup=20",
                f"steps.{i}.num_samples=20",
                f"steps.{i}.num_chains=1",
            ]
    assert run_pipeline(str(cfg), overrides=overrides) == 0
