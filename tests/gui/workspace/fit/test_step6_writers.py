from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from rheojax.gui.foundation.library import DatasetLibrary
from rheojax.gui.foundation.state import FitState
from rheojax.gui.workspace.fit.step6_export import ExportStep


class _RheoData:
    def __init__(self, x, y):
        self.x = x
        self.y = y


def test_export_bundle_writes_expected_files(qtbot, tmp_path, monkeypatch):
    st = FitState(
        model_key="power_law",
        protocol="flow_curve",
        data_ref="d1",
        nlsq_result={
            "params": {"a": 1.0},
            "r_squared": 0.9,
            "x": [1.0, 2.0],
            "y": [1.0, 2.0],
            "y_fit": [1.1, 1.9],
        },
    )
    lib = DatasetLibrary()
    step = ExportStep(st, lib)
    qtbot.addWidget(step)

    written = step.export_bundle(tmp_path)

    assert written["parameters"].exists()
    assert written["fitted_curve"].exists()
    assert "posterior_samples" not in written  # no NUTS result -> no posterior file


def test_export_bundle_includes_posterior_when_nuts_ran(qtbot, tmp_path):
    import numpy as np

    st = FitState(
        model_key="power_law",
        protocol="flow_curve",
        data_ref="d1",
        nlsq_result={
            "params": {"a": 1.0},
            "r_squared": 0.9,
            "x": [1.0, 2.0],
            "y": [1.0, 2.0],
            "y_fit": [1.1, 1.9],
        },
        nuts_result={
            "posterior_samples": {"a": list(np.random.default_rng(0).normal(size=400))},
            "sample_stats": {"diverging": [False] * 400},
            "num_chains": 4,
            "verdict": {"converged": True, "reasons": []},
        },
    )
    lib = DatasetLibrary()
    step = ExportStep(st, lib)
    qtbot.addWidget(step)

    written = step.export_bundle(tmp_path)
    assert written["posterior_samples"].exists()
    assert written["posterior_samples"].suffix == ".nc"
    # Regression: bundle_manifest() promises "diagnostics" whenever NUTS ran,
    # but export_bundle() never actually wrote a diagnostics file (only
    # folded the verdict into provenance.json).
    assert written["diagnostics"].exists()
    import json

    diagnostics = json.loads(written["diagnostics"].read_text())
    assert diagnostics["verdict"] == {"converged": True, "reasons": []}


def test_bundle_manifest_and_export_bundle_no_diagnostics_without_nuts(qtbot, tmp_path):
    st = FitState(
        model_key="power_law",
        protocol="flow_curve",
        data_ref="d1",
        nlsq_result={
            "params": {"a": 1.0},
            "r_squared": 0.9,
            "x": [1.0, 2.0],
            "y": [1.0, 2.0],
            "y_fit": [1.1, 1.9],
        },
    )
    lib = DatasetLibrary()
    step = ExportStep(st, lib)
    qtbot.addWidget(step)

    assert "diagnostics" not in step.bundle_manifest()
    written = step.export_bundle(tmp_path)
    assert "diagnostics" not in written


def test_export_bundle_splits_complex_oscillation_fit(qtbot, tmp_path):
    import numpy as np

    st = FitState(
        model_key="maxwell",
        protocol="oscillation",
        data_ref="d1",
        nlsq_result={
            "params": {"G0": 1.0},
            "x": [0.1, 1.0],
            "y_fit": np.array([1.0 + 0.5j, 2.0 + 0.25j]),
        },
    )
    step = ExportStep(st, DatasetLibrary())
    qtbot.addWidget(step)

    path = step.export_bundle(tmp_path)["fitted_curve"]

    lines = path.read_text().splitlines()
    assert lines[0] == "x,G_prime,G_double_prime"
    assert "j" not in path.read_text()
    np.testing.assert_allclose(
        np.loadtxt(path, delimiter=",", skiprows=1),
        [[0.1, 1.0, 0.5], [1.0, 2.0, 0.25]],
    )


def test_export_bundle_splits_real_two_column_oscillation_fit(qtbot, tmp_path):
    """Real (N, 2) [G', G''] predictions (fractional models) -> 3 columns."""
    import numpy as np
    import pandas as pd

    st = FitState(
        model_key="fractional_maxwell_gel",
        protocol="oscillation",
        data_ref="d1",
        nlsq_result={
            "params": {"G0": 1.0},
            "x": [0.1, 1.0],
            "y_fit": np.array([[1.0, 0.5], [2.0, 0.25]]),
        },
    )
    step = ExportStep(st, DatasetLibrary())
    qtbot.addWidget(step)

    path = step.export_bundle(tmp_path)["fitted_curve"]

    df = pd.read_csv(path)
    assert list(df.columns) == ["x", "G_prime", "G_double_prime"]
    np.testing.assert_allclose(df.to_numpy(), [[0.1, 1.0, 0.5], [1.0, 2.0, 0.25]])
