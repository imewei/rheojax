"""NUTS diagnostics: worst-chain BFMI, single-chain R-hat, strict JSON (E2E-2, E2E-5)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

pytest.importorskip("PySide6")

from rheojax.gui.foundation.metrics import bfmi, worst_chain_bfmi
from rheojax.gui.foundation.strict_json import dumps_strict
from rheojax.gui.jobs.subprocess_bayesian import _nan_to_none
from rheojax.gui.workspace.fit.step4_nuts import _diagnostics_verdict


def _healthy(rng, n=400):
    return rng.normal(size=n)


def _sticky(n=400):
    # Slowly drifting energy: tiny increments relative to the variance.
    return np.linspace(0.0, 10.0, n)


def test_worst_chain_bfmi_is_not_diluted_by_healthy_chains():
    rng = np.random.default_rng(0)
    energy = np.stack([_healthy(rng), _healthy(rng), _healthy(rng), _sticky()])
    assert bfmi(energy[3]) < 0.3
    assert np.mean([bfmi(c) for c in energy]) > 0.3  # the old mean passes
    assert worst_chain_bfmi(energy) == pytest.approx(bfmi(energy[3]))


def test_flat_energy_is_split_by_num_chains_or_marked_unavailable():
    rng = np.random.default_rng(1)
    energy = np.stack([_healthy(rng), _sticky()])
    flat = energy.reshape(-1)
    assert worst_chain_bfmi(flat, 2) == pytest.approx(bfmi(energy[1]))
    assert math.isnan(worst_chain_bfmi(flat, 3))  # 800 not divisible by 3


def test_verdict_flags_bad_chain_from_energy_array_and_invalid_diagnostics():
    rng = np.random.default_rng(2)
    energy = np.stack([_healthy(rng), _healthy(rng), _sticky()])
    v = _diagnostics_verdict(
        {"sample_stats": {"energy": energy}, "num_chains": 3, "divergences": 0}
    )
    assert not v["converged"] and "BFMI too low" in v["reasons"]

    v = _diagnostics_verdict({"diagnostics_valid": False, "divergences": 0})
    assert not v["converged"]
    assert v["reasons"] == ["diagnostics could not be validated"]


def test_single_chain_reports_rhat_unavailable_not_too_high():
    v = _diagnostics_verdict(
        {
            "num_chains": 1,
            "r_hat": {"a": None, "b": None},
            "ess": {"a": 500.0, "b": 500.0},
            "divergences": 0,
            "bfmi": 0.9,
        }
    )
    assert "r_hat unavailable (single chain)" in v["reasons"]
    assert not any("too high" in r for r in v["reasons"])


def test_multichain_nan_rhat_is_unavailable_and_finite_values_kept():
    v = _diagnostics_verdict(
        {
            "num_chains": 4,
            "r_hat": {"a": 1.0, "b": float("nan"), "c": 1.5},
            "ess": {"a": 900.0},
            "divergences": 0,
            "bfmi": 0.9,
        }
    )
    assert "r_hat unavailable for b" in v["reasons"]
    assert "r_hat too high for c" in v["reasons"]
    assert "r_hat too high for b" not in v["reasons"]


def test_nan_to_none_keeps_finite_values():
    out = _nan_to_none({"a": 1.01, "b": float("nan"), "c": np.float64("inf")})
    assert out == {"a": 1.01, "b": None, "c": None}


def test_dumps_strict_writes_null_not_bare_nan():
    payload = {
        "r_hat": {"a": float("nan"), "b": np.float64(1.0)},
        "x": np.array([np.nan, 2.0]),
    }
    text = dumps_strict(payload)
    assert "NaN" not in text

    # A strict parser (rejecting NaN/Infinity constants) must accept it.
    def reject(c):
        raise ValueError(c)

    assert json.loads(text, parse_constant=reject) == {
        "r_hat": {"a": None, "b": 1.0},
        "x": [None, 2.0],
    }


def _single_chain_state():
    from rheojax.gui.foundation.state import FitState

    return FitState(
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
            "posterior_samples": {"a": list(np.random.default_rng(0).normal(size=200))},
            "sample_stats": {"diverging": [False] * 200},
            "num_chains": 1,
            "r_hat": {"a": None},
            "ess": {"a": 150.0},
            "bfmi": float("nan"),
            "verdict": {
                "converged": False,
                "reasons": ["r_hat unavailable (single chain)"],
            },
        },
    )


def test_exported_diagnostics_json_is_strict_for_single_chain(qtbot, tmp_path):
    from rheojax.gui.foundation.library import DatasetLibrary
    from rheojax.gui.workspace.fit.step6_export import ExportStep

    step = ExportStep(_single_chain_state(), DatasetLibrary())
    qtbot.addWidget(step)
    written = step.export_bundle(tmp_path)

    def reject(c):
        raise ValueError(c)

    for key in ("diagnostics", "provenance"):
        data = json.loads(written[key].read_text(), parse_constant=reject)
        assert data is not None
    diag = json.loads(written["diagnostics"].read_text())
    assert diag["r_hat"] == {"a": None}
    assert diag["bfmi"] is None


def test_single_chain_summary_label_says_not_applicable(qtbot):
    from rheojax.gui.workspace.fit.step5_visualize import VisualizeStep

    step = VisualizeStep(_single_chain_state())
    qtbot.addWidget(step)
    step._refresh_diagnostics_summary()
    text = step._rhat_label.text()
    assert "N/A" in text and "too high" not in text.lower()
