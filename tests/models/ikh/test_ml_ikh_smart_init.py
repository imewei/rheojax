"""Data-driven seeding in MLIKH.fit must not overwrite values the caller set."""

import numpy as np
import pytest

import rheojax.utils.optimization as optimization
from rheojax.models import MLIKH

pytestmark = pytest.mark.unit

T = np.linspace(0.0, 5.0, 30)
STRESS = 1e5 * (1.0 - np.exp(-T))  # far above the default moduli and yield stress
FIT = {
    "startup": {"strain": 1.0 * T},
    "creep": {"sigma_applied": 7.0},
}


def _start_values(monkeypatch, model, test_mode, **kwargs):
    """Values the optimiser receives (the optimisation itself is skipped)."""
    seen = {}

    def capture(*args, **_):
        seen.update({n: model.parameters.get_value(n) for n in model.parameters.keys()})

    monkeypatch.setattr(MLIKH, "_nlsq_subset", capture)
    monkeypatch.setattr(optimization, "nlsq_optimize", capture)
    y = STRESS if test_mode == "startup" else 1e-3 * T
    model.fit(T, y, test_mode=test_mode, **{**FIT[test_mode], **kwargs})
    assert seen
    return seen


def _names(yield_mode):
    return ("G_1", "sigma_y0_1") if yield_mode == "per_mode" else ("G", "sigma_y0")


@pytest.mark.smoke
@pytest.mark.parametrize("yield_mode", ["per_mode", "weighted_sum"])
def test_values_set_by_the_caller_reach_the_optimiser(monkeypatch, yield_mode):
    model = MLIKH(n_modes=2, yield_mode=yield_mode)
    G, sy = _names(yield_mode)
    model.parameters.set_value(G, 50.0)
    model.parameters.set_value(sy, 0.5)
    start = _start_values(monkeypatch, model, "startup")
    assert (start[G], start[sy]) == (50.0, 0.5)


@pytest.mark.parametrize("yield_mode", ["per_mode", "weighted_sum"])
def test_untouched_defaults_are_still_scaled_to_the_data(monkeypatch, yield_mode):
    model = MLIKH(n_modes=2, yield_mode=yield_mode)
    G, _ = _names(yield_mode)
    default = model.parameters.get_value(G)
    assert _start_values(monkeypatch, model, "startup")[G] > default


def test_smart_init_flags(monkeypatch):
    model = MLIKH(n_modes=2)
    default = model.parameters.get_value("G_1")
    off = _start_values(monkeypatch, model, "startup", smart_init=False)
    assert off["G_1"] == default

    model.parameters.set_value("G_1", 50.0)
    forced = _start_values(monkeypatch, model, "startup", smart_init=True)
    assert forced["G_1"] > 50.0


def test_fixed_values_survive_forced_seeding(monkeypatch):
    model = MLIKH(n_modes=2)
    model.parameters.fix("G_1", 50.0)
    start = _start_values(monkeypatch, model, "startup", smart_init=True)
    assert start["G_1"] == 50.0


def test_creep_seeding_keeps_caller_values(monkeypatch):
    model = MLIKH(n_modes=2)
    model.parameters.set_value("sigma_y0_1", 11.0)
    start = _start_values(monkeypatch, model, "creep")
    assert start["sigma_y0_1"] == 11.0
    assert start["sigma_y0_2"] == pytest.approx(0.4 * 0.9 * 7.0 / 2)


def test_failed_mikh_warmstart_falls_back_to_amplitude_seeding(monkeypatch):
    from rheojax.models.ikh.mikh import MIKH

    def broken(self, *args, **kwargs):
        raise RuntimeError("no convergence")

    monkeypatch.setattr(MIKH, "_fit_return_mapping", broken)
    model = MLIKH(n_modes=2)
    default = model.parameters.get_value("G_1")
    start = _start_values(monkeypatch, model, "startup", mikh_warmstart=True)
    assert start["G_1"] > default


def test_negative_creep_stress_seeds_positive_scales(monkeypatch):
    model = MLIKH(n_modes=2)
    start = _start_values(monkeypatch, model, "creep", sigma_applied=-7.0)
    assert start["G_1"] == pytest.approx(5.0 * 7.0 / 2)
