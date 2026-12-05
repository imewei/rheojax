"""ModelRegistry.declared_protocols tolerates concurrent registration."""

import numpy as np
import pytest

from rheojax.core.registry import ModelRegistry
from rheojax.models import Carreau


class _GuardedModels(dict):
    """Fails like a live dict resized by another thread if iterated directly."""

    def values(self):
        raise RuntimeError("dictionary changed size during iteration")


@pytest.mark.smoke
def test_declared_protocols_iterates_a_snapshot(monkeypatch):
    registry = ModelRegistry._get_registry()
    monkeypatch.setattr(registry, "_models", _GuardedModels(registry._models))
    # The snapshot (dict.copy) is a plain dict, so values() is safe on it.
    declared = ModelRegistry.declared_protocols(Carreau)
    assert declared is not None and "flow_curve" in declared


@pytest.mark.smoke
def test_predict_during_registry_mutation_does_not_raise(monkeypatch):
    registry = ModelRegistry._get_registry()
    monkeypatch.setattr(registry, "_models", _GuardedModels(registry._models))
    y = np.asarray(
        ModelRegistry.create("carreau").predict(
            np.logspace(-1, 1, 4), test_mode="flow_curve"
        )
    )
    assert y.shape == (4,)
