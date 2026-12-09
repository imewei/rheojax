"""SAMPLING_PROTOCOL_KWARGS must only hold keys core's fit_bayesian routes."""

from rheojax.core.bayesian import PROTOCOL_KEYS
from rheojax.gui.services.model_service import (
    PROTOCOL_KWARGS,
    SAMPLING_PROTOCOL_KWARGS,
)


def test_sampling_kwargs_subset_of_core_protocol_keys():
    assert set(SAMPLING_PROTOCOL_KWARGS) <= PROTOCOL_KEYS


def test_gamma_pre_nlsq_only():
    assert "gamma_pre" in PROTOCOL_KWARGS
    assert "gamma_pre" not in SAMPLING_PROTOCOL_KWARGS
