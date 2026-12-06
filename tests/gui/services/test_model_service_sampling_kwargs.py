"""SAMPLING_PROTOCOL_KWARGS must only hold keys core's fit_bayesian routes."""

import re
from pathlib import Path

import rheojax.core.bayesian as bayesian
from rheojax.gui.services.model_service import (
    PROTOCOL_KWARGS,
    SAMPLING_PROTOCOL_KWARGS,
)


def test_sampling_kwargs_subset_of_core_protocol_keys():
    src = Path(bayesian.__file__).read_text()
    block = src.split("protocol_keys_all = {")[1].split("}")[0]
    routed = set(re.findall(r'"(\w+)"', block))
    assert set(SAMPLING_PROTOCOL_KWARGS) <= routed


def test_gamma_pre_nlsq_only():
    assert "gamma_pre" in PROTOCOL_KWARGS
    assert "gamma_pre" not in SAMPLING_PROTOCOL_KWARGS
