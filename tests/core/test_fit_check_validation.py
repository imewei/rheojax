"""Construction-time invariants of the fit-check records."""

from __future__ import annotations

import dataclasses
import pickle

import numpy as np
import pytest

from rheojax.core.fit_check import (
    FitCheck,
    FitReference,
    InitProvenance,
    Prepared,
    check_posterior,
)
from rheojax.models import Zener

# --- FitReference -------------------------------------------------------------


def _ref(**over):
    args = {
        "values": {"a": 1.0},
        "key": "k",
        "source": "fitted",
        "converged": True,
    }
    return FitReference(**{**args, **over})


def test_reference_coerces_numpy_bool():
    ref = _ref(converged=np.True_)
    assert ref.converged is True and type(ref.converged) is bool


@pytest.mark.parametrize("converged", [True, False, None])
def test_reference_keeps_valid_converged(converged):
    assert _ref(converged=converged).converged is converged


@pytest.mark.parametrize(
    "bad",
    [
        {"converged": "false"},
        {"converged": 0},
        {"converged": 1},
        {"converged": np.array([True])},
        {"source": "elsewhere"},
        {"source": None},
        {"key": ""},
        {"key": 3},
    ],
)
def test_reference_rejects_bad_fields(bad):
    with pytest.raises(ValueError):
        _ref(**bad)


# --- InitProvenance -----------------------------------------------------------


@pytest.mark.parametrize(
    "flags",
    [
        {"requested": True, "attempted": True, "applied": True},
        {"requested": True, "attempted": True},
        {"requested": True},
        {},
    ],
)
def test_init_provenance_accepts_a_chain(flags):
    InitProvenance(**flags)


@pytest.mark.parametrize(
    "flags",
    [
        {"applied": True},
        {"requested": True, "applied": True},
        {"attempted": True},
        {"attempted": True, "applied": True},
    ],
)
def test_init_provenance_rejects_a_broken_chain(flags):
    with pytest.raises(ValueError):
        InitProvenance(**flags)


# --- FitCheck -----------------------------------------------------------------


def test_fit_check_accepts_each_status():
    FitCheck(status="off")
    FitCheck(status="not_checked", reason="why")
    FitCheck(status="ok", bad_fraction=0.0, draws_scored=5)
    FitCheck(status="suspect", reason="r", bad_fraction=0.5, draws_scored=5)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"status": "fine"},
        {"status": "ok"},
        {"status": "ok", "bad_fraction": 0.0},
        {"status": "ok", "bad_fraction": 0.0, "draws_scored": 0},
        {"status": "suspect", "bad_fraction": 0.5, "draws_scored": 5},
        {"status": "not_checked"},
        {"status": "off", "error": True},
    ],
)
def test_fit_check_rejects_inconsistent_state(kwargs):
    with pytest.raises(ValueError):
        FitCheck(**kwargs)


def test_fit_check_copies_its_dicts_and_stays_plain():
    errs = {"real": 1.0}
    check = FitCheck(
        status="ok",
        bad_fraction=0.0,
        draws_scored=3,
        sample_error=errs,
        reference_error=errs,
    )
    errs["real"] = 99.0
    assert check.sample_error == {"real": 1.0}
    assert type(check.sample_error) is dict
    assert dataclasses.asdict(check)["reference_error"] == {"real": 1.0}
    assert pickle.loads(pickle.dumps(check)) == check


def test_from_transport_rejects_an_inconsistent_payload():
    from rheojax.core.bayesian_result import BayesianResult

    payload = BayesianResult(
        posterior_samples={"a": np.ones(4)},
        summary={},
        diagnostics={},
        num_samples=4,
        num_chains=1,
        fit_check=FitCheck(status="off"),
    ).to_transport()
    payload["fit_check"]["status"] = "ok"  # no bad_fraction, no draws
    with pytest.raises(ValueError, match="bad_fraction"):
        BayesianResult.from_transport(payload)


# --- check_posterior without a reference ---------------------------------------


def test_check_posterior_without_a_reference_is_not_checked():
    prep = Prepared(None, None, None, 0, None, InitProvenance())
    x = np.logspace(-2, 2, 10)
    check = check_posterior(
        Zener(),
        None,
        prep,
        X=x,
        y=np.ones(10),
        test_mode="relaxation",
        init=InitProvenance(),
    )
    assert check.status == "not_checked"
    assert "no reference" in check.reason
    assert check.error is False
