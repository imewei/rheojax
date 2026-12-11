"""Plain-data transport of a ``BayesianResult`` and ``FitCheckError`` pickling."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from rheojax.core.bayesian_result import BayesianResult
from rheojax.core.fit_check import FitCheck, FitCheckError, InitProvenance


def _result(check=None) -> BayesianResult:
    rng = np.random.default_rng(0)
    return BayesianResult(
        posterior_samples={"a": rng.normal(size=8), "b": rng.normal(size=8)},
        summary={"a": {"mean": 0.1, "std": 1.0}, "b": {"mean": -0.2, "std": 0.9}},
        diagnostics={"r_hat": {"a": 1.0, "b": 1.0}, "divergences": 0},
        num_samples=4,
        num_chains=2,
        fit_check=check,
    )


CHECK = FitCheck(
    status="suspect",
    reason="30.0% of 8 posterior draws fit the data much worse",
    bad_fraction=0.3,
    draws_scored=8,
    sample_error={"real": 2.0},
    reference_error={"real": 0.1},
    reference_source="copy_fit",
    init=InitProvenance(requested=True, attempted=True, applied=True, note="n"),
)

OK = FitCheck(status="ok", bad_fraction=0.0, draws_scored=8)


def test_result_to_transport_round_trip():
    result = _result(CHECK)
    payload = result.to_transport()
    assert payload["version"] == 1
    assert set(payload) == {
        "version",
        "posterior_samples",
        "summary",
        "diagnostics",
        "num_samples",
        "num_chains",
        "model_comparison",
        "fit_check",
    }
    back = BayesianResult.from_transport(pickle.loads(pickle.dumps(payload)))
    assert back == result
    assert back.mcmc is None
    assert back.fit_check == CHECK
    assert back.num_samples == 4 and back.num_chains == 2


def test_transport_without_a_check_and_bad_version():
    back = BayesianResult.from_transport(_result().to_transport())
    assert back.fit_check is None
    with pytest.raises(ValueError, match="version"):
        BayesianResult.from_transport({**_result().to_transport(), "version": 2})


def test_equality_sees_only_the_status():
    other = FitCheck(
        status="suspect", reason="different text", bad_fraction=0.5, draws_scored=10
    )
    assert _result(CHECK) == _result(other)
    assert _result(CHECK) != _result(OK)


def test_fit_check_error_pickle_round_trip():
    result = _result(CHECK)
    error = FitCheckError("fit check: suspect", CHECK, result.to_transport())
    back = pickle.loads(pickle.dumps(error))
    assert isinstance(back, FitCheckError) and isinstance(back, RuntimeError)
    assert str(back) == "fit check: suspect"
    assert back.check == CHECK
    for name, draws in result.posterior_samples.items():
        np.testing.assert_array_equal(back.result.posterior_samples[name], draws)


def test_bayesian_result_old_pickle_reads_none():
    old = BayesianResult.__new__(BayesianResult)  # built without the field
    assert "fit_check" not in vars(old)
    assert old.fit_check is None


def test_transport_carries_model_comparison():
    result = _result()
    result.model_comparison = {"waic": 3.0}
    back = BayesianResult.from_transport(result.to_transport())
    assert back.model_comparison == {"waic": 3.0}
    assert back == result
    older = {k: v for k, v in result.to_transport().items() if k != "model_comparison"}
    assert BayesianResult.from_transport(older).model_comparison == {}


def test_legacy_pickle_equals_its_default_off_result():
    """A result pickled before the field existed reads back as ``None`` and
    compares equal to the same result with the default-off verdict."""
    legacy = _result()
    del legacy.__dict__["fit_check"]  # the state an older version pickled
    back = pickle.loads(pickle.dumps(legacy))
    assert "fit_check" not in vars(back)
    assert back.fit_check is None
    off = _result(FitCheck(status="off"))
    assert back == off and off == back
    assert back != _result(OK)
    # the same through a transport payload written before the field existed
    payload = {k: v for k, v in off.to_transport().items() if k != "fit_check"}
    assert BayesianResult.from_transport(payload) == off


def test_fit_check_error_keeps_its_notes_through_pickle():
    from rheojax.core.fit_check import FitCheckError

    error = FitCheckError("suspect", CHECK, {"version": 1})
    plain = pickle.loads(pickle.dumps(error))
    assert not hasattr(plain, "__notes__")
    error.add_note("a later step failed")
    back = pickle.loads(pickle.dumps(error))
    assert str(back) == "suspect" and back.check == CHECK
    assert back.__notes__ == ["a later step failed"]
