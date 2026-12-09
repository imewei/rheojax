"""Calibration of the fit-check rule on posteriors that are known exactly.

The rule in ``rheojax.core.fit_check`` was chosen by the measurements these
tests repeat (see the module docstring there for the numbers). Candidates A
and B of the plan are kept here, as rejected, with the failure that ruled
them out.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from rheojax.core.fit_check import (
    RULE,
    DrawScores,
    FitCheck,
    InitProvenance,
    Rule,
    evaluate,
)
from tests.core.fit_check_cases import (
    bad_reference_flow,
    calibrated_family,
    calibrated_flow,
    cold_zener,
    creep_missed_viscous,
)

SEEDS = range(200)
DETECT_SEEDS = range(20)


def _run(case, **kw):
    return evaluate(
        case.scores,
        case.reference_err,
        n_values=case.n_values,
        n_latent=case.n_latent,
        **kw,
    )


def _calibrated_runs():
    runs: dict[str, list] = {"flow": [calibrated_flow(s) for s in SEEDS]}
    for seed in SEEDS:
        for case in calibrated_family(seed):
            runs.setdefault(case.name, []).append(case)
    return runs


# --- rejected candidates -----------------------------------------------------


def _candidate_a_suspect(case) -> bool:
    """Spec draft: error over 3 x max(reference, 0.1% of data RMS), 2% of draws."""
    parts = case.scores.parts
    ref = np.array([case.reference_err[p] for p in parts])
    floor = 1e-3 * np.array([case.data_rms[p] for p in parts])
    bad = (case.scores.err > 3.0 * np.maximum(ref, floor)).any(axis=1)
    return (bad | case.scores.nonfinite).mean() > 0.02


def _candidate_b_suspect(case, level: float = 0.999) -> bool:
    """Likelihood excess over the chi-square(n_latent) quantile, 2% of draws."""
    m = case.n_values / len(case.scores.parts)
    ref = np.array([case.reference_err[p] for p in case.scores.parts])
    sse_ref = m * np.sum(ref**2)
    sigma2 = sse_ref / max(case.n_values - case.n_latent, 1)
    excess = (m * np.sum(case.scores.err**2, axis=1) - sse_ref) / sigma2
    bad = excess > stats.chi2.ppf(level, case.n_latent)
    return (bad | case.scores.nonfinite).mean() > 0.02


def test_rejected_candidates_fail_where_measured():
    """A and B flag every run of the calibrated flow case; A misses the creep case."""
    flow = [calibrated_flow(s) for s in SEEDS]
    assert all(_candidate_a_suspect(c) for c in flow)
    assert all(_candidate_b_suspect(c) for c in flow)
    assert not any(_candidate_a_suspect(creep_missed_viscous(s)) for s in DETECT_SEEDS)


# --- the chosen rule ---------------------------------------------------------


def test_false_alarm_rate_on_calibrated_posteriors():
    runs = _calibrated_runs()
    assert len(runs) >= 7
    rates = {}
    for name, cases in runs.items():
        results = [_run(c) for c in cases]
        assert all(r.status in ("ok", "suspect") for r in results)
        rates[name] = np.mean([r.status == "suspect" for r in results])
    assert max(rates.values()) <= 0.01, rates
    assert np.mean(list(rates.values())) <= 0.01, rates

    # The flow case's residuals are far below its noise, the worst case for a
    # rule that reads the noise off the reference. Its mean bad fraction must
    # stay at least 10 times below the cutoff, not merely under it.
    flow_bad = np.mean([_run(c).bad_fraction for c in runs["flow"]])
    assert flow_bad < RULE.bad_fraction / 10


def test_detects_cold_zener():
    for seed in DETECT_SEEDS:
        result = _run(cold_zener(seed))
        assert result.status == "suspect", seed
        assert result.bad_fraction == 1.0


def test_detects_creep_missed_viscous():
    for seed in DETECT_SEEDS:
        result = _run(creep_missed_viscous(seed))
        assert result.status == "suspect", seed
        assert result.bad_fraction == 1.0


def test_bad_reference_is_a_documented_limit():
    """Outcome: ``ok``. The documented limit holds, the draws are not caught.

    The reference (eta 0.0615) is so poor that draws at eta 1, wrong by a
    factor of 5, still fit the data better than it does. The check is
    one-sided against its reference; rejecting such a reference is the job of
    the reference validation (spec review item 2), not of this rule.
    """
    for seed in DETECT_SEEDS:
        result = _run(bad_reference_flow(seed))
        assert result.status == "ok"
        assert result.bad_fraction == 0.0


# --- evaluate contract -------------------------------------------------------


def _scores(err, nonfinite=None):
    err = np.asarray(err, dtype=float).reshape(len(err), -1)
    if nonfinite is None:
        nonfinite = np.zeros(err.shape[0], dtype=bool)
    parts = ("real", "imag")[: err.shape[1]] if err.shape[1] > 1 else ("real",)
    return DrawScores(err, parts, np.asarray(nonfinite))


def _k_bad(k, n=500, n_values=100):
    err = np.ones(n)
    err[:k] = 10.0
    return _scores(err), {"real": 1.0}, n_values


def test_reports_medians_reference_and_counts():
    scores = _scores(np.column_stack([np.full(10, 2.0), np.full(10, 0.5)]))
    result = evaluate(scores, {"real": 1.0, "imag": 0.5}, n_values=200, n_latent=2)
    assert result.status == "suspect"
    assert result.draws_scored == 10
    assert result.sample_error == {"real": 2.0, "imag": 0.5}
    assert result.reference_error == {"real": 1.0, "imag": 0.5}
    assert result.bad_fraction == 1.0
    assert "100.0%" in result.reason
    assert result.init == InitProvenance()
    assert result.reference_source is None


def test_clear_ok_has_no_reason():
    scores, ref, n_values = _k_bad(0)
    result = evaluate(scores, ref, n_values=n_values, n_latent=1)
    assert result == FitCheck(
        status="ok",
        bad_fraction=0.0,
        draws_scored=500,
        sample_error={"real": 1.0},
        reference_error={"real": 1.0},
    )


@pytest.mark.parametrize(("k", "status"), [(8, "ok"), (15, "suspect")])
def test_borderline_verdict_carries_standard_error(k, status):
    scores, ref, n_values = _k_bad(k)
    result = evaluate(scores, ref, n_values=n_values, n_latent=1)
    assert result.status == status
    assert result.bad_fraction == pytest.approx(k / 500)
    se = np.sqrt(k / 500 * (1 - k / 500) / 500)
    assert f"standard error {se:.1%}" in result.reason


def test_far_from_cutoff_suspect_has_no_standard_error():
    scores, ref, n_values = _k_bad(250)
    result = evaluate(scores, ref, n_values=n_values, n_latent=1)
    assert result.status == "suspect"
    assert "standard error" not in result.reason


def test_standard_error_is_chain_aware():
    """Bad draws all in one of two chains: between-chain spread exceeds binomial."""
    scores, ref, n_values = _k_bad(15, n=500)
    result = evaluate(scores, ref, n_values=n_values, n_latent=1, n_chains=2)
    per_chain = np.array([15 / 250, 0.0])
    se = per_chain.std(ddof=1) / np.sqrt(2)
    assert f"standard error {se:.1%} over 2 chains" in result.reason


def test_chains_must_divide_draws():
    scores, ref, n_values = _k_bad(0, n=501)
    with pytest.raises(ValueError, match="n_chains"):
        evaluate(scores, ref, n_values=n_values, n_latent=1, n_chains=2)


def test_nonfinite_and_nan_draws_are_bad():
    err = np.ones(100)
    err[:3] = np.nan
    nonfinite = np.zeros(100, dtype=bool)
    nonfinite[3:6] = True
    result = evaluate(_scores(err, nonfinite), {"real": 1.0}, n_values=50, n_latent=1)
    assert result.bad_fraction == pytest.approx(0.06)
    assert result.status == "suspect"


def test_zero_reference_error():
    """An exact reference: any draw that misses the data is bad, exact draws are not."""
    exact = evaluate(_scores(np.zeros(50)), {"real": 0.0}, n_values=20, n_latent=1)
    assert exact.status == "ok"
    assert exact.bad_fraction == 0.0
    off = np.zeros(50)
    off[:5] = 1e-12
    with np.errstate(all="raise"):
        result = evaluate(_scores(off), {"real": 0.0}, n_values=20, n_latent=1)
    assert result.status == "suspect"
    assert result.bad_fraction == pytest.approx(0.1)


def test_reference_parts_must_match():
    scores, _, n_values = _k_bad(0)
    with pytest.raises(ValueError, match="parts"):
        evaluate(scores, {"imag": 1.0}, n_values=n_values, n_latent=1)


def test_needs_a_latent_parameter():
    scores, ref, n_values = _k_bad(0)
    with pytest.raises(ValueError, match="n_latent"):
        evaluate(scores, ref, n_values=n_values, n_latent=0)


def test_rule_is_the_measured_one():
    assert isinstance(RULE, Rule)
    assert RULE.statistic == "likelihood_excess_f"
    assert RULE.level == 0.9999
    assert RULE.bad_fraction == 0.02
