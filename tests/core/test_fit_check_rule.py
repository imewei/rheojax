"""Calibration of the fit-check rule on posteriors that are known exactly.

The rule in ``rheojax.core.fit_check`` was chosen by the measurements these
tests repeat; ``test_reported_measurements_reproduce`` pins the numbers its
module docstring reports. Candidates A and B of the plan are kept here, as
rejected, with the failures that ruled them out.
"""

from __future__ import annotations

import re
from functools import cache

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
    precise_channel_miss,
    shifted_centre,
)

TUNING_SEEDS = range(200)  # used to choose the rule
UNSEEN_SEEDS = range(1000, 1200)  # new draws, and new data for the family
TUNING_FAIL_SEEDS = range(50)
UNSEEN_FAIL_SEEDS = range(1000, 1050)


def _run(case, **kw):
    return evaluate(
        case.scores,
        case.reference_err,
        n_values=case.n_values,
        n_latent=case.n_latent,
        **kw,
    )


@cache
def _calibrated_runs(seeds: range) -> dict[str, list]:
    runs: dict[str, list] = {"flow": [calibrated_flow(s) for s in seeds]}
    for seed in seeds:
        for case in calibrated_family(seed):
            runs.setdefault(case.name, []).append(case)
    return runs


def _suspect_counts(runs: dict[str, list]) -> dict[str, int]:
    return {k: sum(_run(c).status == "suspect" for c in cs) for k, cs in runs.items()}


# --- rejected candidates -----------------------------------------------------


def _candidate_a_suspect(case) -> bool:
    """Spec draft: error over 3 x max(reference, floor), 2% of draws.

    The floor is 0.1% of the data RMS, or the constant 0.001 in log space.
    """
    parts = case.scores.parts
    ref = np.array([case.reference_err[p] for p in parts])
    floor = np.array([1e-3 if p == "log" else 1e-3 * case.data_rms[p] for p in parts])
    bad = (case.scores.err > 3.0 * np.maximum(ref, floor)).any(axis=1)
    return (bad | case.scores.nonfinite).mean() > 0.02


def _candidate_b_suspect(case, level: float = 0.999) -> bool:
    """Pooled likelihood excess over the chi-square(n_latent) quantile, 2% of draws."""
    m = case.n_values / len(case.scores.parts)
    ref = np.array([case.reference_err[p] for p in case.scores.parts])
    sse_ref = m * np.sum(ref**2)
    sigma2 = sse_ref / max(case.n_values - case.n_latent, 1)
    excess = (m * np.sum(case.scores.err**2, axis=1) - sse_ref) / sigma2
    bad = excess > stats.chi2.ppf(level, case.n_latent)
    return (bad | case.scores.nonfinite).mean() > 0.02


def test_rejected_candidates_fail_where_measured():
    """A and B flag every flow run; A misses creep; B misses most channel misses."""
    flow = _calibrated_runs(TUNING_SEEDS)["flow"]
    assert all(_candidate_a_suspect(c) for c in flow)
    assert all(_candidate_b_suspect(c) for c in flow)
    creep = [creep_missed_viscous(s) for s in TUNING_FAIL_SEEDS]
    assert not any(_candidate_a_suspect(c) for c in creep)
    miss = [precise_channel_miss(s) for s in TUNING_FAIL_SEEDS]
    assert sum(_candidate_b_suspect(c) for c in miss) == 20


# --- the chosen rule: calibration --------------------------------------------


@pytest.mark.parametrize(
    "seeds", [TUNING_SEEDS, UNSEEN_SEEDS], ids=["tuning", "unseen"]
)
def test_false_alarm_rate_on_calibrated_posteriors(seeds):
    runs = _calibrated_runs(seeds)
    assert len(runs) >= 10
    for cases in runs.values():
        assert all(_run(c).status in ("ok", "suspect") for c in cases)
    counts = _suspect_counts(runs)
    rates = {k: counts[k] / len(seeds) for k in counts}
    assert max(rates.values()) <= 0.01, rates
    assert sum(counts.values()) / (len(seeds) * len(runs)) <= 0.01, rates

    # The flow case's residuals are far below its noise, the worst case for a
    # rule that reads the noise off the reference. Its mean bad fraction must
    # stay at least 10 times below the cutoff, not merely under it.
    flow_bad = np.mean([_run(c).bad_fraction for c in runs["flow"]])
    assert flow_bad < RULE.bad_fraction / 10


def test_reported_measurements_reproduce():
    """The module docstring's false-alarm counts and mean bad fractions, exactly."""
    zero = dict.fromkeys(_calibrated_runs(TUNING_SEEDS), 0)
    assert _suspect_counts(_calibrated_runs(TUNING_SEEDS)) == {
        **zero,
        "line_20_1pct": 1,
        "quad_60_2pct": 1,
    }
    assert _suspect_counts(_calibrated_runs(UNSEEN_SEEDS)) == {
        **zero,
        "quad_12_10pct": 1,
    }
    for seeds, worst in [(TUNING_SEEDS, 0.0003), (UNSEEN_SEEDS, 0.0002)]:
        mean_bad = [
            np.mean([_run(c).bad_fraction for c in cases])
            for cases in _calibrated_runs(seeds).values()
        ]
        assert round(max(mean_bad), 4) == worst


@pytest.mark.parametrize(
    "make", [cold_zener, creep_missed_viscous, precise_channel_miss]
)
def test_detects_failures_on_all_seeds(make):
    for seed in [*TUNING_FAIL_SEEDS, *UNSEEN_FAIL_SEEDS]:
        result = _run(make(seed))
        assert result.status == "suspect", seed
        assert result.bad_fraction == 1.0


def test_precise_channel_miss_matches_reported_errors():
    result = _run(precise_channel_miss(0))
    assert result.reference_error["real"] == pytest.approx(100.0, rel=0.3)
    assert result.reference_error["imag"] == pytest.approx(0.01, rel=0.3)
    assert result.sample_error["imag"] == pytest.approx(1.0, rel=0.05)


GRID = (1.1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32)
# Suspect runs out of 200 per grid point, up to the smallest k with >= 190.
POWER_COUNTS = {
    3: (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 76, 200),
    6: (0, 0, 0, 0, 2, 8, 171, 200),
    12: (1, 3, 33, 200),
    30: (38, 200),
}


@pytest.mark.parametrize("dof", sorted(POWER_COUNTS))
def test_power_against_shifted_centre(dof):
    """Power against a posterior whose centre is k times worse (docstring table).

    Every grid point up to the reported smallest k with >= 95% detection.
    """
    counts = tuple(
        sum(_run(shifted_centre(s, dof, k)).status == "suspect" for s in range(200))
        for k in GRID[: len(POWER_COUNTS[dof])]
    )
    assert counts == POWER_COUNTS[dof]
    assert counts[-1] >= 190 and max(counts[:-1]) < 190


def test_bad_reference_is_a_documented_limit():
    """Outcome: ``ok``. The documented limit holds, the draws are not caught.

    The reference (eta 0.0615) is so poor that draws at eta 1, wrong by a
    factor of 5, still fit the data better than it does. The check is
    one-sided against its reference; rejecting such a reference is the job of
    the reference validation (spec review item 2), not of this rule.
    """
    for seed in TUNING_FAIL_SEEDS:
        result = _run(bad_reference_flow(seed))
        assert result.status == "ok"
        assert result.bad_fraction == 0.0


# --- the chosen rule: exact thresholds ---------------------------------------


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


@pytest.mark.parametrize(("k", "status"), [(10, "ok"), (11, "suspect")])
def test_bad_fraction_brackets_two_percent(k, status):
    scores, ref, n_values = _k_bad(k)
    assert evaluate(scores, ref, n_values=n_values, n_latent=1).status == status


@pytest.mark.parametrize("n_parts", [1, 2])
@pytest.mark.parametrize(("rel", "bad"), [(1 - 1e-9, False), (1 + 1e-9, True)])
def test_error_brackets_the_f_cutoff(n_parts, rel, bad):
    """A part's squared error just below / above ref^2 (1 + p q / dof).

    q is the F(p, dof) quantile at 1 - (1 - level) / n_parts, computed here
    independently; one bad part makes the draw bad.
    """
    m, p, ref = 40, 3, 0.7
    q = stats.f.isf(1e-4 / n_parts, p, m - p)
    err = np.full((100, n_parts), 0.5 * ref)
    err[:, -1] = ref * np.sqrt((1 + p * q / (m - p)) * rel)
    parts = ("real", "imag")[:n_parts]
    result = evaluate(
        DrawScores(err, parts, np.zeros(100, dtype=bool)),
        dict.fromkeys(parts, ref),
        n_values=m * n_parts,
        n_latent=p,
    )
    assert result.bad_fraction == (1.0 if bad else 0.0)


def test_each_part_uses_its_own_reference():
    """Codex's case: errors (100, 1) against a reference (100, 0.01), 24 x 2 values."""
    scores = _scores(np.tile([100.0, 1.0], (500, 1)))
    result = evaluate(scores, {"real": 100.0, "imag": 0.01}, n_values=48, n_latent=2)
    assert result.status == "suspect"


# --- evaluate contract -------------------------------------------------------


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
    assert f"bad fraction {k / 500:.2%}, standard error" in result.reason


def test_far_from_cutoff_suspect_has_no_standard_error():
    scores, ref, n_values = _k_bad(250)
    result = evaluate(scores, ref, n_values=n_values, n_latent=1)
    assert result.status == "suspect"
    assert "standard error" not in result.reason


def _se(mask, n_chains=1):
    err = np.where(mask, 10.0, 1.0)
    result = evaluate(
        _scores(err), {"real": 1.0}, n_values=100, n_latent=1, n_chains=n_chains
    )
    return float(re.search(r"standard error ([\d.]+)%", result.reason)[1]), result


def test_standard_error_sees_serial_dependence_in_one_chain():
    """200 bad of 10,000: adjacent (two batches of 100) vs evenly interleaved.

    Batch means: the adjacent mask has batch-mean variance
    (2 (1-0.02)^2 + 98 (0.02)^2) / 99 over 100 batches, SE 1.41 points;
    the interleaved one has none, and the binomial 0.14 points is the largest.
    """
    clustered = np.zeros(10_000, dtype=bool)
    clustered[5000:5200] = True
    interleaved = np.zeros(10_000, dtype=bool)
    interleaved[::50] = True
    se_c, res_c = _se(clustered)
    se_i, _ = _se(interleaved)
    assert se_c == pytest.approx(1.41, abs=0.005)
    assert se_i == pytest.approx(0.14, abs=0.005)
    assert "binomial, batch means (100 of 100 draws): batch means (100" in res_c.reason


def test_standard_error_with_equal_chain_fractions():
    """Two chains with 100 bad draws each; only their serial order differs."""
    clustered = np.zeros((2, 5000), dtype=bool)
    clustered[:, 1000:1100] = True
    interleaved = np.zeros((2, 5000), dtype=bool)
    interleaved[:, ::50] = True
    se_c, _ = _se(clustered.ravel(), n_chains=2)
    se_i, _ = _se(interleaved.ravel(), n_chains=2)
    assert se_c > 5 * se_i


def test_standard_error_sees_chains_that_disagree():
    """Chain 1 bad every 25th draw (4%), chain 2 never: between-chain SE 2.0 points."""
    mask = np.zeros((2, 5000), dtype=bool)
    mask[0, ::25] = True
    se, result = _se(mask.ravel(), n_chains=2)
    assert se == pytest.approx(2.0, abs=0.005)
    assert ": between-chain; 2 chains" in result.reason


@pytest.mark.parametrize(("n", "batched"), [(90, False), (100, True)])
def test_batch_means_need_100_draws_per_chain(n, batched):
    mask = np.zeros(n, dtype=bool)
    mask[:2] = True
    _, result = _se(mask)
    assert ("batch means (" in result.reason) is batched
    assert ("under 100 draws per chain, no batch means" in result.reason) is not batched


def test_short_chains_fall_back_to_binomial():
    mask = np.zeros(500, dtype=bool)
    mask[::50] = True  # one bad draw in each 50-draw chain: chains agree
    se, result = _se(mask, n_chains=10)
    assert se == pytest.approx(100 * np.sqrt(0.02 * 0.98 / 500), abs=0.005)
    assert ": binomial; 10 chains, under 100 draws per chain" in result.reason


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


@pytest.mark.parametrize(
    ("ref", "n_values", "n_latent", "match"),
    [
        ({"imag": 1.0}, 100, 1, "parts"),
        ({"real": np.nan}, 100, 1, "finite"),
        ({"real": np.inf}, 100, 1, "finite"),
        ({"real": -1.0}, 100, 1, "finite"),
        ({"real": 1.0}, 100, 0, "n_latent"),
        ({"real": 1.0}, 2, 2, "residual degree"),
        ({"real": 1.0}, 3, 3, "residual degree"),
    ],
)
def test_rejects_inputs_outside_the_rule(ref, n_values, n_latent, match):
    scores, _, _ = _k_bad(0)
    with pytest.raises(ValueError, match=match):
        evaluate(scores, ref, n_values=n_values, n_latent=n_latent)


def test_rejects_too_few_values_per_part():
    """4 values over 2 parts leave 2 per part: no residual dof with 2 latents."""
    scores = _scores(np.ones((10, 2)))
    with pytest.raises(ValueError, match="residual degree"):
        evaluate(scores, {"real": 1.0, "imag": 1.0}, n_values=4, n_latent=2)
    with pytest.raises(ValueError, match="divisible"):
        evaluate(scores, {"real": 1.0, "imag": 1.0}, n_values=5, n_latent=1)


def test_rule_is_the_measured_one():
    assert isinstance(RULE, Rule)
    assert RULE.statistic == "likelihood_excess_f_per_part"
    assert RULE.level == 0.9999
    assert RULE.bad_fraction == 0.02


# --- exact duplicate observations (final review) ---------------------------


def _duplicate_case(repeat: int, extra=None):
    """One latent site, 4 distinct times, reference RMS 1, 100 draws at RMS 1.05.

    Goes through ``check_posterior`` (the code that counts the values), with
    every row repeated ``repeat`` times; repetition leaves both RMS values as
    they are.
    """
    from types import SimpleNamespace

    from scipy.optimize import brentq

    from rheojax.core.fit_check import InitProvenance, Prepared, check_posterior
    from rheojax.core.test_modes import TestMode
    from rheojax.models import Maxwell

    model = Maxwell()
    model._bayes_protocol_kwargs = {}
    model._bayes_likelihood_space = "linear"
    t = np.array([0.1, 0.5, 1.0, 2.0])
    eta = 1.0e3

    def pred(g0):
        return g0 * np.exp(-t * g0 / eta)

    g_ref = 1.0e3
    y = pred(g_ref) + np.array([1.0, -1.0, 1.0, -1.0])  # reference RMS exactly 1

    def rms(g0):
        return np.sqrt(np.mean((y - pred(g0)) ** 2))

    g_draw = brentq(lambda g: rms(g) - 1.05, g_ref, 1.1 * g_ref)
    result = SimpleNamespace(
        posterior_samples={"G0": np.full(100, g_draw), "eta": np.full(100, eta)},
        num_chains=1,
        mcmc=None,
    )
    prep = Prepared(
        None, {"G0": g_ref, "eta": eta}, "caller_values", 1, None, InitProvenance()
    )
    X, Y = np.repeat(t, repeat), np.repeat(y, repeat)
    if extra is not None:  # rows added at some abscissae only: (rows, offsets)
        rows, offsets = extra
        X = np.concatenate([X, t[rows]])
        Y = np.concatenate([Y, y[rows] + offsets])
    return check_posterior(
        model,
        result,
        prep,
        X=X,
        y=Y,
        test_mode=TestMode.RELAXATION,
        init=InitProvenance(),
    )


def test_exact_duplicates_do_not_tighten_the_cutoff():
    once = _duplicate_case(1)
    assert once.status == "ok"
    assert once.reference_error["real"] == pytest.approx(1.0)
    assert once.sample_error["real"] == pytest.approx(1.05)
    repeated = _duplicate_case(100)
    assert repeated.sample_error == pytest.approx(once.sample_error)
    assert repeated.status == "ok"
    assert repeated.bad_fraction == once.bad_fraction


@pytest.mark.parametrize(
    "extra",
    [
        (np.zeros(100, dtype=int), np.zeros(100)),  # first row copied 100 times
        (np.zeros(100, dtype=int), np.repeat([-0.1, 0.1], 50)),  # spread at one
    ],
    ids=["copied-row", "replicates-at-one-abscissa"],
)
def test_uneven_repeats_abstain(extra):
    """Unequal multiplicities reweight the RMS away from the independent-rows
    calibration: the check abstains rather than flip a verdict."""
    check = _duplicate_case(1, extra)
    assert check.status == "not_checked"
    assert "repeated unequally" in check.reason
    # unequal counts can be legitimate independent measurements; the reason
    # says the inputs do not establish that, not that the data are faulty
    assert "independent measurements" in check.reason
    assert "do not establish" in check.reason
    assert check.bad_fraction is None
