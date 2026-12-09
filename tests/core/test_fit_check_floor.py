"""Precision floor of the fit check: applied to the variance term only.

A reference that fits the data to rounding error would make every draw look
bad. The floor (``REFERENCE_FLOOR`` times each point's magnitude, summed per
part) replaces the reference's own error in the *variance* term of the rule
only; the offset keeps the true reference error, so a miss that the data can
resolve is still caught.
"""

from __future__ import annotations

import numpy as np
import pytest

from rheojax.core.fit_check import (
    REFERENCE_FLOOR,
    DrawScores,
    evaluate,
    precision_floor,
)


def _scores(err, parts=("real",)):
    err = np.asarray(err, dtype=float).reshape(-1, len(parts))
    return DrawScores(err, parts, np.zeros(err.shape[0], dtype=bool))


def _creep():
    """Maxwell creep J = 1/G0 + t/eta with the viscous part 1% of J at the end."""
    t = np.geomspace(1e-3, 1.0, 30)
    return t, 1.0 / 1000.0 + t / 1e5


def test_floor_is_the_per_point_relative_rms():
    y = np.array([3.0, -4.0, 0.0])
    got = precision_floor(y, complex_data=False, log_space=False)
    assert got == {"real": pytest.approx(REFERENCE_FLOOR * np.sqrt(np.mean(y**2)))}
    assert precision_floor(y, complex_data=False, log_space=True) == {
        "log": REFERENCE_FLOOR
    }


def test_all_zero_part_has_a_positive_floor_scaled_by_the_largest_value():
    y = np.concatenate([np.full(10, 1e3), np.zeros(10)])  # real then imag stacked
    got = precision_floor(y, complex_data=True, log_space=False)
    assert got["imag"] > 0.0
    assert got["imag"] == pytest.approx(1e-12 * 1e3)
    assert np.all(np.isfinite(list(got.values())))


def test_floor_uses_all_points_not_the_first_decade():
    y = np.logspace(5, 0, 30)
    floor = precision_floor(y, complex_data=False, log_space=False)["real"]
    ref = 0.01 * np.sqrt(np.mean(y**2))  # 1% relative noise at every point
    assert floor < 0.2 * ref
    verdict = evaluate(
        _scores(np.full(100, 1.0 * ref)),
        {"real": ref},
        n_values=30,
        n_latent=2,
        precision_floor={"real": floor},
    )
    assert verdict.status == "ok"
    assert "precision floor" not in (verdict.reason or "")


def test_resolved_viscous_miss_is_detected_with_a_near_exact_reference():
    t, J = _creep()
    floor = precision_floor(J, complex_data=False, log_space=False)
    miss = np.sqrt(np.mean((t * (1 / 1e5 - 1 / 1e7)) ** 2))  # draws at eta=1e7
    assert miss > floor["real"]  # a miss the data can resolve
    verdict = evaluate(
        _scores(np.full(200, miss)),
        {"real": 1e-18},
        n_values=30,
        n_latent=2,
        precision_floor=floor,
    )
    assert verdict.status == "suspect"
    assert "precision floor" in verdict.reason


def test_offset_keeps_the_true_reference_error():
    # Between sqrt(k) and sqrt(1 + k) floors: caught only when the floor feeds
    # the variance term alone (the old floor raised the offset as well).
    t, J = _creep()
    floor = precision_floor(J, complex_data=False, log_space=False)["real"]
    verdict = evaluate(
        _scores(np.full(200, 1.1 * floor)),
        {"real": 1e-18},
        n_values=30,
        n_latent=2,
        precision_floor={"real": floor},
    )
    assert verdict.status == "suspect"


def test_exact_draws_pass_and_floor_is_reported():
    t, J = _creep()
    floor = precision_floor(J, complex_data=False, log_space=False)["real"]
    verdict = evaluate(
        _scores(np.full(200, 0.01 * floor)),
        {"real": 1e-18},
        n_values=30,
        n_latent=2,
        precision_floor={"real": floor},
    )
    assert verdict.status == "ok"
    assert "precision floor" in verdict.reason and "real" in verdict.reason
    assert verdict.reference_error == {"real": 1e-18}  # the true error, unfloored


def test_complex_zero_channel_is_not_a_division_by_zero():
    y = np.concatenate([np.full(10, 1e3), np.zeros(10)])
    floor = precision_floor(y, complex_data=True, log_space=False)
    ref = {"real": 1.0, "imag": 0.0}
    parts = ("real", "imag")
    miss = evaluate(
        _scores(np.tile([1.0, 1e-3], (100, 1)), parts),
        ref,
        n_values=20,
        n_latent=2,
        precision_floor=floor,
    )
    exact = evaluate(
        _scores(np.tile([1.0, 1e-13], (100, 1)), parts),
        ref,
        n_values=20,
        n_latent=2,
        precision_floor=floor,
    )
    assert miss.status == "suspect" and exact.status == "ok"


def test_linear_floor_limit_is_pinned_and_log_space_detects():
    # Documented limit: in linear space the check is an absolute-SSE check
    # dominated by the large points (as the sampler's own linear likelihood
    # is), so a slow mode that is tiny next to the early modulus can be lost.
    # Log space (positive data) is the relative / tail check.
    t = np.geomspace(1e-3, 100.0, 60)

    def g(a_slow):
        return 1e5 * np.exp(-t / 0.1) + a_slow * np.exp(-t / 10.0)

    y, draw = g(10.0), g(0.1)  # reference exact; draws lose 99% of the slow mode

    linear = evaluate(
        _scores(np.full(200, np.sqrt(np.mean((draw - y) ** 2)))),
        {"real": 1e-12},
        n_values=60,
        n_latent=2,
        precision_floor=precision_floor(y, complex_data=False, log_space=False),
    )
    assert linear.status == "ok"
    assert "precision floor active" in linear.reason

    log = evaluate(
        _scores(
            np.full(200, np.sqrt(np.mean((np.log(draw) - np.log(y)) ** 2))), ("log",)
        ),
        {"log": 1e-12},
        n_values=60,
        n_latent=2,
        precision_floor=precision_floor(y, complex_data=False, log_space=True),
    )
    assert log.status == "suspect"


def test_all_zero_data_never_gets_a_zero_floor():
    for complex_data in (False, True):
        floor = precision_floor(
            np.zeros(20), complex_data=complex_data, log_space=False
        )
        assert all(f > 0.0 and np.isfinite(f) for f in floor.values())
