"""Structural (non wall-clock) guards for the HL fit-path performance work.

Root cause of the slow HL fits: every NLSQ / Nelder-Mead / NUTS evaluation
re-runs 25-sub-step PDE scans; the cost is dominated by the per-evaluation
scan (dispatch-bound for small grids), not by compilation. The fixes pinned here:

* flow-curve rates sharing a step count are solved in ONE vmapped scan
  (one dispatch + one compile per step bucket, not per rate);
* kernels compile once and are reused for new parameter values;
* the numerics equal the pre-optimisation solver to float round-off.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from rheojax.core.jax_config import safe_import_jax
from rheojax.models.hl import HebraudLequeux
from rheojax.utils import hl_kernels as hk
from tests.models.hl._hl_reference import (
    GDOTS,
    MIXED_SCHEDULE,
    NB,
    REF_PATH,
    SM,
    compute_outputs,
)

jax, jnp = safe_import_jax()


def test_numerical_equivalence_with_stored_reference():
    """Outputs match the snapshot taken from the pre-optimisation solver."""
    ref = json.loads(REF_PATH.read_text())
    out = compute_outputs()
    assert set(out) == set(ref)
    for name, val in out.items():
        # The snapshot comes from an earlier jax/XLA build. Re-ordered float64
        # reductions move the small saos G'' column by ~3e-10 relative, while an
        # algorithmic change moves outputs by orders of magnitude more.
        np.testing.assert_allclose(
            val, np.asarray(ref[name]), rtol=1e-8, atol=1e-11, err_msg=name
        )


def test_flow_curve_batched_matches_per_rate_kernel():
    """Batched path == calling flow_curve_kernel rate by rate (order kept)."""
    g = jnp.asarray(GDOTS)
    batched = np.asarray(
        hk.run_flow_curve(
            g, 0.3, 1.0, 2.0, 0.005, SM, NB, per_rate_schedule=MIXED_SCHEDULE
        )
    )
    seq = np.array(
        [
            float(hk.flow_curve_kernel(g[i], 0.3, 1.0, 2.0, dt, SM, NB, steps))
            for i, (dt, steps) in enumerate(MIXED_SCHEDULE)
        ]
    )
    np.testing.assert_allclose(batched, seq, rtol=1e-12, atol=1e-14)


def test_flow_curve_one_dispatch_per_step_bucket(monkeypatch):
    """K rates with equal steps -> a single batched scan, not K scans."""
    calls = []
    real = hk._flow_curve_batch

    def spy(gdots, dts, *args):
        calls.append(len(gdots))
        return real(gdots, dts, *args)

    monkeypatch.setattr(hk, "_flow_curve_batch", spy)
    g = jnp.asarray(GDOTS)
    hk.run_flow_curve(
        g, 0.3, 1.0, 2.0, 0.005, SM, NB, per_rate_schedule=[(0.01, 100)] * len(GDOTS)
    )
    assert calls == [len(GDOTS)]

    calls.clear()
    hk.run_flow_curve(g, 0.3, 1.0, 2.0, 0.005, SM, NB, per_rate_schedule=MIXED_SCHEDULE)
    # MIXED_SCHEDULE has two distinct step counts (500, 1000)
    assert sorted(calls) == [2, 3]


def test_flow_curve_compiles_once_across_parameter_values():
    """New (alpha, tau, sigma_c, dt) values must not trigger recompilation."""
    g = jnp.asarray(GDOTS)
    nb = 61  # private shape so other tests' cache entries don't interfere
    steps = 37

    def run(alpha, tau, sc, dt):
        return hk.run_flow_curve(
            g, alpha, tau, sc, 0.005, SM, nb, per_rate_schedule=[(dt, steps)] * 5
        )

    run(0.3, 1.0, 2.0, 0.01)
    n0 = hk._flow_curve_batch._cache_size()
    for alpha, tau, sc, dt in [(0.2, 0.5, 1.5, 0.02), (0.45, 2.0, 3.0, 0.005)]:
        run(alpha, tau, sc, dt)
    assert hk._flow_curve_batch._cache_size() == n0


@pytest.mark.parametrize(
    "call",
    [
        lambda a, t, s, dt: hk.startup_kernel(30, 1.0, a, t, s, dt, SM, 63),
        lambda a, t, s, dt: hk.laos_kernel(30, 0.5, 2.0, a, t, s, dt, SM, 63),
        lambda a, t, s, dt: hk.relaxation_kernel(30, 0.1, a, t, s, dt, SM, 63),
        lambda a, t, s, dt: hk.creep_kernel(30, 1.0, a, t, s, 1.0, dt, SM, 63),
    ],
    ids=["startup", "laos", "relaxation", "creep"],
)
def test_transient_kernels_compile_once_across_parameter_values(call):
    """Fit loops vary only (alpha, tau, sigma_c, dt): one executable total."""
    kernel_fn = {
        0: hk.startup_kernel,
        1: hk.laos_kernel,
        2: hk.relaxation_kernel,
        3: hk.creep_kernel,
    }
    # find which kernel this lambda drives via its cache growth
    before = {k: f._cache_size() for k, f in kernel_fn.items()}
    call(0.3, 1.0, 2.0, 0.01)
    mid = {k: f._cache_size() for k, f in kernel_fn.items()}
    grown = [k for k in kernel_fn if mid[k] > before[k]]
    assert len(grown) <= 1
    call(0.2, 0.4, 1.7, 0.02)
    call(0.45, 3.0, 0.9, 0.005)
    after = {k: f._cache_size() for k, f in kernel_fn.items()}
    assert after == mid


def test_flow_curve_fit_batches_all_rates_per_evaluation(monkeypatch):
    """The Nelder-Mead cost function evaluates all rates in one batched scan."""
    sizes = []
    real = hk._flow_curve_batch

    def spy(gdots, dts, *args):
        sizes.append(len(gdots))
        return real(gdots, dts, *args)

    monkeypatch.setattr(hk, "_flow_curve_batch", spy)
    gdot = np.array([1.0, 3.0, 10.0])
    stress = np.array([0.5, 0.8, 1.6])
    m = HebraudLequeux()
    m.fit(gdot, stress, test_mode="steady_shear", max_iter=2)
    assert sizes, "cost function never evaluated the kernel"
    assert set(sizes) == {len(gdot)}


def test_empty_scheduled_sweep_returns_empty_array():
    """The pre-batching per-rate loop returned shape (0,); keep that contract."""
    out = hk.run_flow_curve(
        np.asarray([]), 0.3, 1.0, 2.0, 0.005, 10.0, 101, per_rate_schedule=[]
    )
    assert out.shape == (0,)


def test_default_modulus_is_bit_identical_to_explicit_sigma_c():
    """modulus=None and modulus=sigma_c run the same shared-modulus path."""
    t = jnp.linspace(0.1, 3.0, 12)
    sc = 2.0
    pairs = [
        (
            hk.run_startup(t, 1.0, 0.3, 0.37, sc, 0.01, SM, NB),
            hk.run_startup(t, 1.0, 0.3, 0.37, sc, 0.01, SM, NB, modulus=sc),
        ),
        (
            hk.run_creep(t, 1.0, 0.3, 0.37, sc, 1.0, 0.01, SM, NB),
            hk.run_creep(t, 1.0, 0.3, 0.37, sc, 1.0, 0.01, SM, NB, modulus=sc),
        ),
        (
            hk.run_laos(t, 0.5, 2.0, 0.3, 0.37, sc, 0.01, SM, NB),
            hk.run_laos(t, 0.5, 2.0, 0.3, 0.37, sc, 0.01, SM, NB, modulus=sc),
        ),
        (
            hk.run_flow_curve(jnp.asarray(GDOTS), 0.3, 1.0, sc, 0.01, SM, NB, 400),
            hk.run_flow_curve(
                jnp.asarray(GDOTS), 0.3, 1.0, sc, 0.01, SM, NB, 400, modulus=sc
            ),
        ),
    ]
    for default, explicit in pairs:
        np.testing.assert_array_equal(np.asarray(default), np.asarray(explicit))


def test_relaxation_physical_modulus_equals_normalized_units():
    """G(t) with modulus G equals G times the sigma/G-normalized run, the
    identity the model's relaxation path relies on."""
    t = jnp.linspace(0.1, 3.0, 12)
    G, sc = 20.0, 2.0
    physical = hk.run_relaxation(t, 0.1, 0.3, 0.37, sc, 0.01, 5.0 * G, NB, modulus=G)
    normalized = hk.run_relaxation(
        t, 0.1, 0.3, 0.37, sc / G, 0.01, 5.0, NB, modulus=1.0
    )
    np.testing.assert_allclose(
        np.asarray(physical), G * np.asarray(normalized), rtol=1e-9
    )
