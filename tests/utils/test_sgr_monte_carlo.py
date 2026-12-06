"""Tests for rheojax.utils.sgr_monte_carlo (SGR MC simulator)."""

import numpy as np
import pytest

from rheojax.core.jax_config import safe_import_jax

jax, jnp = safe_import_jax()

from rheojax.utils.sgr_monte_carlo import SGRMCState, initialize_equilibrium


@pytest.mark.smoke
class TestSGRMonteCarlo:
    """Smoke tests for SGR Monte Carlo initialization."""

    def test_initialize_equilibrium(self):
        key = jax.random.PRNGKey(42)
        state = initialize_equilibrium(key, n_particles=100, x=1.5)
        assert isinstance(state, SGRMCState)
        assert state.E.shape == (100,)
        assert state.ell.shape == (100,)

    def test_initial_strain_is_zero(self):
        key = jax.random.PRNGKey(42)
        state = initialize_equilibrium(key, n_particles=50, x=1.5)
        np.testing.assert_allclose(np.asarray(state.ell), 0.0)

    def test_initial_trap_depths_positive(self):
        key = jax.random.PRNGKey(42)
        state = initialize_equilibrium(key, n_particles=200, x=1.5)
        E = np.asarray(state.E)
        assert np.all(E >= 0)

    def test_reproducibility(self):
        key = jax.random.PRNGKey(42)
        state1 = initialize_equilibrium(key, n_particles=50, x=1.5)
        state2 = initialize_equilibrium(key, n_particles=50, x=1.5)
        np.testing.assert_array_equal(np.asarray(state1.E), np.asarray(state2.E))


_P = 2 * np.pi  # omega = 1
_TRUTH = dict(x=1.5, G0=100.0, tau0=0.1)


def _truth_series(n_particles=1000, n_cycles=8, seed=7):
    """MC stress generated at the truth; sample i belongs to time (i+1)*dt."""
    from rheojax.utils.sgr_monte_carlo import simulate_oscillatory

    ppc = 100
    tt, _, s = simulate_oscillatory(
        key=jax.random.PRNGKey(seed),
        gamma_0=1.0,
        omega=1.0,
        n_cycles=n_cycles,
        points_per_cycle=ppc,
        x=_TRUTH["x"],
        n_particles=n_particles,
        k=_TRUTH["G0"],
        Gamma0=1 / _TRUTH["tau0"],
        xg=1.0,
    )
    return np.asarray(tt) + _P / ppc, np.asarray(s)


class TestLAOSMCFit:
    """LAOS MC fit: absolute-time alignment and derivative-free recovery."""

    @pytest.mark.parametrize("t0_off", [0.0, 0.25, 0.5])
    @pytest.mark.parametrize("span", [3.0, 3.5, 3.9])
    def test_objective_at_truth_is_noise_floor_any_offset_and_span(self, t0_off, span):
        """Replaces the old t-t[0] / stretched-time mapping (objective 0.96 at
        t0=5P, 575 at 5P+P/4, 1116 at 5P+P/2, ~573 for a 5.5P span)."""
        from rheojax.utils.sgr_monte_carlo import laos_mc_stress

        tt, s = _truth_series()
        t0 = (3 + t0_off) * _P
        t = np.linspace(t0, t0 + span * _P, 300)
        y = np.interp(t, tt, s)
        f = laos_mc_stress(t, 1.0, 1.0, 1000, seed=42, points_per_cycle=100)
        rel = np.sum((f(**_TRUTH) - y) ** 2) / np.sum(y**2)
        assert rel < 0.01  # noise floor (different seed); old mapping gave >= 0.9
        wrong = np.sum((f(1.5, 1.0, 0.1) - y) ** 2) / np.sum(y**2)
        assert wrong > 10 * rel  # still discriminates

    def test_fit_recovers_parameters_from_offset_start(self):
        """Old L-BFGS-B stopped at nit=0 (x=1.2, tau0=0.3 unchanged). Data share
        the fit seed so truth is exactly representable; start is off by 20-200%."""
        from rheojax.utils.sgr_monte_carlo import fit_laos_mc

        tt, s = _truth_series(n_particles=500, n_cycles=6, seed=42)
        t = tt[225:525]  # starts at 2.25P + dt, spans < 3P (not whole periods)
        res = fit_laos_mc(
            t,
            s[225:525],
            1.0,
            1.0,
            500,
            x0=1.2,
            tau0_0=0.3,
            max_iter=30,
            points_per_cycle=100,
        )
        x, G0, tau0 = res.x
        assert res.success and res.nit > 0 and res.fun < 0.01 * res.fun0
        assert abs(x - 1.5) / 1.5 < 0.10
        assert abs(G0 - 100.0) / 100.0 < 0.10
        assert abs(tau0 - 0.1) / 0.1 < 0.10

    def test_no_improvement_is_not_reported_as_converged(self):
        from rheojax.utils.sgr_monte_carlo import fit_laos_mc

        t = np.linspace(0, 2 * _P, 50)
        res = fit_laos_mc(
            t, np.zeros_like(t) + 1e-3, 1.0, 1.0, 64, 1.5, 0.1, max_iter=1
        )
        # Constant target is unreachable: either it improved or success is False
        assert res.success == bool(res.fun < res.fun0 - 1e-12 or res.fun0 < 1e-3)
