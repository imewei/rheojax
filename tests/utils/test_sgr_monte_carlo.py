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
    """MC stress generated at the truth (samples at the end of each step)."""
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
        Gamma0=1 / _TRUTH["tau0"],
        xg=1.0,
    )
    return np.asarray(tt), _TRUTH["G0"] * np.asarray(s)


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


class TestMCUnitsAndEquilibrium:
    """Element stiffness is dimensionless; G0 only scales the stress."""

    def test_predict_stress_scales_with_G0(self):
        from rheojax.utils.sgr_monte_carlo import laos_mc_stress

        t = np.linspace(0.3, 3 * _P, 200)
        f = laos_mc_stress(t, 0.2, 1.0, 2000, seed=3, points_per_cycle=64)
        ref = f(1.5, 1.0, 0.1)
        for c in (1e3, 1e6):
            np.testing.assert_allclose(f(1.5, c, 0.1), c * ref, rtol=1e-12)

    def test_fit_is_equivariant_in_stress_units(self):
        from rheojax.utils.sgr_monte_carlo import fit_laos_mc, laos_mc_stress

        t = np.linspace(0.2, 2.5 * _P, 120)
        y = laos_mc_stress(t, 0.5, 1.0, 300, seed=11, points_per_cycle=48)(
            1.6, 1.0, 0.2
        )
        fits = [
            fit_laos_mc(
                t, c * y, 0.5, 1.0, 300, x0=1.3, tau0_0=0.5, seed=11,
                max_iter=5, points_per_cycle=48,
            )
            for c in (1.0, 1e3)
        ]  # fmt: skip
        (x1, g1, t1), (x2, g2, t2) = (f.x for f in fits)
        np.testing.assert_allclose([x2, t2], [x1, t1], rtol=1e-6)
        np.testing.assert_allclose(g2, 1e3 * g1, rtol=1e-6)

    @pytest.mark.parametrize("x,mean", [(1.5, 3.0), (2.5, 2.5 / 1.5), (0.8, 1.0)])
    def test_initial_trap_law(self, x, mean):
        """x > 1: equilibrium P_eq ~ exp(-E(1 - 1/x)); x <= 1: quench (prior)."""
        st = initialize_equilibrium(jax.random.PRNGKey(0), 400_000, x)
        np.testing.assert_allclose(float(jnp.mean(st.E)), mean, rtol=0.01)

    def test_small_amplitude_first_harmonic_matches_analytic(self):
        """Seed-matched timestep convergence toward G*(omega) of the same model."""
        from rheojax.utils.sgr_kernels import Gp
        from rheojax.utils.sgr_monte_carlo import simulate_oscillatory

        x, tau0, g0 = 1.5, 0.1, 0.02
        ref = np.array([float(v) for v in Gp(x, tau0)])
        out = {}
        for ppc in (32, 64, 128):
            tt, gam, s = simulate_oscillatory(
                jax.random.PRNGKey(5), g0, 1.0, 4, ppc, x,
                n_particles=40_000, Gamma0=1.0 / tau0,
            )  # fmt: skip
            tt, s = np.asarray(tt)[ppc:], np.asarray(s)[ppc:]
            A = np.column_stack([g0 * np.sin(tt), g0 * np.cos(tt), np.ones_like(tt)])
            out[ppc] = np.linalg.lstsq(A, s, rcond=None)[0][:2]
        err = {p: np.abs(v / ref - 1).max() for p, v in out.items()}
        # 40k particles: MC scatter ~0.5%; the old first-order scheme with the
        # prior start was 31%/23%/~15% off at 64/128/256 points per cycle.
        assert max(err.values()) < 0.015, err

    def test_oscillatory_samples_are_aligned(self):
        """Returned (t, strain, stress) refer to the same instant (end of step)."""
        from rheojax.utils.sgr_monte_carlo import laos_mc_stress, simulate_oscillatory

        ppc = 32
        tt, gam, s = simulate_oscillatory(
            jax.random.PRNGKey(9), 0.3, 2.0, 2, ppc, 1.4, n_particles=500,
            Gamma0=1.0 / 0.2,
        )  # fmt: skip
        tt, gam = np.asarray(tt), np.asarray(gam)
        dt = np.pi / ppc
        np.testing.assert_allclose(tt, dt * (np.arange(tt.size) + 1), rtol=1e-12)
        np.testing.assert_allclose(gam, 0.3 * np.sin(2.0 * tt), atol=1e-15)
        # laos_mc_stress keeps the same time base (no doubled shift)
        f = laos_mc_stress(tt, 0.3, 2.0, 500, seed=9, points_per_cycle=ppc)
        np.testing.assert_allclose(f(1.4, 1.0, 0.2), np.asarray(s), rtol=1e-12)


class TestMCStepResolvesAllRenewals:
    """step_mc is accurate for any Gamma0*dt (no fixed renewal cap)."""

    @pytest.mark.parametrize("dt", [1e-3, 0.1, 10.0])
    def test_constant_rate_limit_mean_strain(self, dt):
        """x -> inf: rate Gamma0 for every element; mean strain after one step
        is gamma_dot * E[age] = -expm1(-Gamma0 dt) / Gamma0 (gamma_dot = 1)."""
        from rheojax.utils.sgr_monte_carlo import step_mc

        n = 20_000
        st = SGRMCState(E=jnp.zeros(n), ell=jnp.zeros(n), time=0.0)
        new, sigma = step_mc(jax.random.PRNGKey(1), st, 1.0, dt, 1e9, Gamma0=1000.0)
        exact = -np.expm1(-1000.0 * dt) / 1000.0
        # age ~ truncated Exp(1000): relative s.e. of the mean <= 1/sqrt(n) = 0.7%
        assert float(sigma) == pytest.approx(exact, rel=0.03)

    @pytest.mark.parametrize("tau0", [1e-3, 1e-2])
    def test_small_tau0_first_harmonic_matches_analytic(self, tau0):
        from rheojax.utils.sgr_kernels import Gp
        from rheojax.utils.sgr_monte_carlo import simulate_oscillatory

        x, g0, ppc = 1.5, 0.02, 64
        ref = np.array([float(v) for v in Gp(x, tau0)])
        tt, _, s = simulate_oscillatory(
            jax.random.PRNGKey(3), g0, 1.0, 3, ppc, x,
            n_particles=60_000, Gamma0=1.0 / tau0,
        )  # fmt: skip
        tt, s = np.asarray(tt)[ppc:], np.asarray(s)[ppc:]
        A = np.column_stack([g0 * np.sin(tt), g0 * np.cos(tt), np.ones_like(tt)])
        G = np.linalg.lstsq(A, s, rcond=None)[0][:2]
        # six-event cap gave (0.50, 2.43) x ref at tau0 = 1e-3. Seed scatter
        # of G' at 20k particles was up to 6%; 60k gives ~3.5%.
        np.testing.assert_allclose(G, ref, rtol=0.05)

    def test_unaffordable_tau0_raises_instead_of_truncating(self):
        from rheojax.utils.sgr_monte_carlo import laos_mc_stress

        f = laos_mc_stress(np.linspace(0.1, 6.0, 20), 0.02, 1.0, 100)
        with pytest.raises(ValueError, match="attempt times"):
            f(1.5, 1.0, 1e-9)

    def test_fit_lower_tau0_bound_is_admissible(self):
        """The budget-clipped tau0 bound must not trip the budget guard after
        the log/exp round trip (Codex rv7 repro)."""
        from rheojax.utils import sgr_monte_carlo as mc

        w = 0.24383540982688284
        T = 2 * np.pi / w
        t = np.linspace(0, 0.9 * T, 32)
        res = mc.fit_laos_mc(t, np.sin(w * t), 0.2, w, 1, 1.5, 1e-9, max_iter=1)
        assert res.x[2] >= T / mc._MAX_ATTEMPTS_PER_SIM

    def test_forward_mode_derivative_contract(self):
        """Documented contract: forward-mode AD works (pathwise d sigma / d
        gamma_dot = dt for elements that do not yield); reverse mode raises."""
        from rheojax.utils.sgr_monte_carlo import step_mc

        s = SGRMCState(E=jnp.full((16,), 20.0), ell=jnp.zeros(16), time=0.0)

        def f(rate):
            return step_mc(jax.random.PRNGKey(2), s, rate, 0.1, 1.5)[1]

        assert float(jax.jacfwd(f)(1.0)) == pytest.approx(0.1, rel=1e-12)
        with pytest.raises(ValueError, match="while_loop"):
            jax.grad(f)(1.0)
