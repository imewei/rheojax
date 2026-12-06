"""Tests for rheojax.utils.sgr_population_balance (SGR PB solver)."""

import numpy as np
import pytest

from rheojax.core.jax_config import safe_import_jax

jax, jnp = safe_import_jax()

from rheojax.utils.sgr_population_balance import SGRPBGrid, create_grid


@pytest.mark.smoke
class TestSGRPopulationBalance:
    """Smoke tests for SGR Population Balance grid construction."""

    def test_create_grid_default(self):
        grid = create_grid()
        assert isinstance(grid, SGRPBGrid)
        assert grid.dE > 0
        assert grid.dell > 0

    def test_create_grid_custom(self):
        grid = create_grid(E_max=5.0, ell_max=1.0, N_E=32, N_ell=64)
        assert grid.E_centers.shape == (32,)
        assert grid.ell_centers.shape == (64,)

    def test_grid_edges_consistent(self):
        grid = create_grid(N_E=16, N_ell=32)
        # Edges should be one more than centers
        assert grid.E_edges.shape[0] == grid.E_centers.shape[0] + 1
        assert grid.ell_edges.shape[0] == grid.ell_centers.shape[0] + 1

    def test_grid_centers_within_edges(self):
        grid = create_grid(N_E=16, N_ell=32)
        E_centers = np.asarray(grid.E_centers)
        E_edges = np.asarray(grid.E_edges)
        # All centers should be within edge range
        assert np.all(E_centers >= E_edges[0])
        assert np.all(E_centers <= E_edges[-1])


def _mass(P, g):
    return float(jnp.sum(P) * g.dE * g.dell)


class TestPBConservationAndSymmetry:
    """Mass, positivity, rest state and sample alignment of the PB solver."""

    def test_mass_conserved_under_sustained_shear(self):
        from rheojax.utils.sgr_population_balance import (
            initialize_equilibrium,
            step_pb,
        )

        g = create_grid()
        st = initialize_equilibrium(g)
        for _ in range(200):  # 20 strain units at gamma_dot = 1
            st, _ = step_pb(st, g, 1.0, 0.1, 1.5)
        assert _mass(st.P, g) == pytest.approx(1.0, abs=1e-10)
        assert float(jnp.min(st.P)) >= 0.0

    def test_advection_positive_and_conservative_at_large_courant(self):
        from rheojax.utils.sgr_population_balance import (
            advection_operator,
            initialize_equilibrium,
        )

        g = create_grid()
        P0 = initialize_equilibrium(g).P
        for c in (1.0, 0.3, -0.7, 1e-3):  # Courant 32, 9.6, 22.4, 0.032
            P1 = advection_operator(P0, c, 1.0, g.dell)
            assert float(jnp.min(P1)) >= 0.0
            assert _mass(P1, g) == pytest.approx(1.0, abs=1e-12)
            # shift of the mean strain equals the applied strain
            ell = g.ell_centers[None, :]
            mean = float(jnp.sum(ell * P1) * g.dE * g.dell)
            assert mean == pytest.approx(c, abs=1e-12)

    @pytest.mark.parametrize("N_ell", [128, 129])
    def test_zero_stress_at_rest(self, N_ell):
        from rheojax.utils.sgr_population_balance import (
            initialize_equilibrium,
            simulate_constant_rate,
            step_pb,
        )

        g = create_grid(N_ell=N_ell)
        st = initialize_equilibrium(g)
        P = np.asarray(st.P)
        np.testing.assert_array_equal(P, P[:, ::-1])
        _, sigma = step_pb(st, g, 0.0, 0.01, 1.5)
        # was -k*dell/2 = -0.015625 on the default even grid
        assert abs(float(sigma)) < 1e-15
        _, s = simulate_constant_rate(0.0, 10.0, 0.1, 1.5, grid=g)
        np.testing.assert_allclose(np.asarray(s), 0.0, atol=1e-15)

    def test_oscillatory_samples_are_aligned(self):
        from rheojax.utils.sgr_population_balance import simulate_oscillatory

        ppc = 32
        tt, gam, _ = simulate_oscillatory(0.05, 2.0, 1, ppc, 1.5)
        tt, gam = np.asarray(tt), np.asarray(gam)
        dt = np.pi / ppc
        np.testing.assert_allclose(tt, dt * (np.arange(ppc) + 1), rtol=1e-12)
        np.testing.assert_allclose(gam, 0.05 * np.sin(2.0 * tt), atol=1e-15)

    def test_steady_stress_converges_with_domain(self):
        """Widening [-ell_max, ell_max] at fixed dell leaves the stress unchanged
        once the boundary outflow is negligible."""
        from rheojax.utils.sgr_population_balance import simulate_constant_rate

        out = []
        for ell_max, n in ((6.0, 384), (8.0, 512)):
            g = create_grid(ell_max=ell_max, N_ell=n)
            _, s = simulate_constant_rate(0.1, 300.0, 0.05, 1.5, grid=g)
            out.append(float(np.mean(np.asarray(s)[-50:])))
        assert out[0] == pytest.approx(out[1], rel=1e-4)
