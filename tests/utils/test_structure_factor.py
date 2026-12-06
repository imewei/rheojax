"""Tests for rheojax.utils.structure_factor."""

import numpy as np
import pytest

from rheojax.utils.structure_factor import percus_yevick_sk


@pytest.mark.smoke
class TestPercusYevickSk:
    """Tests for Percus-Yevick structure factor."""

    def test_basic_computation(self):
        k = np.linspace(0.1, 30.0, 100)
        phi = 0.40
        Sk = percus_yevick_sk(k, phi)
        assert Sk.shape == (100,)
        assert np.all(np.isfinite(Sk))

    def test_sk_positive(self):
        """S(k) should be positive for all k."""
        k = np.linspace(0.1, 50.0, 200)
        phi = 0.30
        Sk = percus_yevick_sk(k, phi)
        assert np.all(Sk > 0)

    def test_low_phi_approaches_unity(self):
        """At low volume fraction, S(k) -> 1 for all k."""
        k = np.linspace(1.0, 30.0, 50)
        phi = 0.01
        Sk = percus_yevick_sk(k, phi)
        np.testing.assert_allclose(Sk, 1.0, atol=0.1)

    def test_sk_has_peak(self):
        """At moderate phi, S(k) should show a peak near k*sigma ~ 2*pi."""
        k = np.linspace(0.1, 30.0, 500)
        phi = 0.45
        Sk = percus_yevick_sk(k, phi)
        # Peak should exist (max > 1)
        assert np.max(Sk) > 1.0

    def test_custom_sigma(self):
        k = np.linspace(0.01, 10.0, 50)
        phi = 0.30
        Sk = percus_yevick_sk(k, phi, sigma=2.0)
        assert np.all(np.isfinite(Sk))
        assert np.all(Sk > 0)


def _sk_quadrature(q: float, eta: float) -> float:
    """S(q) from numerical quadrature of the PY direct correlation function."""
    from scipy.integrate import quad

    a = (1 + 2 * eta) ** 2 / (1 - eta) ** 4
    b = -6 * eta * (1 + eta / 2) ** 2 / (1 - eta) ** 4
    c = eta * a / 2

    def f(x):
        # sin(qx)/(qx) = sinc(qx/pi); np.sinc is safe at q -> 0
        return x * x * (a + b * x + c * x**3) * np.sinc(q * x / np.pi)

    return 1.0 / (1.0 + 24 * eta * quad(f, 0, 1, epsabs=1e-14, epsrel=1e-13)[0])


class TestPercusYevickSmallQ:
    """Regression: the closed form cancelled catastrophically as q -> 0."""

    @pytest.mark.parametrize("phi", [0.05, 0.2, 0.5])
    def test_compressibility_limit(self, phi):
        s0 = (1 - phi) ** 4 / (1 + 2 * phi) ** 2
        q = np.array([0.0, 1e-12, 1e-8, 1e-5, 1e-3, 1e-2])
        np.testing.assert_allclose(percus_yevick_sk(q, phi), s0, rtol=1e-5)
        # exact at q=0 and at q=1e-5 (was 1e10 for phi=0.5)
        np.testing.assert_allclose(percus_yevick_sk(q[:4], phi), s0, rtol=1e-9)

    @pytest.mark.parametrize("phi", [0.05, 0.3, 0.5])
    def test_matches_quadrature_across_switch(self, phi):
        q = np.array([1e-6, 1e-3, 0.1, 0.5, 0.99, 1.0, 1.01, 2.0, 10.0, 50.0])
        ref = np.array([_sk_quadrature(float(x), phi) for x in q])
        np.testing.assert_allclose(percus_yevick_sk(q, phi), ref, rtol=1e-8)

    def test_shapes_and_finite(self):
        out = percus_yevick_sk(np.array([[1e-6, 0.5], [2.0, 1e4]]), 0.4)
        assert out.shape == (2, 2) and np.all(np.isfinite(out))
        assert np.ndim(percus_yevick_sk(1e-5, 0.4)) == 0
