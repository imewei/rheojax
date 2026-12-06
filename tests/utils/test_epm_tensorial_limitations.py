"""Characterization of the simplified tensorial EPM propagator (documented limits).

``make_tensorial_propagator_q`` is a closed-form coupling, not the exact plane-strain
Eshelby operator (see the tensorial EPM page). These tests pin what is true today:
the shear-shear entry equals the scalar kernel and the shear row and column have the
exact plane-strain form (mirror parity, equilibrium, compatibility), while the
normal-normal diagonal is simplified, so a compatible plastic strain is NOT
annihilated by the full operator. If the exact operator is ever installed the
second test fails and the documentation note must be updated with it.
"""

from __future__ import annotations

import numpy as np
import pytest

from rheojax.utils.epm_kernels import make_propagator_q
from rheojax.utils.epm_kernels_tensorial import make_tensorial_propagator_q

L = 32


@pytest.mark.parametrize("nu", [0.0, 0.25, 0.45])
def test_shear_shear_entry_equals_the_scalar_quadrupolar_propagator(nu):
    G = np.asarray(make_tensorial_propagator_q(L, nu, 1.0))
    scalar = np.asarray(make_propagator_q(L, L, 1.0))
    np.testing.assert_allclose(G[2, 2], scalar, atol=1e-12)


@pytest.mark.parametrize("nu", [0.0, 0.25, 0.45])
def test_compatible_plastic_strain_is_not_annihilated_documented_limitation(nu):
    G = np.asarray(make_tensorial_propagator_q(L, nu, 1.0))
    qx = np.fft.fftfreq(L) * 2 * np.pi
    qy = np.fft.rfftfreq(L) * 2 * np.pi
    i, j = 5, 3
    q = np.array([qx[i], qy[j]])
    qh = q / np.linalg.norm(q)
    a = np.array([0.7, -0.4])
    eps = np.array([qh[0] * a[0], qh[1] * a[1], 0.5 * (qh[0] * a[1] + qh[1] * a[0])])
    residual = np.abs(G[:, :, i, j] @ eps).max()
    assert residual > 0.1 * np.abs(G[:, :, i, j]).max()


def _reflect(a, axis):
    """Periodic mirror image of a lattice field: site k -> site -k (mod L)."""
    return np.roll(np.flip(a, axis), 1, axis)


def _kernel(entry, n):
    return np.fft.irfft2(entry, s=(n, n))


@pytest.mark.parametrize("n", [32, 31])
@pytest.mark.parametrize("nu", [0.0, 0.25, 0.45])
def test_normal_shear_kernel_is_odd_under_both_mirrors(n, nu):
    """x -> -x (or y -> -y) keeps sigma_xx, sigma_yy and flips eps_xy, so the
    real-space sigma_xx and sigma_yy responses to an eps_xy event are odd under
    each mirror; the shear-shear and xx-yy responses are even."""
    G = np.asarray(make_tensorial_propagator_q(n, nu, 1.0))
    for i in (0, 1):
        k = _kernel(G[i, 2], n)
        assert np.abs(k).max() > 1e-3
        for axis in (0, 1):
            np.testing.assert_allclose(_reflect(k, axis), -k, atol=1e-12)
    for i, j in ((2, 2), (0, 1)):
        k = _kernel(G[i, j], n)
        for axis in (0, 1):
            np.testing.assert_allclose(_reflect(k, axis), k, atol=1e-12)


@pytest.mark.parametrize("n", [32, 31])
def test_propagator_spectrum_is_hermitian(n):
    """Every entry is the rfft2 half of a real kernel: the round trip through
    real space is lossless (no content irfft2 has to discard)."""
    G = np.asarray(make_tensorial_propagator_q(n, 0.3, 1.0))
    for i in range(3):
        for j in range(3):
            back = np.fft.rfft2(_kernel(G[i, j], n))
            np.testing.assert_allclose(back, G[i, j], atol=1e-12)


@pytest.mark.parametrize("nu", [0.0, 0.25, 0.45])
def test_shear_event_response_is_in_equilibrium_and_compatible_free(nu):
    """The stress column driven by an eps_xy event is divergence free,
    q_j sigma_ij(q) = 0, and the shear row annihilates a compatible plastic
    strain sym(q_hat x a) (Voigt [eps_xx, eps_yy, gamma_xy])."""
    n = 32
    G = np.asarray(make_tensorial_propagator_q(n, nu, 1.0))
    qx = np.fft.fftfreq(n) * 2 * np.pi
    qy = np.fft.rfftfreq(n) * 2 * np.pi
    QX, QY = np.meshgrid(qx, qy, indexing="ij")
    interior = (np.abs(QX) < np.pi) & (QY < np.pi)
    sxx, syy, sxy = G[0, 2], G[1, 2], G[2, 2]
    assert np.abs(QX * sxx + QY * sxy)[interior].max() < 1e-12
    assert np.abs(QX * sxy + QY * syy)[interior].max() < 1e-12
    q = np.hypot(QX, QY)
    c = np.where(q > 0, QX / np.where(q > 0, q, 1.0), 0.0)
    s = np.where(q > 0, QY / np.where(q > 0, q, 1.0), 0.0)
    a1, a2 = 0.7, -0.4
    u = (c * a1, s * a2, c * a2 + s * a1)
    row = G[2, 0] * u[0] + G[2, 1] * u[1] + G[2, 2] * u[2]
    assert np.abs(row[interior]).max() < 1e-12


@pytest.mark.parametrize("nu", [0.0, 0.25, 0.45])
def test_propagator_is_negative_semidefinite(nu):
    """Elastic redistribution cannot create energy: each 3x3 G(q) is NSD."""
    G = np.asarray(make_tensorial_propagator_q(32, nu, 1.0))
    ev = np.linalg.eigvalsh(np.moveaxis(G, (0, 1), (-2, -1)))
    assert ev.max() < 1e-12
