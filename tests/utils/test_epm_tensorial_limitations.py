"""Characterization of the simplified tensorial EPM propagator (documented limits).

``make_tensorial_propagator_q`` is a closed-form coupling, not the exact plane-strain
Eshelby operator (see the tensorial EPM page). These tests pin what is true today:
the shear-shear entry equals the scalar kernel, while a compatible plastic strain is
NOT annihilated. If the exact operator is ever installed the second test fails and the
documentation note must be updated with it.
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
