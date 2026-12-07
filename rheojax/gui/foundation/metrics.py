"""
Result Metrics
==============

Pure numerical functions for post-fit quality metrics.
No JAX, no Qt — numpy only so they run in the subprocess and in tests.
"""

from __future__ import annotations

import numpy as np


def reduced_chi_squared(
    rss: float, n: int, k: int, sigma2: float | None = None
) -> float:
    """Reduced chi-squared goodness-of-fit statistic.

    Parameters
    ----------
    rss:
        Residual sum of squares (sum of squared residuals).
    n:
        Number of data points.
    k:
        Number of free parameters.
    sigma2:
        Per-point noise variance. If None the result is NaN — returning 1.0
        by setting sigma2=rss/dof would be trivially circular and misleading.
        When the true noise variance is unknown, callers should pass
        ``sigma2=1.0`` to obtain ``rss/dof`` — a meaningful unnormalized
        residual per degree of freedom. Must be finite and strictly positive.

    Returns
    -------
    float
        rss / (sigma2 * dof), where dof = max(n - k, 1).
        Returns float('nan') when sigma2 is None.

    Raises
    ------
    ValueError
        If sigma2 is not None and is not finite and strictly positive.
    """
    dof = max(n - k, 1)
    if sigma2 is None:
        return float("nan")
    if not np.isfinite(sigma2) or sigma2 <= 0.0:
        raise ValueError(f"sigma2 must be finite and > 0, got {sigma2!r}")
    return float(rss / (sigma2 * dof))


def param_uncertainties(covariance) -> list[float]:
    """Parameter 1-sigma uncertainties from a covariance matrix.

    Parameters
    ----------
    covariance:
        Square covariance matrix (array-like), e.g. ``pcov`` from scipy/NLSQ.

    Returns
    -------
    list[float]
        ``[sqrt(cov[0,0]), sqrt(cov[1,1]), ...]``.
        Negative diagonal entries are clamped to 0 before the sqrt.
    """
    cov = np.asarray(covariance)
    return [float(np.sqrt(max(v, 0.0))) for v in np.diag(cov)]


def bfmi(energy) -> float:
    """Energy Bayesian Fraction of Missing Information (E-BFMI).

    Computed as ``mean(diff(E)^2) / var(E)``.  Values below ~0.3 indicate
    poor HMC/NUTS mixing.  A constant energy sequence returns 0.0.

    Parameters
    ----------
    energy:
        1-D array of Hamiltonian energy samples from a NUTS chain.

    Returns
    -------
    float
        E-BFMI value.
    """
    e = np.asarray(energy, dtype=float)
    denom = np.var(e)
    if denom == 0.0:
        return 0.0
    return float(np.mean(np.diff(e) ** 2) / denom)


def worst_chain_bfmi(energy, num_chains: int | None = None) -> float:
    """Worst-chain E-BFMI, matching ``rheojax.core.bayesian_diagnostics``.

    A pathological chain must not be diluted by healthy ones, so the minimum
    over chains is returned. ``energy`` is ``(chains, draws)``, or a flat
    vector that is split into ``num_chains`` equal chains. NaN means the
    chain structure cannot be recovered (flat vector, ``num_chains`` > 1 not
    dividing its length) or the energy is missing.
    """
    e = np.asarray(energy, dtype=float)
    if e.ndim == 0 or e.size == 0:
        return float("nan")
    if e.ndim == 1:
        n = int(num_chains or 1)
        if n < 1 or e.size % n:
            return float("nan")
        e = e.reshape(n, -1)
    elif e.ndim != 2:
        return float("nan")
    values = [bfmi(chain) for chain in e if chain.size > 1]
    return float(np.nanmin(values)) if values else float("nan")
