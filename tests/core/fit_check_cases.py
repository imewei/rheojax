"""Cases with known posteriors for calibrating the fit-check rule (no tests here).

Every case is pure NumPy: data, a reference and posterior draws are built
directly and scored as root-mean-square error per part, the quantity
``rheojax.core.fit_check.score_draws`` returns. No MCMC runs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rheojax.core.fit_check import DrawScores

N_DRAWS = 500


@dataclass(frozen=True)
class Case:
    name: str
    scores: DrawScores
    reference_err: dict[str, float]
    n_values: int
    n_latent: int
    data_rms: dict[str, float]  # per part, for the draft rule's 0.1% floor


def _rms_parts(resid: np.ndarray, parts: tuple[str, ...]) -> np.ndarray:
    """RMS of ``resid`` (..., n_values) per part; parts split the values evenly."""
    chunks = np.split(resid, len(parts), axis=-1)
    return np.stack([np.sqrt(np.mean(c**2, axis=-1)) for c in chunks], axis=-1)


def _case(name, y, pred_ref, pred_draws, parts, n_latent) -> Case:
    err = _rms_parts(pred_draws - y, parts)
    ref = _rms_parts(pred_ref - y, parts)
    scores = DrawScores(err, parts, ~np.isfinite(pred_draws).all(axis=-1))
    y_rms = _rms_parts(y, parts)
    return Case(
        name,
        scores,
        dict(zip(parts, ref.tolist(), strict=True)),
        y.size,
        n_latent,
        dict(zip(parts, y_rms.tolist(), strict=True)),
    )


def _posterior(X, y, sigma, rng, n_draws=N_DRAWS):
    """Mean and draws of the exact posterior of ``y = X @ beta + N(0, sigma**2)``.

    Flat prior, known ``sigma`` (a scalar or one value per row). The mean is
    the weighted least-squares optimum.
    """
    w = 1.0 / np.broadcast_to(sigma, y.shape)
    Xw, yw = X * w[:, None], y * w
    beta_hat, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    cov = np.linalg.inv(Xw.T @ Xw)
    return beta_hat, rng.multivariate_normal(beta_hat, cov, size=n_draws)


def _linear_gaussian(name, X, y, sigma, parts, rng) -> Case:
    """Exact posterior draws; the reference is the posterior mean."""
    beta_hat, draws = _posterior(X, y, sigma, rng)
    return _case(name, y, X @ beta_hat, draws @ X.T, parts, X.shape[1])


def calibrated_flow(seed: int) -> Case:
    """Maxwell flow, ``G0`` fixed: ``sigma = eta * rate``, noise 0.1.

    Data are fixed; the seed only draws the exact conditional posterior
    ``eta ~ Normal(1.00233, 0.1 / sqrt(30))``. The residuals of these four
    points (RMS 0.024) are far below the noise, which is what made the
    spec's draft rule flag 17% of draws.
    """
    rate = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.array([1.01, 1.96, 3.02, 4.02])
    rng = np.random.default_rng(seed)
    return _linear_gaussian("flow", rate[:, None], y, 0.1, ("real",), rng)


def _family_case(name, X, mean, noise_frac, parts, rng) -> Case:
    sigma = noise_frac * np.sqrt(np.mean(mean**2))
    y = mean + rng.normal(0.0, sigma, mean.size)
    return _linear_gaussian(name, X, y, sigma, parts, rng)


def calibrated_family(seed: int) -> list[Case]:
    """Nine linear-Gaussian cases with exact posteriors; data vary with the seed.

    1 to 3 parameters, 12 to 60 values, noise 1% to 10% of the RMS signal,
    real, log-space and complex (two-part) scoring, complex channels with
    noise scales 1e4 apart, and complex channels sharing their coefficients.
    """
    rng = np.random.default_rng(10_000 + seed)
    cases = []

    x = np.linspace(0.5, 10.0, 12)
    cases.append(
        _family_case("prop_12_5pct", x[:, None], 3.0 * x, 0.05, ("real",), rng)
    )

    x = np.linspace(0.0, 5.0, 20)
    X = np.column_stack([np.ones_like(x), x])
    cases.append(_family_case("line_20_1pct", X, X @ [2.0, 0.7], 0.01, ("real",), rng))

    x = np.linspace(0.0, 5.0, 12)
    X = np.column_stack([np.ones_like(x), x])
    cases.append(
        _family_case("line_12_10pct", X, X @ [1.0, -0.3], 0.10, ("real",), rng)
    )

    x = np.linspace(-1.0, 1.0, 12)
    X = np.column_stack([np.ones_like(x), x, x**2])
    cases.append(
        _family_case("quad_12_10pct", X, X @ [1.0, 0.5, -2.0], 0.10, ("real",), rng)
    )

    x = np.linspace(-1.0, 1.0, 60)
    X = np.column_stack([np.ones_like(x), x, x**2])
    cases.append(
        _family_case("quad_60_2pct", X, X @ [0.2, 1.5, 0.8], 0.02, ("real",), rng)
    )

    # Power law y = K x^n scored in log space: exactly linear in (log K, n).
    x = np.geomspace(0.01, 100.0, 30)
    X = np.column_stack([np.ones_like(x), np.log(x)])
    mean = X @ [np.log(4.0), 0.6]
    sigma = 0.05  # 5% multiplicative noise
    y = mean + rng.normal(0.0, sigma, mean.size)
    cases.append(_linear_gaussian("powerlaw_log_30_5pct", X, y, sigma, ("log",), rng))

    # Complex data, stacked [G', G'']: G' = a w^2, G'' = b w (24 frequencies).
    w = np.geomspace(0.1, 1.0, 24)
    zero = np.zeros_like(w)
    X = np.vstack([np.column_stack([w**2, zero]), np.column_stack([zero, w])])
    cases.append(
        _family_case(
            "complex_48_3pct", X, X @ [50.0, 20.0], 0.03, ("real", "imag"), rng
        )
    )
    cases.append(calibrated_hetero_complex(seed))
    cases.append(calibrated_shared_complex(seed))
    return cases


def _hetero_complex(rng):
    """G' = a w^2 (noise 100), G'' = b w (noise 0.01), 24 frequencies, stacked."""
    w = np.geomspace(0.1, 1.0, 24)
    zero = np.zeros_like(w)
    X = np.vstack([np.column_stack([w**2, zero]), np.column_stack([zero, w])])
    sigma = np.concatenate([np.full(24, 100.0), np.full(24, 0.01)])
    y = X @ [5e4, 20.0] + rng.normal(0.0, sigma)
    return w, X, y, sigma


def calibrated_hetero_complex(seed: int) -> Case:
    """Complex data whose channels have noise scales 1e4 apart, exact posterior.

    The sampler fits one noise scale per channel (``sigma_real``,
    ``sigma_imag``); this is that posterior with both scales known.
    """
    rng = np.random.default_rng(20_000 + seed)
    _, X, y, sigma = _hetero_complex(rng)
    return _linear_gaussian("complex_hetero_48", X, y, sigma, ("real", "imag"), rng)


def calibrated_shared_complex(seed: int) -> Case:
    """Complex data whose two coefficients both shape both channels.

    ``G' = a w^2 + b w`` (noise 50), ``G'' = a w^3 + b w`` (noise 0.5), 24
    frequencies, exact joint posterior (known noise, flat prior), reference
    at the joint weighted least-squares optimum. The per-part F law is not
    exact here (the joint optimum does not minimise each part on its own);
    this case measures the rule's behaviour as a heuristic.
    """
    rng = np.random.default_rng(40_000 + seed)
    w = np.geomspace(0.1, 10.0, 24)
    X = np.vstack([np.column_stack([w**2, w]), np.column_stack([w**3, w])])
    sigma = np.concatenate([np.full(24, 50.0), np.full(24, 0.5)])
    y = X @ [30.0, 200.0] + rng.normal(0.0, sigma)
    return _linear_gaussian("complex_shared_48", X, y, sigma, ("real", "imag"), rng)


def precise_channel_miss(seed: int = 0) -> Case:
    """The heteroscedastic complex case with only the precise channel missed.

    Reference RMS about (100, 0.01); draws keep G' at its posterior but put
    G'' about 1 away (RMS about (100, 1)): 100 times the reference's error
    in that channel, invisible in a pooled sum of squares.
    """
    rng = np.random.default_rng(seed)
    w, X, y, sigma = _hetero_complex(rng)
    beta_hat, draws = _posterior(X, y, sigma, rng)
    r = w * beta_hat[1] - y[24:]  # orthogonal to w at the optimum
    delta = np.sqrt((1.0 - np.mean(r**2)) / np.mean(w**2))
    draws[:, 1] = beta_hat[1] + delta * (1.0 + 0.01 * rng.standard_normal(N_DRAWS))
    return _case(
        "precise_channel_miss", y, X @ beta_hat, draws @ X.T, ("real", "imag"), 2
    )


def shifted_centre(seed: int, dof: int, k: float) -> Case:
    """Line ``y = a + b x`` (5% noise), posterior shifted so its centre is k times worse.

    ``dof + 2`` points. Exact posterior draws, each prediction shifted by a
    constant ``d`` with ``mean((r + d)**2) = k**2 * mean(r**2)`` (``r`` the
    reference residuals, which average zero): the posterior's centre has RMS
    error exactly ``k`` times the reference's. Individual draws are not
    bounded below by ``k``: a draw whose intercept deviation is near ``-d``
    comes back close to the reference.
    """
    rng = np.random.default_rng(30_000 + 1000 * dof + seed)
    x = np.linspace(0.0, 5.0, dof + 2)
    X = np.column_stack([np.ones_like(x), x])
    mean = X @ [1.0, 0.5]
    sigma = 0.05 * np.sqrt(np.mean(mean**2))
    y = mean + rng.normal(0.0, sigma, x.size)
    beta_hat, draws = _posterior(X, y, sigma, rng)
    ref = np.sqrt(np.mean((X @ beta_hat - y) ** 2))
    d = ref * np.sqrt(k**2 - 1.0)
    return _case(
        f"shifted_centre_{dof}_{k}", y, X @ beta_hat, draws @ X.T + d, ("real",), 2
    )


def cold_zener(seed: int = 0) -> Case:
    """Zener relaxation with draws 50 times further from the data than the reference.

    ``G(t) = Ge + G1 exp(-t / tau)``, 30 points, 1% noise. The draws sit at a
    cold-start point whose curves are about 50 times the reference error away
    (the measured failure was 43 to 54 times).
    """
    rng = np.random.default_rng(seed)
    t = np.geomspace(0.01, 100.0, 30)

    def g(p):
        p = np.atleast_2d(p)
        return p[:, :1] + p[:, 1:2] * np.exp(-t / p[:, 2:3])

    true = np.array([100.0, 1000.0, 1.0])
    mean = g(true)[0]
    sigma = 0.01 * np.sqrt(np.mean(mean**2))
    y = mean + rng.normal(0.0, sigma, t.size)
    # Ge offset d so that the offset curve's RMS error is exactly 50 times the
    # reference's: mean((e + d)**2) = 2500 * mean(e**2), e = g(true) - y.
    e = mean - y
    d = -e.mean() + np.sqrt(e.mean() ** 2 + 2499.0 * np.mean(e**2))
    draws = true + np.column_stack(
        [
            d * (1.0 + 0.02 * rng.standard_normal(N_DRAWS)),
            1000.0 * 0.001 * rng.standard_normal(N_DRAWS),
            0.001 * rng.standard_normal(N_DRAWS),
        ]
    )
    return _case("cold_zener", y, g(true)[0], g(draws), ("real",), 3)


def creep_missed_viscous(seed: int = 0) -> Case:
    """Maxwell creep whose draws miss 99% of the viscous increase.

    ``J(t) = 1/G0 + t/eta``, ``t = geomspace(1e-3, 1, 30)``, ``G0 = 1000``,
    ``eta = 1e5``, absolute noise 1e-8. Draws at ``eta = 1e7``. The viscous
    part (at most 1e-5) is below a 0.1%-of-RMS floor (1e-6) on most points.
    """
    rng = np.random.default_rng(seed)
    t = np.geomspace(1e-3, 1.0, 30)
    X = np.column_stack([np.ones_like(t), t])  # linear in (1/G0, 1/eta)
    y = X @ [1e-3, 1e-5] + rng.normal(0.0, 1e-8, t.size)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    eta = 1e7 * (1.0 + 0.01 * rng.standard_normal(N_DRAWS))
    draws = np.column_stack([np.full(N_DRAWS, 1.0 / 1000.0), 1.0 / eta])
    return _case("creep_missed_viscous", y, X @ coef, draws @ X.T, ("real",), 2)


def bad_reference_flow(seed: int = 0) -> Case:
    """Maxwell flow on ``y = 5x`` with ``y[0] = 1e-5`` and a poor reference.

    ``x = geomspace(0.01, 100, 24)``; reference ``eta = 0.06154`` (raw RMSE
    about 136 Pa, far from the data); draws near ``eta = 1``, which are wrong
    (the data say 5) but closer to the data than the reference.
    """
    rng = np.random.default_rng(seed)
    x = np.geomspace(0.01, 100.0, 24)
    y = 5.0 * x
    y[0] = 1e-5
    eta = 1.0 + 0.01 * rng.standard_normal(N_DRAWS)
    return _case("bad_reference_flow", y, 0.06154 * x, eta[:, None] * x, ("real",), 1)
