"""Scoring of posterior draws against the data (building blocks of the fit check).

The prediction handling is the sampler's own (``observation_loc`` from
``rheojax.core.numpyro_model_builder``), so a draw is scored on exactly the
quantity the likelihood compares with the data. Every draw is scored; draws
are processed in chunks to bound memory, never subsampled.

Rule (``RULE``, ``evaluate``), chosen by measurement on posteriors known
exactly (``tests/core/fit_check_cases.py``, 500 independent draws per run).

Statistic. Per part ``j`` (real, imaginary or log, each with ``m`` values;
``p`` latent parameters shared; ``e_j`` the draw's RMS error, ``r_j`` the
reference's), the draw's excess sum of squares in units of the noise
variance read off the reference's residuals,

    (m e_j^2 - m r_j^2) / (p m r_j^2 / (m - p)),

is compared with the F(p, m - p) quantile at ``1 - (1 - level) / n_parts``
(Bonferroni, ``level = 0.9999``). A draw is bad when any part exceeds its
cutoff or its prediction is not finite; the result is suspect when more than
2% of draws are bad. Parts are separate because the sampler fits one noise
scale per channel (``sigma_real``, ``sigma_imag``): pooling them lets a miss
in the precise channel pass.

Contract. Each part's cutoff is exact (a draw exceeds it with probability
``(1 - level) / n_parts`` under the posterior) only for a single part, or
for separable parts each with its own coefficients and its own least-squares
optimum, and then under these assumptions: a full-rank, unconstrained model
linear in those coefficients, a least-squares reference, white Gaussian
noise common within the part, a flat prior on the coefficients and
``1/sigma^2`` on the noise scale, and ``p`` equal to that part's own
coefficient count (a larger ``p``, as when ``n_latent`` counts every
parameter, is conservative). Bonferroni then bounds the joint per-draw rate
by ``1 - level`` whether or not parts are independent. With coefficients
shared across parts the per-part F law does not hold (the joint optimum need
not minimise each part, and the joint posterior is not each part's own); the
rule is then a heuristic, measured on one shared-coefficient complex case
below. Likewise for nonlinear or constrained models, informative priors,
rank deficiency or non-Gaussian noise. The reference error serves both as
the baseline and as the noise estimate, so a floor applied upstream (Task 3)
raises both. The check is one-sided: a reference worse than the draws lets
them pass.

Measured (observed, not guaranteed). 10 calibrated cases, 200 runs each:
Maxwell flow with 4 points; 1-3 parameter real, log-space, complex,
heteroscedastic-complex and shared-coefficient complex linear models, 12-60
values, 1-10% noise. The criterion is per case: at most 1% of runs suspect,
reported with the case's one-sided 95% Clopper-Pearson upper bound
(0/200: 1.49%, 1/200: 2.35%).

    seeds              per case                          total (descriptive)
    0-199 (tuning)     1/200 on 2 cases, 0/200 on 8      2 of 2000 runs
    1000-1199 (new)    1/200 on 1 case,  0/200 on 9      1 of 2000 runs

The shared-coefficient case is 0/200 on both seed ranges. Mean bad fraction
per case at most 0.0003 on the tuning seeds and 0.0002 on the new ones
(0.00000 on the flow case). Detection, seeds 0-49 and 1000-1049: cold Zener
(draws 50x the reference error), Maxwell creep missing 99% of the viscous
rise, and a complex case whose precise channel is missed (RMS (100, 1)
against (100, 0.01)) are suspect on 100/100 seeds each. Rejected candidates
on the tuning seeds: the draft (3 x max(reference, 0.1% floor), 2%) flags
200/200 flow runs and 0/50 creep; pooled excess over chi-square(p) at .999
flags 200/200 flow runs, up to 21% on the others, and catches 20/50 channel
misses.

Power against a shifted posterior: a 2-parameter line (5% noise) whose exact
posterior draws are all shifted by one constant so that the posterior's
centre has an RMS error ``k`` times the reference's (single draws can land
closer). Suspect runs out of 200 at each grid value of ``k``, up to the
smallest with >= 95% detection:

    dof   k: 1.1 1.25 1.5   2  2.5   3    4    5  6-10  12  16  20  24
     3         0    0   0   0    0   0    0    0    0    1   2  76 200
     6         0    0   0   0    2   8  171  200
    12         1    3  33 200
    30        38  200

Smallest such ``k``: 24 at 3 residual degrees of freedom, 5 at 6, 2 at 12,
1.25 at 30. The minimum residual dof is the caller's gate (Task 3). Case
``bad_reference_flow`` (draws wrong by 5x but closer to the data than a
stalled reference) passes: the documented limit.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy import stats

from rheojax.core.jax_config import safe_import_jax
from rheojax.core.numpyro_model_builder import (
    observation_loc,
    observation_log_loc,
)

jax, jnp = safe_import_jax()

PARTS = ("real", "imag", "log")


class FitCheckUnavailable(RuntimeError):
    """The fit check cannot be computed for this model, data or posterior."""


@dataclass(frozen=True)
class DrawScores:
    """Per-draw RMS error against the data."""

    err: np.ndarray  # (n_draws, n_parts) RMS error per part
    parts: tuple[str, ...]
    nonfinite: np.ndarray  # (n_draws,) bool, raw prediction had a non-finite value


def make_loc_fn(
    model,
    X_jax,
    test_mode,
    protocol_kwargs: dict,
    *,
    is_complex_data: bool,
    returns_2col: bool,
) -> Callable[[jax.Array], tuple[jax.Array, jax.Array]]:
    """Return ``params -> (loc, any_nonfinite)`` with the sampler's handling.

    ``params`` is a full parameter vector in ``list(model.parameters)`` order.
    Non-finite values are flagged on the raw prediction, then zeroed as the
    sampler does before the likelihood location is formed.
    """

    def loc_fn(params):
        raw = model.model_function(X_jax, params, test_mode, **protocol_kwargs)
        finite = jnp.isfinite(raw)
        loc = observation_loc(
            jnp.where(finite, raw, 0.0),
            model_returns_2col=returns_2col,
            is_complex_data=is_complex_data,
        )
        return loc, ~finite.all()

    return loc_fn


def score_draws(
    loc_fn: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
    y: np.ndarray,
    draws: np.ndarray,
    *,
    complex_data: bool,
    log_space: bool,
    chunk: int = 64,
) -> DrawScores:
    """RMS error of every draw's prediction against ``y``.

    ``draws`` is ``(n_draws, n_params)``. Complex data (``y`` stacked as real
    then imaginary, or a complex array) gives parts ``("real", "imag")``;
    otherwise ``("log",)`` for log space (RMS of differences of logarithms,
    prediction floored at ``1e-30``) or ``("real",)``.

    ``y`` must be the observation as the sampler prepared it (what
    ``observation_y`` returns, or the stacked complex vector of the public
    ``fit_bayesian`` path), not raw data: a prediction whose shape differs
    from its target raises ``ValueError`` instead of broadcasting.
    """
    if isinstance(chunk, bool) or not isinstance(chunk, (int, np.integer)) or chunk < 1:
        raise ValueError(f"chunk must be a positive int, got {chunk!r}")
    if complex_data and log_space:
        raise ValueError("log_space is not defined for complex data")
    y = np.asarray(y)
    y = y.astype(np.complex128 if np.iscomplexobj(y) else np.float64)
    draws = np.asarray(draws, dtype=np.float64)
    if draws.ndim != 2 or draws.shape[0] == 0:
        raise ValueError(f"draws must be a non-empty 2-D array, got {draws.shape}")

    if complex_data:
        if np.iscomplexobj(y):
            targets = (y.real, y.imag)
        else:
            half, rest = divmod(y.shape[0], 2)
            if rest:
                raise ValueError("stacked complex y must have even length")
            targets = (y[:half], y[half:])
        parts: tuple[str, ...] = ("real", "imag")
    elif log_space:
        if not np.all(y > 0):
            raise ValueError("log-space scoring needs strictly positive y")
        targets, parts = (np.log(y),), ("log",)
    else:
        targets, parts = (y,), ("real",)
    targets_j = tuple(jnp.asarray(t, dtype=jnp.float64) for t in targets)

    def score_one(params):
        loc, nonfinite = loc_fn(params)
        if complex_data:
            comps = (jnp.real(loc), jnp.imag(loc))
        elif log_space:
            comps = (observation_log_loc(loc),)
        else:
            comps = (loc,)
        for c, t in zip(comps, targets_j, strict=True):
            if c.shape != t.shape:
                raise ValueError(
                    f"prediction shape {c.shape} does not match observation "
                    f"shape {t.shape}"
                )
        err = jnp.stack(
            [
                jnp.sqrt(jnp.mean((c - t) ** 2))
                for c, t in zip(comps, targets_j, strict=True)
            ]
        )
        return err, nonfinite

    score_chunk = jax.jit(jax.vmap(score_one))
    errs, flags = [], []
    for start in range(0, draws.shape[0], chunk):
        err, nonfinite = score_chunk(jnp.asarray(draws[start : start + chunk]))
        errs.append(np.asarray(err))
        flags.append(np.asarray(nonfinite, dtype=bool))
    return DrawScores(np.concatenate(errs), parts, np.concatenate(flags))


def resolved_site_values(
    numpyro_model, X, names: Sequence[str], *, seed: int = 0
) -> dict[str, float]:
    """Values of the sites the sampler holds constant, read from its own closure.

    ``numpyro_model`` is the function returned by ``build_numpyro_model`` and
    ``X`` its independent variable; ``names`` are the parameter names (the
    ``param_names`` it was built with). The model is traced once (no MCMC, no
    observations) with sampled sites initialised by ``init_to_uniform``, which
    also works for improper priors; every parameter in ``names`` that the
    sampler records as a deterministic site (fixed parameters and parameters
    pinned by equal bounds) is returned. Other deterministic sites, such as
    ``num_nonfinite``, depend on the draw and are not constants. A parameter
    drawn from a prior, including one with equal bounds, is not.
    """
    import numpyro
    from numpyro.infer import init_to_uniform

    seeded = numpyro.handlers.seed(numpyro_model, seed)
    substituted = numpyro.handlers.substitute(seeded, substitute_fn=init_to_uniform)
    trace = numpyro.handlers.trace(substituted).get_trace(X)
    return {
        name: float(site["value"])
        for name, site in trace.items()
        if name in names
        and site["type"] == "deterministic"
        and np.ndim(site["value"]) == 0
    }


def full_draw_matrix(
    model,
    posterior_samples: dict[str, np.ndarray],
    resolved: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Posterior draws as ``(n_draws, n_params)`` in ``list(model.parameters)`` order.

    A name absent from ``posterior_samples`` is filled from ``resolved`` (see
    ``resolved_site_values``: the sampler's own constant sites); a name found
    in neither raises ``FitCheckUnavailable``. MCMC ``get_samples()`` already
    contains the deterministic sites, so ``resolved`` only matters for
    posteriors that were filtered by hand.
    """
    resolved = {} if resolved is None else resolved
    names = list(model.parameters)
    sampled = {
        n: np.asarray(posterior_samples[n], dtype=np.float64).reshape(-1)
        for n in names
        if n in posterior_samples
    }
    if not sampled:
        raise FitCheckUnavailable("posterior has no draws of the model parameters")
    n_draws = next(iter(sampled.values())).shape[0]

    columns = []
    for name in names:
        if name in sampled:
            columns.append(sampled[name])
        elif name in resolved:
            columns.append(np.full(n_draws, float(resolved[name])))
        else:
            raise FitCheckUnavailable(
                f"parameter {name!r} is in neither the posterior samples nor the "
                "sampler's constant sites"
            )
    return np.column_stack(columns)


@dataclass(frozen=True)
class Rule:
    """Statistic and cutoffs of the fit check (see the module docstring)."""

    statistic: str
    level: float  # joint per-draw level of the F cutoffs (Bonferroni over parts)
    bad_fraction: float  # suspect above this fraction of bad draws


RULE = Rule(statistic="likelihood_excess_f_per_part", level=0.9999, bad_fraction=0.02)


@dataclass(frozen=True)
class InitProvenance:
    """Whether a warm start was requested, attempted and applied."""

    requested: bool = False
    attempted: bool = False
    applied: bool = False
    note: str | None = None


@dataclass(frozen=True)
class FitCheck:
    """Verdict of the fit check on a posterior."""

    status: Literal["ok", "suspect", "not_checked", "off"]
    reason: str | None = None
    bad_fraction: float | None = None
    draws_scored: int = 0
    sample_error: dict[str, float] = field(default_factory=dict)  # median per part
    reference_error: dict[str, float] = field(default_factory=dict)
    reference_source: Literal["fitted", "caller_values", "copy_fit"] | None = None
    init: InitProvenance = field(default_factory=InitProvenance)


def _bad_fraction_se(bad: np.ndarray, n_chains: int) -> tuple[float, str]:
    """Standard error of the bad fraction, and how it was computed.

    The largest of three estimates (conservative):

    - within-chain batch means: each chain's bad-draw indicator split into
      non-overlapping batches of ``floor(sqrt(n))`` draws (``n`` per chain),
      the variance of the batch means estimating that of the chain's
      fraction, chains combined as independent equal-length means; only for
      chains of at least 100 draws (at least 10 batches);
    - between-chain: the spread of per-chain fractions over
      ``sqrt(n_chains)`` (2 or more chains), which sees chains that disagree;
    - binomial: independent draws.
    """
    n = bad.size
    frac = float(bad.mean())
    per_chain = bad.reshape(n_chains, -1).astype(np.float64)
    n_per = per_chain.shape[1]
    estimates = {"binomial": float(np.sqrt(frac * (1.0 - frac) / n))}
    if n_chains > 1:
        chain_frac = per_chain.mean(axis=1)
        estimates["between-chain"] = float(chain_frac.std(ddof=1) / np.sqrt(n_chains))
    if n_per >= 100:
        size = int(np.sqrt(n_per))
        n_batches = n_per // size
        batches = per_chain[:, : n_batches * size].reshape(n_chains, n_batches, size)
        chain_var = batches.mean(axis=2).var(axis=1, ddof=1) / n_batches
        estimates[f"batch means ({n_batches} of {size} draws)"] = float(
            np.sqrt(chain_var.sum()) / n_chains
        )
    chains = f"{n_chains} chain" + ("s" if n_chains > 1 else "")
    used = max(estimates, key=estimates.__getitem__)
    note = f"largest of {', '.join(estimates)}: {used}; {chains}"
    if n_per < 100:
        note += ", under 100 draws per chain, no batch means"
    return estimates[used], note


def evaluate(
    scores: DrawScores,
    reference_err: dict[str, float],
    *,
    n_values: int,
    n_latent: int,
    n_chains: int = 1,
) -> FitCheck:
    """Apply ``RULE`` to scored draws; returns ``ok`` or ``suspect``, never
    ``not_checked``.

    ``n_values`` counts all observed values (real and imaginary parts each
    count); each part holds ``n_values / n_parts`` of them. ``n_latent`` is
    the number of sampled parameters that shape the prediction, shared by all
    parts. Draws must be ordered chain by chain (as ``get_samples()``
    flattens them), ``n_chains`` dividing their number.

    Inputs outside the rule's domain raise ``ValueError``: fewer than one
    residual degree of freedom per part, a negative or non-finite reference
    error, parts that differ from the scored ones. The caller's eligibility
    gate (Task 3) turns those cases into ``not_checked`` before calling this.
    """
    parts = scores.parts
    if set(reference_err) != set(parts):
        raise ValueError(
            f"reference_err parts {sorted(reference_err)} differ from the "
            f"scored parts {list(parts)}"
        )
    ref = np.array([reference_err[p] for p in parts], dtype=np.float64)
    if not np.all(np.isfinite(ref)) or np.any(ref < 0):
        raise ValueError(f"reference errors must be finite and >= 0, got {ref}")
    if n_latent < 1:
        raise ValueError(f"n_latent must be at least 1, got {n_latent}")
    per_part, rest = divmod(n_values, len(parts))
    if rest:
        raise ValueError(f"n_values={n_values} is not divisible by {len(parts)} parts")
    dof = per_part - n_latent
    if dof < 1:
        raise ValueError(
            f"{per_part} values per part and n_latent={n_latent} leave no "
            "residual degree of freedom"
        )
    n_draws = scores.err.shape[0]
    if n_chains < 1 or n_draws % n_chains:
        raise ValueError(f"n_chains={n_chains} does not divide {n_draws} draws")

    # Per part: excess of the draw's SSE over the reference's, in units of
    # n_latent noise variances read off the reference, against an F quantile.
    # Bonferroni over parts keeps the per-draw level at RULE.level jointly.
    q = stats.f.ppf(1.0 - (1.0 - RULE.level) / len(parts), n_latent, dof)
    cut = ref**2 * (1.0 + n_latent * q / dof)  # bad when err**2 > cut
    # NaN errors are bad; with an exact reference (cut 0) any error is bad.
    bad = (~(scores.err**2 <= cut)).any(axis=1) | scores.nonfinite
    frac = float(bad.mean())
    status: Literal["ok", "suspect"] = "suspect" if frac > RULE.bad_fraction else "ok"

    reason = None
    if status == "suspect":
        reason = (
            f"{frac:.1%} of {n_draws} posterior draws fit the data much worse "
            f"than the reference (cutoff {RULE.bad_fraction:.0%})"
        )
    if RULE.bad_fraction / 2 <= frac <= RULE.bad_fraction * 2:
        se, how = _bad_fraction_se(bad, n_chains)
        note = f"bad fraction {frac:.2%}, standard error {se:.2%} ({how})"
        reason = f"{reason}; borderline: {note}" if reason else f"borderline: {note}"

    return FitCheck(
        status=status,
        reason=reason,
        bad_fraction=frac,
        draws_scored=n_draws,
        sample_error={
            p: float(np.median(scores.err[:, i])) for i, p in enumerate(parts)
        },
        reference_error={p: float(reference_err[p]) for p in parts},
    )
