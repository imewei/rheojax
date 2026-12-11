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
the baseline and as the noise estimate. A precision floor (``precision_floor``)
raises the variance term only; the baseline keeps the reference's own error
(see ``evaluate``). The check is one-sided: a reference worse than the draws
lets them pass.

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
per case at most 0.0003 on the tuning seeds and, on the new ones, 0.0002
rounded to four decimals (observed 0.00023); 0.00000 on the flow case. Detection, seeds 0-49 and 1000-1049: cold Zener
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
1.25 at 30. The minimum residual dof is the caller's gate (``data_gate``). Case
``bad_reference_flow`` (draws wrong by 5x but closer to the data than a
stalled reference) passes: the documented limit.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import warnings
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from scipy import stats

from rheojax.core.jax_config import safe_import_jax
from rheojax.core.numpyro_model_builder import (
    model_returns_2col,
    observation_loc,
    observation_log_loc,
)
from rheojax.core.test_modes import TestMode
from rheojax.logging import get_logger

logger = get_logger(__name__)

jax, jnp = safe_import_jax()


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

    def __post_init__(self) -> None:
        if (self.applied and not self.attempted) or (
            self.attempted and not self.requested
        ):
            raise ValueError(
                "InitProvenance: applied requires attempted, and attempted "
                f"requires requested, got requested={self.requested}, "
                f"attempted={self.attempted}, applied={self.applied}"
            )


_STATUSES = ("ok", "suspect", "not_checked", "off")
_REFERENCE_SOURCES = ("fitted", "caller_values", "copy_fit")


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
    # A ``not_checked`` caused by an unexpected failure in the check itself, as
    # opposed to a deliberate abstention (data gate, no free parameter).
    error: bool = False

    def __post_init__(self) -> None:
        if self.status not in _STATUSES:
            raise ValueError(f"FitCheck status must be one of {_STATUSES}")
        if self.status in ("ok", "suspect") and (
            self.bad_fraction is None or self.draws_scored <= 0
        ):
            raise ValueError(
                f"FitCheck {self.status!r} needs bad_fraction and draws_scored > 0"
            )
        if self.status in ("suspect", "not_checked") and not self.reason:
            raise ValueError(f"FitCheck {self.status!r} needs a reason")
        if self.error and self.status != "not_checked":
            raise ValueError("FitCheck error=True only goes with 'not_checked'")
        # Own copies: the caller's dicts stay independent (plain dicts, so
        # asdict, pickle and JSON users keep working).
        object.__setattr__(self, "sample_error", dict(self.sample_error))
        object.__setattr__(self, "reference_error", dict(self.reference_error))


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
    precision_floor: Mapping[str, float] | None = None,
) -> FitCheck:
    """Apply ``RULE`` to scored draws; returns ``ok`` or ``suspect``, never
    ``not_checked``.

    ``precision_floor`` (per part, RMS units; see ``precision_floor``) replaces
    the reference error in the *variance* term only: the offset keeps the true
    reference error, so with an exact reference a draw is bad when its squared
    error exceeds ``ref**2 + max(ref, floor)**2 * n_latent * q / dof``. A part
    whose floor exceeds its reference error is named in ``reason``. ``None``
    applies no floor (the calibrated rule above).

    ``n_values`` counts all observed values (real and imaginary parts each
    count; ``check_posterior`` leaves out rows repeating an abscissa); each
    part holds ``n_values / n_parts`` of them. ``n_latent`` is
    the number of sampled parameters that shape the prediction, shared by all
    parts. Draws must be ordered chain by chain (as ``get_samples()``
    flattens them), ``n_chains`` dividing their number.

    Inputs outside the rule's domain raise ``ValueError``: fewer than one
    residual degree of freedom per part, a negative or non-finite reference
    error, parts that differ from the scored ones. The caller's eligibility
    gate (``data_gate``) turns those cases into ``not_checked`` before calling this.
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
    floor = np.zeros_like(ref)
    if precision_floor is not None:
        floor = np.array([precision_floor[p] for p in parts], dtype=np.float64)
        if not np.all(np.isfinite(floor)) or np.any(floor < 0):
            raise ValueError(f"precision floors must be finite and >= 0, got {floor}")
    spread = np.maximum(ref, floor)  # noise scale of the variance term
    cut = ref**2 + spread**2 * (n_latent * q / dof)  # bad when err**2 > cut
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
    active = [p for p, r, f in zip(parts, ref, floor, strict=True) if f > r]
    if active:
        shown = ", ".join(
            f"{p} (reference {reference_err[p]:.3g} < floor {f:.3g})"
            for p, f in ((p, floor[parts.index(p)]) for p in active)
        )
        floor_note = f"precision floor active for {shown}"
        reason = f"{reason}; {floor_note}" if reason else floor_note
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


# ---------------------------------------------------------------------------
# Reference snapshot, eligibility and the data-count gate
# ---------------------------------------------------------------------------

# Kept at 4 after measurement (see data_gate).
DATA_PER_LATENT = 4

# Names the planner or the sampler's builder owns: never forward-model inputs.
_RESERVED = frozenset(
    {"test_mode", "model_self", "param_names", "param_bounds", "is_complex_data"}
    | {"scale_info"}
)


def _axis_counts(X, y) -> tuple[int, int, bool]:
    """(finite rows, distinct abscissae among them, equal multiplicities).

    The last item is ``True`` when every distinct abscissa occurs equally often
    among the finite rows (no repeats, or each repeated the same number of
    times).

    A row is finite when its abscissa (a column, for a protocol-encoded ``X``
    of shape ``(k, N)``) and its observation are both finite.
    """
    x = np.atleast_1d(np.asarray(X, dtype=np.float64))
    obs = np.atleast_1d(np.asarray(y))
    rows = int(np.prod(x.shape[:-1]))
    cols = x.reshape(rows if x.ndim > 1 else 1, x.shape[-1])
    if obs.shape[0] != cols.shape[1]:
        raise ValueError(
            f"X has {cols.shape[1]} rows but y has {obs.shape[0]}; they must match"
        )
    ok = np.isfinite(obs).reshape(obs.shape[0], int(np.prod(obs.shape[1:])))
    finite = ok.all(axis=1) & np.isfinite(cols).all(axis=0)
    if not finite.any():
        return 0, 0, True
    _, counts = np.unique(cols[:, finite].T, axis=0, return_counts=True)
    return int(finite.sum()), int(counts.size), bool(np.all(counts == counts[0]))


def data_gate(X, y, *, complex_data: bool, n_latent: int) -> str | None:
    """Reason the data cannot support the fit check, or ``None``.

    ``n_effective`` is the number of distinct abscissa values (columns, for a
    protocol-encoded ``X`` of shape ``(k, N)``) among the rows whose abscissa
    and observation are both finite, times two for complex data (real and
    imaginary part). The gate fails when ``n_effective < 4 * n_latent``, so
    empty input fails (it never raises). Distinct abscissae, not rows: 60 rows
    over 3 timestamps carry the information of 3, so repeated timestamps
    cannot pass on count alone. Correlated records (distinct abscissae that are
    not independent) are not detected; that is a documented limit.

    The rule keeps at least ``3 * n_latent`` residual degrees of freedom per
    real part (``n_latent`` per part for complex data), so ``evaluate`` never
    sees fewer than one. The multiplier 4 was kept after measurement. With the
    gate bypassed, 0 of 145 runs at 3 distinct values per latent site and 0 of
    410 at 4 to 8 were suspect, against 5 of 60 (Maxwell), 6 of 60 (Zener) and
    1 of 25 (6-mode GeneralizedMaxwell) at 2; the runs reuse noise and sampler
    seeds across sizes, so these are descriptive counts. The latent sites are
    the sampled model parameters (noise scales excluded); the gate does not
    establish independence. Power against a shifted posterior (the power table in the
    module docstring: a centre ``k`` times worse than the reference is flagged on 95% of runs, on
    that two-parameter line and grid) depends on the residual degrees of
    freedom:

        residual dof    3     6     12    30
        k               24    5     2     1.25

    so a model at the gate's edge (``n_latent`` 1 or 2 with real data, dof 3
    or 6) only catches a gross miss, and a gate of 4 per latent site is
    permissive for few-parameter models. ``n_latent = 0`` always passes (the
    caller handles it before).
    """
    _, distinct, _ = _axis_counts(X, y)
    n_effective = distinct * (2 if complex_data else 1)
    need = DATA_PER_LATENT * n_latent
    if n_effective >= need:
        return None
    unit = "values (distinct abscissae, real and imaginary parts counted)"
    if not complex_data:
        unit = "values (distinct abscissae)"
    return (
        f"{n_effective} independent {unit} for {n_latent} free parameters; "
        f"at least {need} ({DATA_PER_LATENT} per free parameter) are needed"
    )


class FrozenValues(Mapping):
    """Read-only, pickle- and deepcopy-safe mapping of parameter values."""

    def __init__(self, items: Mapping[str, float] = ()):
        object.__setattr__(
            self, "_items", tuple((str(k), float(v)) for k, v in dict(items).items())
        )

    def __setattr__(self, name, value):
        raise AttributeError("FrozenValues is immutable")

    def __getitem__(self, key: str) -> float:
        for name, value in self._items:
            if name == key:
                return value
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return (name for name, _ in self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __delattr__(self, name):
        raise AttributeError("FrozenValues is immutable")

    def __hash__(self) -> int:
        # Consistent with Mapping equality, which ignores the order.
        return hash(frozenset(self._items))

    def __repr__(self) -> str:
        return f"FrozenValues({dict(self._items)!r})"


@dataclass(frozen=True)
class FitReference:
    """Immutable record of parameter values that fit the observations.

    ``values`` is copied on construction and exposed as a read-only mapping.
    """

    values: Mapping[str, float]
    key: str  # reference_key of the observations and configuration it was made on
    source: Literal["fitted", "caller_values", "copy_fit"]
    converged: bool | None  # None: the fit did not report it

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError(
                f"FitReference key must be a non-empty str, got {self.key!r}"
            )
        if self.source not in _REFERENCE_SOURCES:
            raise ValueError(
                f"FitReference source must be one of {_REFERENCE_SOURCES}, "
                f"got {self.source!r}"
            )
        converged = self.converged
        if isinstance(converged, np.bool_):
            converged = bool(converged)
        if converged is not None and not isinstance(converged, bool):
            raise ValueError(
                f"FitReference converged must be True, False or None, got {converged!r}"
            )
        object.__setattr__(self, "converged", converged)
        object.__setattr__(self, "values", FrozenValues(self.values))


# -- canonical key -----------------------------------------------------------


def _f64(x: np.ndarray) -> np.ndarray:
    """Float64 with ``-0.0`` mapped to ``0.0`` and every NaN to the same NaN."""
    x = np.asarray(x, dtype=np.float64) + 0.0
    return np.where(np.isnan(x), np.nan, x)


def _encode(h, obj: Any) -> None:
    """Feed a typed, order-independent (for mappings) encoding of ``obj``.

    Numbers use fixed-width big-endian encodings; ``-0.0`` equals ``0.0`` and
    all NaNs are one value; mappings are sorted by their encoded keys; arrays
    are hashed by value (dtype class, shape, bytes). Any other object falls
    back to its ``repr`` (a ``repr`` containing an address never matches: an
    extra copy fit, never a false reuse).
    """

    def put(tag: bytes, payload: bytes = b"") -> None:
        h.update(tag + len(payload).to_bytes(8, "big") + payload)

    if obj is None:
        put(b"N")
    elif isinstance(obj, enum.Enum):
        put(b"E", type(obj).__qualname__.encode())
        _encode(h, obj.value)
    elif isinstance(obj, (bool, np.bool_)):
        put(b"B", b"\x01" if obj else b"\x00")
    elif isinstance(obj, (int, np.integer)):
        put(b"I", str(int(obj)).encode())
    elif isinstance(obj, (float, np.floating)):
        put(b"F", _f64(float(obj)).astype(">f8").tobytes())
    elif isinstance(obj, (complex, np.complexfloating)):
        z = complex(obj)
        put(b"C", _f64([z.real, z.imag]).astype(">f8").tobytes())
    elif isinstance(obj, str):
        put(b"S", obj.encode())
    elif isinstance(obj, bytes):
        put(b"Y", obj)
    elif isinstance(obj, Mapping):
        encoded = []
        for k, v in obj.items():
            sub = hashlib.sha256()
            _encode(sub, k)
            encoded.append((sub.digest(), k, v))
        encoded.sort(key=lambda item: item[0])
        put(b"M", str(len(encoded)).encode())
        for _, k, v in encoded:
            _encode(h, k)
            _encode(h, v)
    elif isinstance(obj, (list, tuple)):
        put(b"L", str(len(obj)).encode())
        for item in obj:
            _encode(h, item)
    elif hasattr(obj, "shape") and hasattr(obj, "dtype"):
        a = np.asarray(obj)
        head = f"{a.dtype.kind}{a.shape}".encode()
        if a.dtype.kind == "c":
            data = _f64(np.stack([a.real, a.imag], axis=-1)).astype(">f8").tobytes()
        elif a.dtype.kind == "f":
            data = _f64(a).astype(">f8").tobytes()
        elif a.dtype.kind in "iu":
            data = a.astype(">i8").tobytes()
        elif a.dtype.kind == "b":
            data = a.astype(np.uint8).tobytes()
        else:
            data = repr(a.tolist()).encode()
        put(b"A", head + b":" + data)
    else:
        put(b"R", f"{type(obj).__qualname__}:{obj!r}".encode())


def _observation_form(X, y) -> tuple[np.ndarray, np.ndarray]:
    """The observations as the sampler reads them, in the caller's row order.

    A two-column real ``y`` is the sampler's complex ``G' + iG''``; real data is
    float64, complex data complex128. Rows are not reordered: the sampler
    consumes the pairs in the order given, and order-sensitive forward models
    (Hebraud-Lequeux integrates to the last abscissa) make another order
    another problem. ``fit()`` sorts its observations, so unsorted data given
    to ``fit_bayesian`` after ``fit`` costs one extra copy fit.
    """
    x = np.asarray(X)
    obs = np.asarray(y)
    if obs.dtype.kind != "c" and obs.ndim == 2 and obs.shape[1] == 2:
        obs = obs[:, 0] + 1j * obs[:, 1]
    if obs.dtype.kind == "c":
        obs = obs.astype(np.complex128)
    elif obs.dtype.kind in "biuf":
        obs = obs.astype(np.float64)
    if x.dtype.kind in "biuf":
        x = x.astype(np.float64)
    return x, obs


def _mode_text(test_mode: Any) -> str:
    text = "" if test_mode is None else str(getattr(test_mode, "value", test_mode))
    return text.lower()


def _as_mode(test_mode: Any) -> TestMode | None:
    if test_mode is None or isinstance(test_mode, TestMode):
        return test_mode
    return TestMode(str(test_mode).lower())


def _resolve_mode(test_mode: Any, protocol: Mapping | None) -> Any:
    """The test mode, taken once from the argument or the protocol's own entry."""
    inner = (protocol or {}).get("test_mode")
    if test_mode is None:
        return inner
    if inner is not None and _mode_text(inner) != _mode_text(test_mode):
        raise ValueError(
            f"test_mode={_mode_text(test_mode)!r} conflicts with "
            f"protocol['test_mode']={_mode_text(inner)!r}"
        )
    return test_mode


def _forward_protocol(protocol: Mapping | None) -> dict:
    """Protocol entries that reach the forward model (reserved names removed)."""
    return {
        k: v
        for k, v in (protocol or {}).items()
        if k not in _RESERVED and v is not None
    }


def _model_config(model, X, y, mode: TestMode | None) -> dict:
    try:
        bounds = model._get_parameter_bounds(np.asarray(X), np.asarray(y), mode)
    except Exception:  # noqa: BLE001 - raw bounds are the fallback
        bounds = {}
    params = []
    for name in model.parameters:
        p = model.parameters[name]
        params.append(
            {
                "name": name,
                "bounds": tuple(bounds.get(name, p.bounds) or ()),
                "fixed": bool(p.fixed),
                "prior": getattr(p, "prior", None),
                "units": getattr(p, "units", None),
            }
        )
    config = {"class": type(model).__qualname__, "parameters": params}
    identity = getattr(model, "_fit_check_identity", dict)()
    if identity:  # absent otherwise, so keys without settings are unchanged
        config["settings"] = identity
    return config


def reference_key(
    X,
    y,
    test_mode: str | None,
    protocol: dict,
    likelihood_space: str,
    model,
    *,
    units: tuple[str | None, str | None] | None = None,
) -> str:
    """Hash of what a reference is a reference *for*.

    Covers the observations in the sampler's form and the caller's row order
    (``_observation_form``), the test
    mode (axis), every protocol entry that reaches the forward model (all but
    ``test_mode`` and the builder's own argument names, and ``None`` values;
    private entries such as Maxwell's ``_relaxation_offset`` count), the
    likelihood space, the model class, its forward-shaping constructor
    settings (``_fit_check_identity``, e.g. the EPM lattice size and time
    step; omitted when empty) and, for each parameter, its name,
    effective bounds (``bayesian_parameter_bounds`` applied), fixed flag,
    declared prior and units (not its value). ``units`` are the (x, y) unit
    labels of the observations: the labels of the ``RheoData`` the caller
    passed, taken before any frequency conversion (the conversion is
    deterministic in the label and the hashed arrays are the converted ones, so
    equal labels and arrays are the same problem); ``None`` for a label that is
    unknown (plain arrays, an explicit ``y`` replacing the RheoData's). ``None``
    and both labels ``None`` are equal; a change of units is another reference. Numbers are encoded at fixed
    width, mappings by sorted key, so equal configurations give equal keys.
    Priors from code (``bayesian_prior_factory``) cannot be hashed; ``plan``
    checks the reference against the sampler's traced support instead.
    """
    mode = _resolve_mode(test_mode, protocol)
    xs, ys = _observation_form(X, y)
    h = hashlib.sha256()
    try:
        resolved = _as_mode(mode)
    except ValueError:
        resolved = None
    _encode(
        h,
        {
            "X": xs,
            "y": ys,
            "mode": _mode_text(mode),
            "likelihood": str(likelihood_space),
            "units": None if units is None or not any(units) else list(units),
            "protocol": _forward_protocol(protocol),
            "model": _model_config(model, xs, ys, resolved),
        },
    )
    return h.hexdigest()


# -- the sampler's own sites ------------------------------------------------


@dataclass(frozen=True, eq=False)
class SamplerSupport:
    """Parameter sites of the sampler's model, from its own trace.

    ``free``: names drawn from a prior (``list(model.parameters)`` order).
    ``bounds``: the effective bounds handed to the sampler.
    ``outside`` answers, per site, whether a value is one the sampler can
    reach: a free site's value must be finite and in the prior's support
    (custom priors included, closed at the edges); a constant site (fixed
    parameter, equal bounds) only admits its own value.
    """

    free: tuple[str, ...]
    bounds: dict
    _sites: dict

    def outside(self, values: Mapping[str, float]) -> list[str]:
        """``name=value`` for each value the sampler cannot reach (unknown
        names are ignored)."""
        out = []
        for name, raw in values.items():
            site = self._sites.get(name)
            if site is None:
                continue
            x = float(raw)
            if site["type"] == "deterministic":
                ok = bool(
                    np.isfinite(x)
                    and np.isclose(x, float(site["value"]), rtol=1e-9, atol=0.0)
                )
            else:
                ok = bool(np.isfinite(x) and site["fn"].support(jnp.asarray(x)))
            if not ok:
                out.append(f"{name}={x!r}")
        return out


def sampler_support(model, X, y, test_mode, protocol) -> SamplerSupport:
    """Build the NumPyro model as ``fit_bayesian`` does and trace it once.

    No observations; sites are initialised by ``init_to_uniform`` (which also
    works for improper priors). The model's closure cache is not touched: the
    builder runs against a scratch cache.
    """
    import numpyro
    from numpyro.infer import init_to_uniform

    mode = _as_mode(_resolve_mode(test_mode, protocol))
    if mode is None:
        raise ValueError("test_mode must be resolved before tracing the sampler")
    data = model._prepare_jax_data(X, y)
    names = list(model.parameters)
    bounds = model._get_parameter_bounds(np.asarray(X), np.asarray(y), mode)
    had_cache = hasattr(model, "_closure_cache")
    saved = getattr(model, "_closure_cache", None)
    model._closure_cache = OrderedDict()
    try:
        sampler = model._build_numpyro_model(
            param_names=names,
            param_bounds=bounds,
            test_mode=mode,
            is_complex_data=data["is_complex"],
            scale_info=data["scale_info"],
            **_forward_protocol(protocol),
        )
    finally:
        if had_cache:
            model._closure_cache = saved
        else:
            del model._closure_cache
    seeded = numpyro.handlers.seed(sampler, 0)
    substituted = numpyro.handlers.substitute(seeded, substitute_fn=init_to_uniform)
    trace = numpyro.handlers.trace(substituted).get_trace(data["X_jax"])
    sites = {
        n: trace[n]
        for n in names
        if n in trace and not trace[n].get("is_observed", False)
    }
    free = tuple(n for n in names if n in sites and sites[n]["type"] == "sample")
    return SamplerSupport(free=free, bounds=bounds, _sites=sites)


def count_latent_sites(model, X, y, test_mode, protocol) -> int:
    """Number of sampled parameter sites in the resolved NumPyro trace.

    Counted after effective bounds, fixed flags and custom priors: a fixed
    parameter or one pinned by equal bounds is a deterministic site and does
    not count; a parameter with an explicit prior does, even inside equal
    bounds. Noise scales (``sigma``...) are not parameters and do not count; a
    parameter the protocol does not use still counts.
    """
    return len(sampler_support(model, X, y, test_mode, protocol).free)


@dataclass(frozen=True)
class Plan:
    """What ``fit_bayesian`` does about the reference and the start values.

    ``copy_fit_needed``: fit a copy of the model before sampling (for the
    reference, the warm start, or both). ``use_snapshot``: reference to score
    against without any extra fit. ``init_values``: start values fixed at plan
    time (the caller's ``initial_values``, or the app's values); ``None``
    leaves the sampler's construction as today, and a warm start taken from a
    copy fit is filled in by the caller after that fit. ``init``: provenance
    at plan time (``requested`` as asked; ``attempted`` and ``applied`` stay
    ``False``, and ``note`` may carry a *planned* start-value preview).
    ``skip_reason``: the ``not_checked`` reason, when there is no verdict to
    compute. ``copy_start``: permission to hand the copy fit's values to the
    sampler as the start; true only for the cold warm-start row without
    ``initial_values`` (elsewhere a copy serves the reference only and the
    start the plan preserves, the fitted or app-written values, is kept).
    """

    copy_fit_needed: bool
    use_snapshot: FitReference | None
    init_values: dict[str, float] | None
    init: InitProvenance
    skip_reason: str | None
    copy_start: bool = False  # the copy fit's values may become the start


def _untrusted(ref: FitReference) -> str | None:
    if not all(np.isfinite(v) for v in ref.values.values()):
        return "reference has non-finite parameter values"
    if ref.converged is False:
        return "reference fit did not converge"
    return None


def _same_values(ref: FitReference, model) -> bool:
    if set(ref.values) != set(model.parameters):
        return False
    return all(model.parameters.get_value(n) == v for n, v in ref.values.items())


def plan(
    model,
    *,
    X,
    y,
    test_mode,
    protocol,
    initial_values,
    warm_start: bool,
    fit_check: str,
    units: tuple[str | None, str | None] | None = None,
) -> Plan:
    """Decide the reference and the start values for one ``fit_bayesian`` call.

    ``protocol`` is the resolved forward context (the entries the sampler's
    ``model_function`` receives); callers pass ``model._fit_check_context(...)``,
    the same context the snapshot was keyed on. Its ``test_mode`` entry, if any, must agree
    with the ``test_mode`` argument and is resolved once. Rows are exclusive
    and the first match wins:

    1. ``fit_check="off"`` and not ``warm_start``: no reference, nothing else.
    2. No free latent site: ``skip_reason="no free parameter"``, no copy fit.
    3. A snapshot whose key matches the observations and configuration:
       a non-finite or non-converged one, or one that lies outside what the
       sampler can reach (traced support, ``SamplerSupport.outside``), gives
       ``skip_reason`` starting ``"reference"``; one whose values equal the
       model's current values is the reference, with no extra fit. If it came
       from the app (``source="caller_values"``) and the app's
       ``_warm_start_applied`` marker is set, the start is the app's values;
       otherwise the current values, as today.
    4. A fitted (or app-marked) model without a usable snapshot (missing, other
       data or configuration, edited values): copy fit for the reference; the
       start stays the current values, a requested warm start is skipped.
    5. Cold, ``warm_start=True``: copy fit, whose values become the start
       unless ``initial_values`` are given (they win; ``note="initial_values
       given"``, and the copy fit is then for the reference only).
    6. Cold, ``warm_start=False``: copy fit before sampling when
       ``fit_check != "off"``, no start values.

    Given ``initial_values`` (also partial: the sampler fills the missing
    names as today) are always returned in ``init_values``.

    Start-value preview and the handoff to the caller. The start the sampler
    will receive from information known here (``initial_values`` over the
    model's current values, which are the implicit start; not a start still to
    come from a copy fit) is checked against the traced support, and a
    conflict is appended to ``init.note`` as "planned start values outside the
    sampler's support: ...". That is a preview, not an outcome: the sampler's
    sanitizer only clamps to the effective parameter bounds, so it does not
    repair a start that a narrower custom prior excludes, and a closed edge of
    a distribution's support need not be a usable unconstrained initialisation
    (NumPyro may fall back to its own). The caller owns the outcome and records
    it with
    ``dataclasses.replace(plan.init, ...)``: after a copy fit, ``attempted``
    is ``True`` and ``applied`` is ``True`` only if its values were handed to
    the sampler, with ``SamplerSupport.outside(copy_values)`` (from
    ``sampler_support``) deciding whether they were usable; after sampling, a
    clamp or NumPyro fallback it observed is added to ``note``, and ``applied``
    is ``False`` if the sampler did not start from the planned values.

    ``protocol`` is the one resolved forward context (``_fit_check_context``).
    ``units``: the source labels (x, y) of the ``RheoData`` the caller was
    given, together with the arrays the sampler sees (converted ones), ``None``
    for an unknown label. A snapshot made on other labels is not reused.
    """
    if fit_check not in ("warn", "raise", "off"):
        raise ValueError(
            f"fit_check must be 'warn', 'raise' or 'off', got {fit_check!r}"
        )
    checking = fit_check != "off"
    given = dict(initial_values) if initial_values else None
    asked = InitProvenance(requested=bool(warm_start))

    if not checking and not warm_start:
        return Plan(False, None, given, InitProvenance(), None)
    mode = _resolve_mode(test_mode, protocol)

    support = sampler_support(model, X, y, mode, protocol)
    if not support.free:
        return Plan(False, None, given, asked, "no free parameter")

    def current() -> dict[str, float]:
        values = {n: model.parameters.get_value(n) for n in model.parameters}
        return {n: float(v) for n, v in values.items() if v is not None}

    def provenance(*notes: str | None, planned: Mapping[str, float] | None = None):
        parts = [n for n in notes if n]
        bad = support.outside(planned) if planned else []
        if bad:
            parts.append(
                "planned start values outside the sampler's support: " + ", ".join(bad)
            )
        return InitProvenance(requested=bool(warm_start), note="; ".join(parts) or None)

    key = reference_key(
        X,
        y,
        _mode_text(mode) or None,
        protocol,
        getattr(model, "_bayes_likelihood_space", "linear"),
        model,
        units=units,
    )
    snap = getattr(model, "_fit_reference", None)
    app_marked = bool(getattr(model, "_warm_start_applied", False))
    skipped = "warm start skipped: " if warm_start else ""
    planned = {**current(), **(given or {})}

    if snap is not None and snap.key == key:
        why = _untrusted(snap)
        if why is not None:
            return Plan(False, None, given, provenance(), why if checking else None)
        if _same_values(snap, model):
            bad = support.outside(snap.values)
            if bad and checking:
                reason = "reference outside the sampler's support: " + ", ".join(bad)
                return Plan(False, None, given, provenance(), reason)
            if snap.source == "caller_values" and app_marked:
                start = {**snap.values, **(given or {})}
                note = skipped and f"{skipped}start values were written onto the model"
                return Plan(
                    False,
                    snap if checking else None,
                    start,
                    provenance(note or None, planned=start),
                    None,
                )
            note = skipped and f"{skipped}model is already fitted"
            return Plan(
                False,
                snap if checking else None,
                given,
                provenance(note or None, planned=planned),
                None,
            )

    if getattr(model, "fitted_", False) or app_marked:
        what = (
            "start values were written onto the model"
            if app_marked
            else "model is already fitted"
        )
        note = skipped and f"{skipped}{what}"
        return Plan(
            checking, None, given, provenance(note or None, planned=planned), None
        )

    if warm_start:
        note = "initial_values given" if given else None
        # Given values win over the copy's, so the copy then only serves the check.
        return Plan(
            checking or not given,
            None,
            given,
            provenance(note, planned=planned if given else None),
            None,
            copy_start=not given,
        )
    return Plan(checking, None, given, provenance(planned=planned), None)


def snapshot_after_fit(
    model,
    *,
    converged: bool | None,
    units: tuple[str | None, str | None] | None = None,
) -> FitReference:
    """Snapshot of ``model`` right after a successful ``fit()``.

    Keyed on the data and protocol the fit stored on the model (``X_data``,
    ``y_data``, ``_test_mode`` or the stored ``test_mode``) and protocol (the
    model's ``_fit_check_context`` of ``_last_fit_kwargs``, the same resolved
    context ``plan`` is called with) and the model's likelihood space. ``units`` are the source labels (x, y)
    of the ``RheoData`` passed to ``fit`` (see ``reference_key``). A parameter
    without a value is recorded
    as ``nan`` (the plan then reports the reference as not trusted).
    """
    stored = getattr(model, "_last_fit_kwargs", None) or {}
    mode = getattr(model, "_test_mode", None) or stored.get("test_mode")
    values = {}
    for name in model.parameters:
        v = model.parameters.get_value(name)
        values[name] = float("nan") if v is None else float(v)
    key = reference_key(
        model.X_data,
        model.y_data,
        _mode_text(mode) or None,
        model._fit_check_context(stored),
        getattr(model, "_bayes_likelihood_space", "linear"),
        model,
        units=units,
    )
    return FitReference(values=values, key=key, source="fitted", converged=converged)


# ---------------------------------------------------------------------------
# Wiring into ``BaseModel.fit_bayesian``
# ---------------------------------------------------------------------------

# Precision floor of the variance term (see ``precision_floor``). It is a
# pooled, RMS-level tolerance, not a per-point guarantee: in linear space the
# check is an absolute-SSE check dominated by the large points, exactly like
# the sampler's own linear likelihood, so a slow mode that is tiny next to an
# early large modulus can be missed; use ``likelihood_space="log"`` (positive
# data) for a relative / tail check. With a near-exact reference the exact F
# threshold (400 observations in the part, 2 free parameters) is about 0.022%
# of the data RMS, so misses well below that read ``ok``, and a uniform 0.03%
# offset can still be flagged. The value was kept after measurement: on the
# synthetic SAOS curves tried, the reference error crosses the floor near 0.1%
# relative noise (one of 50 seeds of one loss part still under it at 0.3%) and
# was never under it at 1%, 3% or 10% noise.
REFERENCE_FLOOR = 1e-3


class FitCheckWarning(RuntimeWarning):
    """A suspect fit check under ``fit_check="warn"``.

    A ``RuntimeWarning`` subclass, so existing filters and ``pytest.warns``
    keep matching. It is issued after the finished result is stored on the
    model (``_bayesian_result``, with ``fit_check`` set), so a caller that
    promotes it to an exception can still recover the result.
    """


class FitCheckError(RuntimeError):
    """A suspect fit check under ``fit_check="raise"``.

    Carries the verdict (``check``) and the finished result as plain data
    (``transport``, see ``BayesianResult.to_transport``) because the result
    itself holds the live sampler and cannot cross a process boundary.
    """

    def __init__(self, message: str, check: FitCheck, transport: dict):
        super().__init__(message)
        self.check = check
        self.transport = transport

    @property
    def result(self):
        """The sampled result, rebuilt from the transport payload (no sampler)."""
        from rheojax.core.bayesian_result import BayesianResult

        return BayesianResult.from_transport(self.transport)

    def __reduce__(self):
        args = (str(self), self.check, self.transport)
        notes = getattr(self, "__notes__", None)
        # Notes (``add_note``) live outside ``args``; carry them as state.
        return (FitCheckError, args, {"__notes__": list(notes)} if notes else None)


def suspect_message(check: FitCheck) -> str:
    """Warning / error text for a suspect verdict."""
    parts = ", ".join(
        f"{p}: samples {check.sample_error[p]:.3g} vs reference "
        f"{check.reference_error[p]:.3g}"
        for p in check.sample_error
    )
    return (
        f"fit check: {check.reason} (median RMS error per part, {parts}). "
        "The sampled curves are further from the data than a least-squares fit "
        "gets. Possible causes: sampling that missed the best fit (try "
        "warm_start=True or call fit() first) or strong priors that disagree "
        "with the data. The check measures in-sample curve fit only, not "
        "predictive adequacy, noise parameters or identification."
    )


def error_message(check: FitCheck) -> str:
    """Warning text for a check that failed internally (``check.error``)."""
    return (
        f"fit check could not run: {check.reason}. The result was not checked; "
        "this is a failure of the check, not a verdict on the fit."
    )


def precision_floor(y_jax, *, complex_data: bool, log_space: bool) -> dict[str, float]:
    """Per-part precision floor, in RMS units of the part, for ``evaluate``.

    The floor of a part is the RMS of ``REFERENCE_FLOOR * |y_i|`` over its
    points (``floor_sse = sum_i (REFERENCE_FLOOR * |y_i|)**2``; the absolute
    ``REFERENCE_FLOOR`` in log space). It stands in for the reference error in
    the variance term only, so noise-free data do not make every draw look bad
    while misses above that RMS-level tolerance are still caught (a miss
    confined to the small points of a wide-range linear part is not, see
    ``REFERENCE_FLOOR``). Being pooled, it is an
    RMS-level tolerance dominated by the large points, not a 0.1% bound at
    every point (see ``REFERENCE_FLOOR``). An all-zero part gets
    ``1e-12 * max|y|`` over all parts, and never zero (the caller reports
    all-zero data as ``not_checked``).
    """
    y = np.asarray(y_jax, dtype=np.float64)
    if log_space:
        return {"log": REFERENCE_FLOOR}
    if complex_data:
        half = y.shape[0] // 2
        data = {"real": y[:half], "imag": y[half:]}
    else:
        data = {"real": y}
    tiny = max(
        1e-12 * float(np.max(np.abs(y))) if y.size else 0.0, np.finfo(float).tiny
    )
    return {
        part: float(max(REFERENCE_FLOOR * np.sqrt(np.mean(obs**2)), tiny))
        for part, obs in data.items()
    }


def validate_options(fit_check, warm_start) -> None:
    """Reject bad ``fit_check`` / ``warm_start`` values (``ValueError``).

    Called first by ``fit_bayesian`` and by every override that changes
    protocol state before delegating, so a rejected call leaves no trace.
    """
    if fit_check not in ("warn", "raise", "off"):
        raise ValueError(
            f"fit_check must be 'warn', 'raise' or 'off', got {fit_check!r}"
        )
    if not isinstance(warm_start, (bool, np.bool_)):
        raise ValueError(f"warm_start must be a bool, got {warm_start!r}")


def validate_call(model, *args, **kwargs) -> None:
    """``validate_options`` on the options of a ``fit_bayesian`` call.

    Binds the call (positional and keyword) to ``BaseModel.fit_bayesian``, so
    overrides can reject a bad option before they change any protocol state.
    A call that does not bind raises its ``TypeError`` here, before an override
    can change any protocol state.
    """
    import inspect

    from rheojax.core.base import BaseModel

    bound = inspect.signature(BaseModel.fit_bayesian).bind_partial(
        model, *args, **kwargs
    )  # a TypeError here is the call's own, raised before any state changes
    validate_options(
        bound.arguments.get("fit_check", "off"),
        bound.arguments.get("warm_start", False),
    )


@dataclass(frozen=True)
class Prepared:
    """Outcome of the pre-sampling stage of ``fit_bayesian``.

    ``initial_values``: what to hand the sampler (the caller's, or the copy
    fit's when the warm start applies). ``reference``/``source``: parameter
    values to score against, or ``None``. ``skip_reason``: the ``not_checked``
    reason, when there is no verdict to compute.
    """

    initial_values: dict[str, float] | None
    reference: dict[str, float] | None
    source: Literal["fitted", "caller_values", "copy_fit"] | None
    n_latent: int
    skip_reason: str | None
    init: InitProvenance
    warnings: tuple[str, ...] = ()  # to emit once the result is published
    start_handed: bool = False  # the copy fit's values went to the sampler
    error: bool = False  # skip_reason is an unexpected failure, not an abstention


def _join(*notes: str | None) -> str | None:
    return "; ".join(n for n in notes if n) or None


def prepare(
    model,
    *,
    X,
    y,
    test_mode,
    protocol_kwargs: dict,
    likelihood_space: str,
    units,
    initial_values,
    warm_start: bool,
    fit_check: str,
    sampler_options: dict | None = None,
) -> Prepared:
    """Plan the reference and start values, and fit the copy if one is needed.

    Planning, tracing and the copy fit run on clones, so the caller's model
    (parameters, ``fitted_``, closure cache, fit state) is not touched. Never
    raises: a failure becomes ``skip_reason`` (and, when a warm start was
    asked for, a warning and a cold start).
    """
    given = dict(initial_values) if initial_values else None
    if fit_check == "off" and not warm_start:
        return Prepared(given, None, None, 0, None, InitProvenance())
    # Whether the copy's values could become the start, decided before any
    # setup runs (the plan's cold warm-start row): a failure then drops it.
    eligible = bool(
        warm_start
        and not given
        and not getattr(model, "fitted_", False)
        and not getattr(model, "_warm_start_applied", False)
        and not all(p.fixed for p in model.parameters.values())
    )
    guard = None  # kept as the check reason if a later setup step raises
    try:
        guard = _guard(model, X, y, test_mode, fit_check, sampler_options or {})
        if guard and not warm_start:
            return Prepared(given, None, None, 0, guard, InitProvenance())
        # A guarded check cannot run: plan any start with checking off, so no
        # reference-only copy is fitted for it, and keep the guard as the reason.
        prep = _prepare(
            model,
            X=X,
            y=y,
            test_mode=test_mode,
            protocol_kwargs=protocol_kwargs,
            likelihood_space=likelihood_space,
            units=units,
            given=given,
            warm_start=warm_start,
            fit_check="off" if guard else fit_check,
        )
        if guard:
            prep = dataclasses.replace(
                prep, skip_reason=guard, reference=None, source=None
            )
        return prep
    except Exception as exc:
        logger.warning(
            "Fit check setup failed",
            model=type(model).__name__,
            error=str(exc),
            exc_info=True,
        )
        failure = f"fit check setup failed: {type(exc).__name__}: {exc}"
        reason = guard or failure
        if eligible:
            note, message = _warm_start_skipped(True, failure)
        else:  # a preserved start is untouched; only the check is unavailable
            note = None
            if warm_start:
                note = "warm start skipped: " + (
                    "no free parameter"
                    if all(p.fixed for p in model.parameters.values())
                    else "start values are kept"
                )
            message = ()
        init = InitProvenance(requested=warm_start, attempted=eligible, note=note)
        return Prepared(
            given, None, None, 0, reason, init, message, error=guard is None
        )


def _guard(model, X, y, test_mode, fit_check: str, sampler_options: dict) -> str | None:
    """Reason the check cannot run whatever the sampler does, or ``None``."""
    if fit_check == "off":
        return None
    if not np.any(np.asarray(y) != 0):
        return "data are identically zero"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, _, mode = model._resolve_test_mode(X, test_mode)
    return model._fit_check_unavailable(X, mode, sampler_options)


def _warm_start_skipped(
    warm_start: bool, reason: str
) -> tuple[str | None, tuple[str, ...]]:
    """Provenance note and deferred warning for a dropped warm start."""
    if not warm_start:
        return None, ()
    message = (
        f"warm start skipped ({reason}); sampling starts from the model's "
        "default start values"
    )
    return f"warm start not applied: {reason}", (message,)


def _prepare(
    model,
    *,
    X,
    y,
    test_mode,
    protocol_kwargs,
    likelihood_space,
    units,
    given,
    warm_start,
    fit_check,
) -> Prepared:
    if likelihood_space not in ("linear", "log"):
        # fit_bayesian rejects it with its own message right after this.
        return Prepared(
            given, None, None, 0, "unsupported likelihood space", InitProvenance()
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the sampler call warns for real
        _, _, mode = model._resolve_test_mode(X, test_mode)

    probe = model._fit_check_clone()
    probe._fit_reference = getattr(model, "_fit_reference", None)
    probe._test_mode = mode
    probe._bayes_likelihood_space = likelihood_space
    ctx = probe._fit_check_context(protocol_kwargs)
    p = plan(
        probe,
        X=X,
        y=y,
        test_mode=mode,
        protocol=ctx,
        initial_values=given,
        warm_start=warm_start,
        fit_check=fit_check,
        units=units,
    )
    if p.skip_reason:
        return Prepared(given, None, None, 0, p.skip_reason, p.init)
    support = sampler_support(probe, X, y, mode, ctx)
    n_latent = len(support.free)
    if p.use_snapshot is not None:
        snap = p.use_snapshot
        return Prepared(given, dict(snap.values), snap.source, n_latent, None, p.init)
    if not p.copy_fit_needed:
        return Prepared(given, None, None, n_latent, None, p.init)

    want_start = p.copy_start  # the copy's values would be the start
    values: dict[str, float] | None = None
    reason: str | None = None
    clone = None
    try:
        clone = model._fit_check_clone()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the caller did not ask for this fit
            fit_kwargs = {**ctx, **clone._fit_check_reference_fit_kwargs()}
            fit_kwargs["test_mode"] = getattr(mode, "value", mode)
            clone.fit(X, y, **fit_kwargs)
    except Exception as exc:
        logger.warning(
            "Fit check reference fit failed",
            model=type(model).__name__,
            error=str(exc),
            exc_info=True,
        )
        reason = f"reference fit failed: {type(exc).__name__}: {exc}"
    if reason is None:
        names = list(model.parameters)
        raw = {n: clone.parameters.get_value(n) for n in clone.parameters}
        snap = getattr(clone, "_fit_reference", None)
        converged = snap.converged if snap is not None else clone._fit_success
        if list(raw) != names:
            reason = "reference fit changed the parameter set"
        elif any(v is None or not np.isfinite(v) for v in raw.values()):
            reason = "reference fit result is not finite"
        elif converged is False:
            reason = "reference fit did not converge"
        else:
            values = {n: float(v) for n, v in raw.items()}
            bad = support.outside(values)
            if bad:
                reason = "reference outside the sampler's support: " + ", ".join(bad)
    if reason is not None:
        init, message = p.init, ()
        if want_start:  # a reference-only copy failing drops no start
            note, message = _warm_start_skipped(True, reason)
            init = dataclasses.replace(
                p.init, attempted=True, applied=False, note=_join(p.init.note, note)
            )
        return Prepared(given, None, None, n_latent, reason, init, message)
    init = p.init
    start = given
    if want_start:
        start = dict(values)
        # The sampler moves a start off a closed bound before it uses it.
        clamped = []
        for name in support.free:
            lo, hi = model._compute_safe_interval(*support.bounds[name])
            moved = min(max(values[name], lo), hi)
            if moved != values[name]:
                clamped.append(f"{name}={values[name]!r} -> {moved!r}")
        note = None
        if clamped:
            note = "start values clamped to the sampler's safe interval: " + ", ".join(
                clamped
            )
        init = dataclasses.replace(
            p.init, attempted=True, applied=not clamped, note=_join(p.init.note, note)
        )
    return Prepared(start, values, "copy_fit", n_latent, None, init, (), want_start)


def check_posterior(
    model, result, prep: Prepared, *, X, y, test_mode, init: InitProvenance
) -> FitCheck:
    """Score every posterior draw against the reference and apply the rule.

    The reference and the draws go through the same forward as the sampler:
    ``model_function`` with the call's protocol kwargs and likelihood space.
    May raise; ``finish_check`` turns that into ``not_checked``.
    """

    def unchecked(reason: str) -> FitCheck:
        return FitCheck(
            status="not_checked", reason=reason, reference_source=prep.source, init=init
        )

    if prep.reference is None:
        return unchecked("no reference values to score the draws against")
    data = model._prepare_jax_data(X, y)
    complex_data = data["is_complex"]
    log_space = getattr(model, "_bayes_likelihood_space", "linear") == "log"
    gate = data_gate(X, y, complex_data=complex_data, n_latent=prep.n_latent)
    if gate is not None:
        return unchecked(gate)
    finite_rows, distinct, uniform = _axis_counts(X, y)
    if not uniform:
        # Unequal repeats weight some abscissae more in the RMS errors; the
        # rule is calibrated for independent, equally weighted rows.
        return unchecked(
            "abscissae are repeated unequally (some more often than others); "
            "this can come from legitimate independent measurements, but the "
            "inputs do not establish that the rows are independent, so they "
            "are not scored"
        )

    names = list(model.parameters)
    protocol = dict(getattr(model, "_bayes_protocol_kwargs", None) or {})
    X_jax, y_jax = data["X_jax"], data["y_jax"]
    two_col = model_returns_2col(
        model,
        jax.ShapeDtypeStruct(X_jax.shape, jnp.float64),
        jax.ShapeDtypeStruct((len(names),), jnp.float64),
        test_mode,
        protocol,
    )
    loc_fn = make_loc_fn(
        model,
        X_jax,
        test_mode,
        protocol,
        is_complex_data=complex_data,
        returns_2col=two_col,
    )
    try:
        draws = full_draw_matrix(model, result.posterior_samples)
    except FitCheckUnavailable:
        sampler = getattr(result.mcmc, "sampler", None)
        if sampler is None:
            raise
        resolved = resolved_site_values(sampler.model, X_jax, names)
        draws = full_draw_matrix(model, result.posterior_samples, resolved)
    reference = np.array([prep.reference[n] for n in names], dtype=np.float64)

    kw = {"complex_data": complex_data, "log_space": log_space}
    ref_scores = score_draws(loc_fn, y_jax, reference[None, :], **kw)
    if ref_scores.nonfinite[0] or not np.all(np.isfinite(ref_scores.err)):
        return unchecked("the reference's prediction is not finite")
    ref_err = {
        p: float(e) for p, e in zip(ref_scores.parts, ref_scores.err[0], strict=True)
    }
    scores = score_draws(loc_fn, y_jax, draws, **kw)
    # Rows repeating an abscissa add no residual degrees of freedom: counting
    # them would tighten the cutoff on repeated information (exact duplicates
    # leave both RMS errors unchanged; uneven repeats abstained above). Data
    # without repeats count as before.
    repeated = (finite_rows - distinct) * (2 if complex_data else 1)
    check = evaluate(
        scores,
        ref_err,
        n_values=int(y_jax.shape[0]) - repeated,
        n_latent=prep.n_latent,
        n_chains=result.num_chains,
        precision_floor=precision_floor(y_jax, **kw),
    )
    return dataclasses.replace(check, reference_source=prep.source, init=init)


def finish_check(
    model, result, prep: Prepared, *, fit_check: str, X, y, test_mode
) -> FitCheck:
    """The verdict for a finished sampler run; never raises."""
    init = prep.init
    if prep.start_handed and getattr(model, "_nuts_init_strategy", None) == (
        "uniform_fallback"
    ):
        init = dataclasses.replace(
            init,
            applied=False,
            note=_join(init.note, "sampler fell back to uniform initialisation"),
        )
    if fit_check == "off":
        return FitCheck(status="off", init=init)
    if prep.skip_reason:
        check = FitCheck(
            status="not_checked",
            reason=prep.skip_reason,
            init=init,
            error=prep.error,
        )
    else:
        try:
            check = check_posterior(
                model, result, prep, X=X, y=y, test_mode=test_mode, init=init
            )
        except Exception as exc:
            logger.warning(
                "Fit check failed", model=type(model).__name__, exc_info=True
            )
            check = FitCheck(
                status="not_checked",
                reason=f"fit check failed: {type(exc).__name__}: {exc}",
                reference_source=prep.source,
                init=init,
                error=True,
            )
    logger.info(
        "Fit check",
        model=type(model).__name__,
        status=check.status,
        reason=check.reason,
        bad_fraction=check.bad_fraction,
    )
    return check
