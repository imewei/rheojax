"""Base class for FIKH (Fractional IKH) models.

This module provides the FIKHBase class that encapsulates shared functionality
for both FIKH (single-mode) and FMLIKH (multi-layer) fractional thixotropic
elasto-viscoplastic models.

Key features:
- Caputo fractional derivative for structure evolution (power-law memory)
- Full thermokinematic coupling (Arrhenius viscosity, thermal yield stress)
- Support for 6 protocols: flow_curve, startup, relaxation, creep, oscillation, LAOS

Inheritance:
    BaseModel + FractionalModelMixin → FIKHBase → FIKH, FMLIKH
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from rheojax.core.base import BaseModel
from rheojax.core.jax_config import safe_import_jax
from rheojax.core.test_modes import TestMode
from rheojax.logging import get_logger
from rheojax.models.fractional.fractional_mixin import (
    FRACTIONAL_ORDER_BOUNDS,
    FractionalModelMixin,
)

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

jax, jnp = safe_import_jax()

logger = get_logger(__name__)

# diffrax.diffeqsolve max_steps ceiling for this model's ODE integration.
_MAX_STEPS = 10_000_000


class FIKHBase(BaseModel, FractionalModelMixin):
    """Base class for Fractional Isotropic-Kinematic Hardening models.

    FIKH models combine:
    1. Maxwell viscoelastic element (stress relaxation)
    2. Armstrong-Frederick kinematic hardening (backstress evolution)
    3. Fractional thixotropy (Caputo derivative for structure evolution)
    4. Optional thermokinematic coupling (Arrhenius + heat generation)

    State Evolution:
        - Stress: dσ/dt = G(γ̇ - γ̇ᵖ) - σ/τ
        - Backstress: dα = C·dγᵖ - γ_dyn·|α|^(m-1)·α·|dγᵖ|
        - Structure: D^α λ = (1-λ)/τ_thix - Γ·λ·|γ̇ᵖ|
        - Temperature: ρc_p·dT/dt = χ·σ·γ̇ᵖ - h·(T-T_env)

    Supported Protocols:
        - FLOW_CURVE: Steady-state stress vs shear rate
        - STARTUP: Constant rate startup (stress overshoot)
        - RELAXATION: Stress relaxation at fixed strain
        - CREEP: Constant stress creep (delayed yielding)
        - OSCILLATION: SAOS (G', G'')
        - LAOS: Large amplitude oscillatory shear

    Attributes:
        include_thermal: Whether thermal coupling is enabled.
        alpha_structure: Fractional order for structure evolution.
        n_history: Number of history points for Caputo derivative.
    """

    # Protocols supported by FIKH models
    # Note: LAOS uses return mapping (like startup) via _validate_test_mode
    SUPPORTED_PROTOCOLS = [
        TestMode.FLOW_CURVE,
        TestMode.STARTUP,
        TestMode.RELAXATION,
        TestMode.CREEP,
        TestMode.OSCILLATION,
    ]

    def __init__(
        self,
        include_thermal: bool = True,
        include_isotropic_hardening: bool = False,
        alpha_structure: float = 0.5,
        n_history: int = 100,
        stable_dt: float = 0.01,
    ):
        """Initialize FIKHBase model.

        Args:
            include_thermal: Whether to include thermal coupling.
            include_isotropic_hardening: Whether to include isotropic hardening R.
            alpha_structure: Fractional order for structure evolution (0 < α < 1).
            n_history: Number of history points for Caputo derivative.
            stable_dt: Upper bound on the internal integration step used by the
                explicit return-mapping kernel for strain-driven protocols
                (startup / LAOS). When the user's data cadence exceeds
                ``stable_dt``, the base class densifies the time/strain grid to
                this step before invoking the scan kernel and subsamples the
                result back to the user's time points. This decouples numerical
                stability from data sampling — the kernel is stable when the
                per-step strain increment ``G·Δγ`` is small relative to the
                yield stress. Set to 0 to disable densification (legacy
                behavior). Default 0.02 s is safe for shear rates up to ~1 s⁻¹
                with typical thixotropic moduli; reduce for higher rates.
        """
        super().__init__()
        self.include_thermal = include_thermal
        self.include_isotropic_hardening = include_isotropic_hardening
        self.alpha_structure = alpha_structure
        self.n_history = n_history
        self.stable_dt = float(stable_dt)
        self._test_mode: str | None = None  # For Bayesian closure
        # Cached at fit time so NUTS uses the same densification as NLSQ
        self._n_sub_cached = None  # type: int | None  # noqa: E501

        # Setup parameters
        self._setup_base_parameters()
        if include_thermal:
            self._setup_thermal_parameters()
        if include_isotropic_hardening:
            self._setup_isotropic_hardening_parameters()

        logger.debug(
            "Initialized FIKHBase",
            include_thermal=include_thermal,
            include_isotropic_hardening=include_isotropic_hardening,
            alpha_structure=alpha_structure,
            n_history=n_history,
        )

    def _setup_base_parameters(self) -> None:
        """Setup base FIKH parameters (mechanical + fractional)."""
        # Elasticity
        self.parameters.add(
            "G",
            value=1e3,
            bounds=(1e-1, 1e9),
            units="Pa",
            description="Shear modulus",
        )
        self.parameters.add(
            "eta",
            value=1e6,
            bounds=(1e-3, 1e12),
            units="Pa s",
            description="Maxwell viscosity (relaxation time = eta/G)",
        )

        # Kinematic Hardening (Armstrong-Frederick)
        self.parameters.add(
            "C",
            value=5e2,
            bounds=(0.0, 1e9),
            units="Pa",
            description="Kinematic hardening modulus",
        )
        self.parameters.add(
            "gamma_dyn",
            value=1.0,
            bounds=(0.0, 1e4),
            units="-",
            description="Dynamic recovery parameter",
        )
        self.parameters.add(
            "m",
            value=1.0,
            bounds=(0.5, 3.0),
            units="-",
            description="AF recovery exponent",
        )

        # Yield Stress
        self.parameters.add(
            "sigma_y0",
            value=10.0,
            bounds=(0.0, 1e9),
            units="Pa",
            description="Minimal yield stress (destructured)",
        )
        self.parameters.add(
            "delta_sigma_y",
            value=50.0,
            bounds=(0.0, 1e9),
            units="Pa",
            description="Structural yield stress contribution",
        )

        # Thixotropy
        self.parameters.add(
            "tau_thix",
            value=1.0,
            bounds=(1e-6, 1e12),
            units="s",
            description=(
                "Thixotropic rebuilding time scale (relative to t_0 = 1 time "
                "unit; the zero-flow scale is tau_thix**(1/alpha))"
            ),
        )
        self.parameters.add(
            "Gamma",
            value=0.5,
            bounds=(0.0, 1e4),
            units="-",
            description="Structural breakdown coefficient (relative to t_0)",
        )

        # Fractional order
        self.parameters.add(
            "alpha_structure",
            value=self.alpha_structure,
            bounds=FRACTIONAL_ORDER_BOUNDS,
            units="-",
            description="Fractional order for structure evolution",
        )

        # Viscosity
        self.parameters.add(
            "eta_inf",
            value=0.1,
            bounds=(0.0, 1e9),
            units="Pa s",
            description="High-shear (solvent) viscosity",
        )
        self.parameters.add(
            "mu_p",
            value=1e-3,
            bounds=(1e-9, 1e3),
            units="Pa s",
            description="Plastic viscosity (Perzyna regularization)",
        )

    def _setup_thermal_parameters(self) -> None:
        """Setup thermal coupling parameters."""
        # Reference temperature
        self.parameters.add(
            "T_ref",
            value=298.15,
            bounds=(200.0, 500.0),
            units="K",
            description="Reference temperature",
        )

        # Activation energies
        self.parameters.add(
            "E_a",
            value=5e4,
            bounds=(0.0, 2e5),
            units="J/mol",
            description="Viscosity activation energy",
        )
        self.parameters.add(
            "E_y",
            value=3e4,
            bounds=(0.0, 2e5),
            units="J/mol",
            description="Yield stress activation energy",
        )

        # Structure-temperature coupling
        self.parameters.add(
            "m_y",
            value=1.0,
            bounds=(0.5, 2.0),
            units="-",
            description="Structure exponent for yield stress",
        )

        # Thermal properties
        self.parameters.add(
            "rho_cp",
            value=4e6,
            bounds=(1e5, 1e8),
            units="J/(m³·K)",
            description="Volumetric heat capacity",
        )
        self.parameters.add(
            "chi",
            value=0.9,
            bounds=(0.0, 1.0),
            units="-",
            description="Taylor-Quinney coefficient",
        )
        self.parameters.add(
            "h",
            value=100.0,
            bounds=(0.0, 1e6),
            units="W/(m²·K)",
            description="Heat transfer coefficient",
        )
        self.parameters.add(
            "T_env",
            value=298.15,
            bounds=(200.0, 500.0),
            units="K",
            description="Environmental temperature",
        )

    def _setup_isotropic_hardening_parameters(self) -> None:
        """Setup isotropic hardening parameters."""
        self.parameters.add(
            "Q_iso",
            value=0.0,
            bounds=(0.0, 1e9),
            units="Pa",
            description="Isotropic hardening saturation",
        )
        self.parameters.add(
            "b_iso",
            value=1.0,
            bounds=(0.0, 100.0),
            units="-",
            description="Isotropic hardening rate",
        )

    def _get_params_dict(self) -> dict[str, Any]:
        """Get current parameters as dictionary."""
        return dict(
            zip(
                self.parameters.keys(),
                self.parameters.get_values(),
                strict=False,
            )
        )

    # -------------------------------------------------------------------------
    # Return-mapping stabilization (startup / LAOS)
    # -------------------------------------------------------------------------

    def _compute_n_sub(self, times: jnp.ndarray) -> int:
        """Compute the static substep count for return-mapping stabilization.

        The explicit return-mapping kernel in ``_kernels.py`` is an incremental
        linearization: each step applies ``σ_trial = σ_n·exp(-dt/τ) + G·Δγ``
        followed by a radial return plus an Armstrong-Frederick back-stress
        update. The linearization is only accurate when the per-step elastic
        stress increment ``G·Δγ`` is small compared with the yield stress.
        For coarse user grids (e.g. PNAS startup data at dt ≈ 1.2 s with
        γ̇ = 1 s⁻¹ → Δγ = 1.2) the scheme produces spurious 2-step limit
        cycles. We stabilize it by substepping the integration at
        ``self.stable_dt`` regardless of data cadence.

        Called at fit time with concrete ``times`` so the result can be cached
        and reused as a static Python int during Bayesian tracing.

        Args:
            times: 1D array of user time points (concrete, not traced).

        Returns:
            Number of internal substeps per user interval (>= 1), or 0 when
            ``times`` is a tracer (count undeterminable under jit/vmap).
        """
        if self.stable_dt <= 0:
            return 1
        try:
            ts = np.asarray(times)
            if ts.shape[0] and ts[0] > 0:
                ts = np.concatenate([[0.0], ts])  # protocol starts at t = 0
            if ts.shape[0] < 2:
                return 1
            dt_data_max = float(np.max(np.diff(ts)))
        except (TypeError, ValueError):
            # Tracer or otherwise non-concrete: caller must fall back to the cache
            return 0
        if dt_data_max <= self.stable_dt:
            return 1
        # The 1e-9 relative tolerance keeps an exact multiple (dt = m * stable_dt)
        # at m substeps when round-off puts the ratio a few ulp above m, so the
        # substep count does not change with the time unit.
        ratio = dt_data_max / self.stable_dt
        return max(1, int(np.ceil(ratio * (1.0 - 1e-9))))

    def _prepare_jax_data(self, X_array, y_array):  # type: ignore[no-untyped-def]
        """Prime the substep cache from concrete X before NUTS traces the model.

        Under tracing ``_compute_n_sub`` cannot see the time grid, so
        ``fit_bayesian`` without a prior ``fit`` on the same grid would
        otherwise integrate on the raw (un-substepped) grid.
        """
        out = super()._prepare_jax_data(X_array, y_array)
        try:
            mode = self._validate_test_mode(self._test_mode)
        except ValueError:
            return out
        if mode == TestMode.STARTUP:
            X = np.asarray(X_array)
            times = X[0] if X.ndim == 2 and X.shape[0] == 2 else X
            self._prime_dense_cache(times)
        return out

    def _prime_dense_cache(self, times) -> None:  # type: ignore[no-untyped-def]
        """Cache substep count and late-start flag from concrete ``times``."""
        self._n_sub_cached = self._compute_n_sub(times)
        self._late_cached = self._is_late_start(times)

    def _is_late_start(self, times) -> bool:  # type: ignore[no-untyped-def]
        """True when the protocol grid starts after t = 0 (t[0] > 0).

        Traced ``times`` fall back to the flag cached at fit time.
        """
        try:
            return bool(times[0] > 0)
        except jax.errors.ConcretizationTypeError:
            return bool(getattr(self, "_late_cached", False))

    def _resample_dense(self, dense, n_sub: int, times):  # type: ignore[no-untyped-def]
        """Map scan output on the densified grid back to the user's points."""
        if n_sub <= 1:
            return dense
        out = dense[::n_sub]
        # a late-start grid was extended with the t = 0 origin (see densify)
        return out[1:] if self._is_late_start(times) else out

    def _densify_grid_for_return_mapping(
        self,
        times: jnp.ndarray,
        strains: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray, int]:
        """Densify (times, strains) onto a stable-dt grid for the scan kernel.

        Uses ``self._n_sub_cached`` when set (populated at fit time) so NUTS
        tracing reuses the same integration grid as NLSQ. Otherwise computes a
        fresh count from ``times``.

        The dense grid is built **interval-by-interval** so that the user's
        original time points appear exactly in ``t_dense``. This matters when
        the user's grid is not perfectly uniform (as is the case with PNAS
        LAOS data, where dt varies by ~2% between adjacent samples): a single
        ``jnp.linspace(t[0], t[-1], n_dense)`` would place subsampled points
        at times slightly offset from the user's, which at oscillatory rates
        translates into a systematic time shift in the predicted stress and
        destroys the NLSQ objective landscape.

        Args:
            times: User-supplied time array (length N, may be non-uniform).
            strains: User-supplied strain array (length N).

        Returns:
            Tuple ``(t_dense, strain_dense, n_sub)``. When ``n_sub == 1`` the
            input arrays are returned unchanged. Otherwise ``t_dense`` has
            length ``(N - 1) * n_sub + 1``; for each user interval
            ``[times[i], times[i+1]]`` we insert ``n_sub`` equally-spaced
            points starting at ``times[i]`` (the last point ``times[-1]`` is
            appended). The caller should resample the kernel output by
            ``stress[::n_sub]`` — because the construction guarantees
            ``t_dense[i*n_sub] == times[i]``, this subsampling recovers values
            exactly at the user's time points regardless of grid uniformity.
        """
        cached = getattr(self, "_n_sub_cached", None)
        cached = int(cached) if cached is not None and cached >= 1 else 1
        # Concrete times: never go coarser than this grid needs (a cache from
        # an earlier, coarser/finer fit grid must not under-resolve it).
        # Traced times (jit/vmap): the cache is the only information we have.
        n_sub = max(cached, self._compute_n_sub(times))

        if n_sub <= 1:
            return times, strains, 1

        # Protocol starts at t = 0: extend a late grid (t[0] > 0) with the origin
        # so the 0 -> t[0] ramp is substepped too; _resample_dense drops it.
        if self._is_late_start(times):
            times = jnp.concatenate([jnp.zeros(1, times.dtype), times])
            strains = jnp.concatenate([jnp.zeros(1, strains.dtype), strains])

        # Interval-by-interval dense grid: for each [t[i], t[i+1]] emit
        # n_sub equally-spaced points starting at t[i] (exclusive upper end),
        # then append t[-1]. Guarantees t_dense[i*n_sub] == times[i].
        # fractional offsets within each interval: [0, 1/n_sub, ..., (n_sub-1)/n_sub]
        offsets = jnp.arange(n_sub, dtype=times.dtype) / n_sub  # (n_sub,)
        # interval widths (length N-1) and left-endpoints (length N-1)
        widths = jnp.diff(times)  # (N-1,)
        starts = times[:-1]  # (N-1,)
        # Outer product broadcast: (N-1, 1) + (N-1, 1) * (1, n_sub) -> (N-1, n_sub)
        grid = starts[:, None] + widths[:, None] * offsets[None, :]
        # Flatten to (N-1)*n_sub points, then append the final user point
        t_dense = jnp.concatenate([grid.reshape(-1), times[-1:]])

        # Strain densified by linear interpolation. For startup (linear ramp)
        # this is exact; for LAOS (sinusoidal) it introduces a small kink
        # error that is bounded by the local curvature × (dt_sub)² and is
        # negligible at practical substep sizes.
        strain_dense = jnp.interp(t_dense, times, strains)
        return t_dense, strain_dense, n_sub

    def _extract_time_strain(
        self, X: ArrayLike, **kwargs
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Extract time and strain arrays from input.

        Args:
            X: Input data - can be:
                - RheoData object with .time and .strain attributes
                - (2, N) array of [time, strain]
                - Time array with strain in kwargs

        Returns:
            Tuple of (times, strains) as JAX arrays.

        Raises:
            ValueError: If strain data cannot be extracted.
        """
        # Check for RheoData
        if hasattr(X, "time") and hasattr(X, "strain"):
            return jnp.asarray(X.time), jnp.asarray(X.strain)

        X_arr = jnp.asarray(X)

        # (2, N) array
        if X_arr.ndim == 2 and X_arr.shape[0] == 2:
            return X_arr[0], X_arr[1]

        # Time array with strain in kwargs
        if "strain" in kwargs:
            return X_arr, jnp.asarray(kwargs["strain"])

        raise ValueError(
            "FIKH models require both time and strain history. "
            "Pass RheoData, X of shape (2, N), or X=time with strain kwarg."
        )

    def _get_initial_state(
        self,
        mode: str,
        params: dict[str, Any],
        T_init: float | None = None,
        sigma_0: float | None = None,
        lambda_0: float = 1.0,
    ) -> jnp.ndarray:
        """Get initial state vector for ODE integration.

        Always returns 5-component state: [primary, alpha, T, gamma_p, lambda].
        When isothermal, T slot = T_ref.

        Args:
            mode: Protocol mode.
            params: Parameter dictionary.
            T_init: Initial temperature (if thermal enabled).
            sigma_0: Initial stress (for relaxation).
            lambda_0: Initial structure parameter.

        Returns:
            Initial state array (always 5 components).
        """
        T_ref = params.get("T_ref", 298.15)
        T_0 = T_init if T_init is not None else T_ref

        # Always 5-component state: [primary, alpha, T, gamma_p, lambda]
        if mode == "relaxation" and sigma_0 is not None:
            return jnp.array([sigma_0, 0.0, T_0, 0.0, lambda_0])
        elif mode == "creep":
            return jnp.array([0.0, 0.0, T_0, 0.0, lambda_0])
        else:
            return jnp.array([0.0, 0.0, T_0, 0.0, lambda_0])

    def _simulate_transient(
        self,
        t: jnp.ndarray,
        params: dict[str, Any],
        mode: str,
        gamma_dot: float | None = None,
        sigma_applied: float | None = None,
        sigma_0: float | None = None,
        T_init: float | None = None,
    ) -> jnp.ndarray:
        """Simulate transient response using Diffrax ODE integration.

        Args:
            t: Time array.
            params: Parameter dictionary.
            mode: Protocol mode ('startup', 'relaxation', 'creep').
            gamma_dot: Applied shear rate (for startup).
            sigma_applied: Applied stress (for creep).
            sigma_0: Initial stress (for relaxation).
            T_init: Initial temperature.

        Returns:
            Primary output array (stress for startup/relaxation, strain for creep).
        """
        import diffrax

        from rheojax.models.fikh._kernels import (
            _make_fikh_creep_ode_rhs,
            _make_fikh_maxwell_ode_rhs,
        )

        # Build args
        args = dict(params)

        # Select ODE function (factory creates checkpointed RHS)
        if mode == "creep":
            ode_fn = _make_fikh_creep_ode_rhs(self.include_thermal)
            if sigma_applied is None:
                raise ValueError(
                    "creep requires an explicit `sigma_applied` (applied stress)."
                )
            args["sigma_applied"] = sigma_applied
            # Slot 0 holds the inelastic strain (starts at 0); the elastic
            # strain sigma_M(t)/G is added at the saved times below.
            y0 = self._get_initial_state(mode, params, T_init, lambda_0=1.0)
            y0 = y0.at[0].set(0.0)
        elif mode == "relaxation":
            ode_fn = _make_fikh_maxwell_ode_rhs(self.include_thermal)
            args["gamma_dot"] = 0.0
            if sigma_0 is None:
                raise ValueError(
                    "relaxation requires an explicit `sigma_0` (initial stress)."
                )
            y0 = self._get_initial_state(
                mode, params, T_init, sigma_0=sigma_0, lambda_0=0.5
            )
        else:  # startup
            ode_fn = _make_fikh_maxwell_ode_rhs(self.include_thermal)
            args["gamma_dot"] = gamma_dot if gamma_dot is not None else 1.0
            y0 = self._get_initial_state(mode, params, T_init, lambda_0=1.0)

        # Diffrax setup
        term = diffrax.ODETerm(lambda ti, yi, args_i: ode_fn(ti, yi, args_i))
        solver = diffrax.Tsit5()
        stepsize_controller = diffrax.PIDController(rtol=1e-5, atol=1e-7)

        # protocol starts at t = 0, not at the first sample
        t0 = jnp.where(t[0] > 0, 0.0, t[0])
        t1 = t[-1]
        dt0 = (t1 - t0) / max(len(t), 1000)
        # m > 1: cap the first trial step at the Perzyna time scale mu_p/G. A
        # coarser trial overflows the recovery term |alpha|^(m-1) alpha, and the
        # NaN error norm leaves Tsit5 stuck until max_steps (all-NaN output).
        # m <= 1 keeps the original step bit-for-bit.
        dt0 = jnp.where(
            args.get("m", 1.0) > 1.0,
            jnp.minimum(
                dt0,
                jnp.maximum(args.get("mu_p", 1e-3), 1e-12)
                / jnp.maximum(args.get("G", 1e3), 1e-12),
            ),
            dt0,
        )

        saveat = diffrax.SaveAt(ts=t)

        sol = diffrax.diffeqsolve(
            term,
            solver,
            t0,
            t1,
            dt0,
            y0,
            args=args,
            saveat=saveat,
            stepsize_controller=stepsize_controller,
            max_steps=_MAX_STEPS,
            throw=False,
        )

        # Extract primary variable
        result = sol.ys[:, 0]
        if mode == "creep":
            from rheojax.models.fikh._kernels import fikh_creep_branch

            include_thermal = self.include_thermal
            sigma_M = jax.vmap(
                lambda yi: fikh_creep_branch(yi, args, include_thermal)[0]
            )(sol.ys)
            result = result + sigma_M / jnp.maximum(params["G"], 1e-12)

        # Handle solver failures
        result = jnp.where(
            sol.result == diffrax.RESULTS.successful,
            result,
            jnp.nan * jnp.ones_like(result),
        )

        # Add viscous background for startup (F-010: use jnp.where for trace-safety)
        if mode == "startup":
            eta_inf = params.get("eta_inf", 0.0)
            result = result + jnp.where(eta_inf > 0, eta_inf * args["gamma_dot"], 0.0)

        return result

    def _validate_test_mode(self, test_mode: str | TestMode | None) -> TestMode:
        """Validate and convert test mode.

        Args:
            test_mode: Test mode string or enum.

        Returns:
            Validated TestMode enum.

        Raises:
            ValueError: If test mode is not supported.
        """
        if test_mode is None:
            _cached = getattr(self, "_test_mode", None)
            test_mode = _cached if _cached is not None else "startup"

        # Handle string conversion
        if isinstance(test_mode, str):
            mode_str = test_mode.lower()
            if mode_str == "laos":
                # LAOS uses return mapping (like startup), not oscillation
                # Map to STARTUP for routing purposes
                return TestMode.STARTUP
            elif mode_str == "saos":
                return TestMode.OSCILLATION
            elif mode_str in ("rotation", "steady_shear"):
                return TestMode.FLOW_CURVE
            test_mode = TestMode(mode_str)

        if test_mode not in self.SUPPORTED_PROTOCOLS:
            raise ValueError(
                f"Test mode {test_mode} not supported by FIKH. "
                f"Supported: {[p.value for p in self.SUPPORTED_PROTOCOLS]} + ['laos']"
            )

        return test_mode
