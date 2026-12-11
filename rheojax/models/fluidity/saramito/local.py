"""Local (0D) Fluidity-Saramito Elastoviscoplastic Model.

This module implements `FluiditySaramitoLocal`, a homogeneous model for
elastoviscoplastic materials with thixotropic fluidity evolution.

The model captures:
- Viscoelastic stress overshoot in startup
- Creep bifurcation at the yield stress
- Non-exponential stress relaxation
- Normal stress differences (N₁ from UCM)
- Nonlinear LAOS response

Coupling Modes
--------------
- "minimal": λ = 1/(G*f) only, τ_y = τ_y0 constant
- "full": λ = 1/(G*f) + τ_y(f) aging yield stress

Supported Protocols
-------------------
All six standard protocols: FLOW_CURVE, CREEP, RELAXATION, STARTUP,
OSCILLATION, LAOS.

References
----------
- Saramito, P. (2007). JNNFM 145, 1-14.
- Saramito, P. (2009). JNNFM 158, 154-161.
"""

from __future__ import annotations

import logging
from typing import Any, Literal, cast

import numpy as np

from rheojax.core.inventory import Protocol
from rheojax.core.jax_config import lazy_import, safe_import_jax

diffrax = lazy_import("diffrax")
from rheojax.core.registry import ModelRegistry
from rheojax.logging import log_fit
from rheojax.models.fluidity._kernels import _protocol_origin
from rheojax.models.fluidity.saramito._base import (
    FluiditySaramitoBase,
    waiting_fluidity,
)
from rheojax.models.fluidity.saramito._kernels import (
    saramito_flow_curve_steady,
    saramito_local_creep_ode_rhs,
    saramito_local_ode_rhs,
    saramito_local_relaxation_ode_rhs,
)

# Safe import ensures float64
jax, jnp = safe_import_jax()

logger = logging.getLogger(__name__)

# Sentinel for distinguishing "not provided" from None/0.0 (FS-004/FS-013)
_MISSING = object()

# diffrax.diffeqsolve max_steps ceiling shared by all protocols in this model.
_MAX_STEPS = 10_000_000

# kwargs to strip before forwarding to nlsq_optimize (FS-005).
# Start from the central set and add model-specific extras so the two
# never drift apart (see _RHEOJAX_RESERVED_KWARGS in optimization.py).
from rheojax.utils.optimization import _RHEOJAX_RESERVED_KWARGS, resolve_nlsq_method

_NLSQ_RESERVED = _RHEOJAX_RESERVED_KWARGS | {
    "use_log_residuals",
    "smart_init",
    "use_multi_start",
    "n_starts",
    "perturb_factor",
    "callback",
}

# ODE-based transient protocols pass method='scipy' to bypass NLSQ autodiff.
# Keep "method" out of the reserved set so it reaches nlsq_optimize.
_NLSQ_RESERVED_ODE = _NLSQ_RESERVED - {"method"}


@ModelRegistry.register(
    "fluidity_saramito_local",
    protocols=[
        Protocol.FLOW_CURVE,
        Protocol.CREEP,
        Protocol.RELAXATION,
        Protocol.STARTUP,
        Protocol.OSCILLATION,
        Protocol.LAOS,
    ],
)
class FluiditySaramitoLocal(FluiditySaramitoBase):
    r"""Local (0D) Fluidity-Saramito Model for elastoviscoplastic fluids.

    Implements a homogeneous Saramito EVP model where the material state
    is characterized by tensorial stress [τ_xx, τ_yy, τ_xy] and scalar
    fluidity f(t) that evolve via coupled ODEs.

    The constitutive equation (Saramito 2009):
    λ(∇̂τ) + α(τ)τ = 2η_p D

    where:

    - λ = 1/(G*f): Fluidity-dependent relaxation time
    - ∇̂τ: Upper-convected derivative
    - α = max(0, 1 - τ_y/\|τ\|): Von Mises plasticity
    - η_p = G*λ = 1/f: Polymeric viscosity

    Fluidity evolves via:
    df/dt = (f_age - f)/t_a + b\|γ̇\|^n(f_flow - f)

    Parameters
    ----------
    coupling : {"minimal", "full"}, default "minimal"
        Coupling mode for yield stress evolution:
        - "minimal": τ_y = τ_y0 (constant)
        - "full": τ_y(f) = τ_y0 + a_y/f^m (aging yield stress)

    Examples
    --------
    Basic flow curve fitting:

    >>> model = FluiditySaramitoLocal(coupling="minimal")
    >>> model.fit(gamma_dot, sigma, test_mode="flow_curve")
    >>> sigma_pred = model.predict(gamma_dot)

    Startup with stress overshoot:

    >>> model = FluiditySaramitoLocal()
    >>> model.fit(t, sigma, test_mode="startup", gamma_dot=1.0)
    >>> strain, stress, f = model.simulate_startup(t, gamma_dot=1.0)

    Bayesian inference:

    >>> result = model.fit_bayesian(gamma_dot, sigma, test_mode="flow_curve",
    ...                             num_warmup=1000, num_samples=2000)
    >>> intervals = model.get_credible_intervals(result.posterior_samples)
    """

    # Constructor settings the forward reads; they key the fit reference.
    _fit_check_settings = ("coupling",)

    flow_quantity = "stress"

    def __init__(
        self,
        coupling: Literal["minimal", "full"] = "minimal",
    ):
        """Initialize Local Fluidity-Saramito Model.

        Parameters
        ----------
        coupling : {"minimal", "full"}, default "minimal"
            Coupling mode for yield stress evolution
        """
        super().__init__(coupling=coupling)

    def _fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        **kwargs,
    ) -> FluiditySaramitoLocal:
        """Fit Saramito model to data.

        Parameters
        ----------
        X : np.ndarray
            Independent variable (time, frequency, or shear rate)
        y : np.ndarray
            Dependent variable (stress, modulus, or strain)
        **kwargs
            Optimizer options. Must include 'test_mode'.

        Returns
        -------
        self
            Fitted model instance
        """
        test_mode = kwargs.get("test_mode")
        if test_mode is None:
            if hasattr(self, "_test_mode") and self._test_mode is not None:
                test_mode = self._test_mode
            else:
                raise ValueError("test_mode must be specified for Saramito fitting")

        with log_fit(logger, model="FluiditySaramitoLocal", data_shape=X.shape) as ctx:
            self._test_mode = cast(str, test_mode)
            ctx["test_mode"] = test_mode
            ctx["coupling"] = self.coupling

            if test_mode in ["steady_shear", "rotation", "flow_curve"]:
                self._fit_flow_curve(X, y, **kwargs)
            elif test_mode == "startup":
                self._fit_transient(X, y, mode="startup", **kwargs)
            elif test_mode == "relaxation":
                self._fit_transient(X, y, mode="relaxation", **kwargs)
            elif test_mode == "creep":
                self._fit_transient(X, y, mode="creep", **kwargs)
            elif test_mode in ["oscillation", "saos"]:
                self._fit_oscillation(X, y, **kwargs)
            elif test_mode == "laos":
                self._fit_laos(X, y, **kwargs)
            else:
                raise ValueError(f"Unsupported test_mode: {test_mode}")

            ctx["R2"] = getattr(self, "_last_fit_r_squared", None)
            self.fitted_ = True

        return self

    # =========================================================================
    # Flow Curve (Steady State)
    # =========================================================================

    def _fit_flow_curve(
        self, gamma_dot: np.ndarray, stress: np.ndarray, **kwargs
    ) -> None:
        """Fit steady-state flow curve.

        At steady state, the model reduces to Herschel-Bulkley form
        with fluidity-dependent yield stress in full coupling mode.

        Parameters
        ----------
        gamma_dot : np.ndarray
            Shear rate array (1/s)
        stress : np.ndarray
            Shear stress array (Pa)
        **kwargs
            Optimizer options
        """
        from rheojax.utils.optimization import (
            create_least_squares_objective,
            nlsq_optimize,
        )

        gamma_dot_jax = jnp.asarray(gamma_dot, dtype=jnp.float64)
        stress_jax = jnp.asarray(stress, dtype=jnp.float64)

        # Smart initialization (FS-018: consistent pop)
        if kwargs.pop("smart_init", True):
            self.initialize_from_flow_curve(gamma_dot, stress)

        coupling = self.coupling

        def model_fn(x_data, params):
            p_map = dict(zip(self.parameters.keys(), params, strict=True))

            tau_y_coupling = (
                p_map.get("tau_y_coupling", 0.0) if coupling == "full" else 0.0
            )
            m_yield = p_map.get("m_yield", 1.0) if coupling == "full" else 1.0

            return saramito_flow_curve_steady(
                x_data,
                p_map["tau_y0"],
                p_map["K_HB"],
                p_map["n_HB"],
                p_map["f_age"],
                p_map["f_flow"],
                p_map["t_a"],
                p_map["b"],
                p_map["n_rej"],
                coupling,
                tau_y_coupling,
                m_yield,
                p_map.get("eta_s", 0.0),
            )

        use_log_residuals = kwargs.pop("use_log_residuals", True)
        objective = create_least_squares_objective(
            model_fn,
            gamma_dot_jax,
            stress_jax,
            use_log_residuals=use_log_residuals,
        )

        # FS-005: Strip protocol/meta kwargs before forwarding to nlsq_optimize
        nlsq_kwargs = {k: v for k, v in kwargs.items() if k not in _NLSQ_RESERVED}
        result = nlsq_optimize(objective, self.parameters, **nlsq_kwargs)
        self._last_fit_r_squared = result.r_squared
        if not result.success:
            logger.warning(f"Saramito flow curve fit warning: {result.message}")

    def _predict_flow_curve(self, gamma_dot: np.ndarray) -> np.ndarray:
        """Predict steady-state flow curve.

        Parameters
        ----------
        gamma_dot : np.ndarray
            Shear rate array (1/s)

        Returns
        -------
        np.ndarray
            Steady-state shear stress (Pa)
        """
        gamma_dot_jax = jnp.asarray(gamma_dot, dtype=jnp.float64)
        p = self.get_parameter_dict()

        tau_y_coupling = (
            p.get("tau_y_coupling", 0.0) if self.coupling == "full" else 0.0
        )
        m_yield = p.get("m_yield", 1.0) if self.coupling == "full" else 1.0

        result = saramito_flow_curve_steady(
            gamma_dot_jax,
            p["tau_y0"],
            p["K_HB"],
            p["n_HB"],
            p["f_age"],
            p["f_flow"],
            p["t_a"],
            p["b"],
            p["n_rej"],
            self.coupling,
            tau_y_coupling,
            m_yield,
            p.get("eta_s", 0.0),
        )
        return np.array(result)

    # =========================================================================
    # Transient Protocols (Startup, Relaxation, Creep)
    # =========================================================================

    def _fit_transient(self, t: np.ndarray, y: np.ndarray, mode: str, **kwargs) -> None:
        """Fit transient response.

        Parameters
        ----------
        t : np.ndarray
            Time array (s)
        y : np.ndarray
            Response data (stress for startup/relaxation, strain for creep)
        mode : str
            Protocol: 'startup', 'relaxation', or 'creep'
        **kwargs
            Protocol-specific inputs and optimizer options
        """
        from rheojax.utils.optimization import (
            create_least_squares_objective,
            nlsq_optimize,
        )

        t_jax = jnp.asarray(t, dtype=jnp.float64)
        # Preserve complex dtype for oscillation data (G* = G' + iG'')
        y_arr = np.asarray(y)
        if np.iscomplexobj(y_arr):
            y_jax = jnp.asarray(y_arr, dtype=jnp.complex128)
        else:
            y_jax = jnp.asarray(y_arr, dtype=jnp.float64)

        # Extract protocol-specific inputs (FS-018: consistent pop)
        gamma_dot = kwargs.pop("gamma_dot", None)
        sigma_applied = kwargs.pop("sigma_applied", None)
        sigma_0 = kwargs.pop("sigma_0", None)
        # gamma_0: preferred over sigma_0 for relaxation — keeps IC consistent as G varies
        # during NLSQ (sigma_init = params["G"] * gamma_0 instead of fixed sigma_0).
        gamma_0 = kwargs.pop("gamma_0", None)
        t_wait = kwargs.pop("t_wait", None)
        kwargs.pop("smart_init", None)  # FS-018: consistent across all _fit_* methods

        if mode == "startup" and gamma_dot is None:
            raise ValueError("startup mode requires gamma_dot in kwargs")
        if mode == "creep" and sigma_applied is None:
            raise ValueError("creep mode requires sigma_applied in kwargs")

        # Store for prediction
        self._gamma_dot_applied = gamma_dot
        self._sigma_applied = sigma_applied
        self._sigma_0 = sigma_0
        self._gamma_0 = gamma_0
        self._t_wait = t_wait

        def model_fn(x_data, params):
            p_map = dict(zip(self.parameters.keys(), params, strict=True))
            result = self._simulate_transient(
                x_data,
                p_map,
                mode,
                gamma_dot,
                sigma_applied,
                sigma_0,
                t_wait,
                gamma_0=gamma_0,
            )
            return result

        use_log_residuals = kwargs.pop("use_log_residuals", False)
        # See FluidityLocal._fit_transient: relative residuals blow up at
        # the zero starting points of creep / startup data, so use absolute
        # residuals here.
        objective = create_least_squares_objective(
            model_fn,
            t_jax,
            y_jax,
            normalize=False,
            use_log_residuals=use_log_residuals,
        )

        # FS-005: Use ODE-specific reserved set to let method='scipy' pass through.
        nlsq_kwargs = {k: v for k, v in kwargs.items() if k not in _NLSQ_RESERVED_ODE}
        nlsq_kwargs["method"] = resolve_nlsq_method(nlsq_kwargs, "scipy")
        result = nlsq_optimize(objective, self.parameters, **nlsq_kwargs)
        self._last_fit_r_squared = result.r_squared
        if self._last_fit_r_squared is None and result.x is not None:
            # Fallback: OptimizationResult.r_squared can return None for ODE paths
            # when the residual bookkeeping misses y_data.  Compute directly.
            try:
                resids = np.asarray(objective(result.x))
                y_arr = np.asarray(y_jax)
                ss_res = float(np.sum(resids**2))
                ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
                self._last_fit_r_squared = (
                    float(1 - ss_res / ss_tot) if ss_tot > 0 else None
                )
            except Exception as e:
                logger.debug(
                    "Fallback R² computation failed for Saramito transient fit: %s", e
                )
        if not result.success:
            logger.warning(f"Saramito transient fit warning: {result.message}")

    def _simulate_transient(
        self,
        t: jnp.ndarray,
        params: dict,
        mode: str,
        gamma_dot: float | None,
        sigma_applied: float | None,
        sigma_0: float | None,
        t_wait: float | None = None,
        gamma_0: float | None = None,
    ) -> jnp.ndarray:
        """Simulate transient response using Diffrax ODE integration.

        Parameters
        ----------
        t : jnp.ndarray
            Time array
        params : dict
            Parameter dictionary
        mode : str
            Protocol: 'startup', 'relaxation', or 'creep'
        gamma_dot : float, optional
            Applied shear rate (for startup)
        sigma_applied : float, optional
            Applied stress (for creep)
        sigma_0 : float, optional
            Initial stress (for relaxation). Ignored when ``gamma_0`` is set.
        t_wait : float or None, default None
            Rest time before the test (s); f_init = f_age + (f_flow - f_age)
            exp(-t_wait/t_a), so 0 is just-flowed. None: fully aged (f_age)
            for startup/creep, just-flowed (f_flow) for relaxation.
        gamma_0 : float, optional
            Step strain (for relaxation); initial stress is ``G * gamma_0``.
            Without either, the initial stress is ``tau_y0``.

        Returns
        -------
        jnp.ndarray
            Stress (startup/relaxation) or strain (creep)
        """
        # Build args for ODE RHS
        args = self._get_saramito_ode_args(params)

        # Initial fluidity based on waiting time
        f_age = params["f_age"]
        f_flow = params["f_flow"]
        t_a = params["t_a"]

        f_init = waiting_fluidity(f_age, f_flow, t_a, t_wait, f_age)

        # Mode-specific setup
        G = params["G"]
        if mode == "creep":
            # Creep: constant stress, track strain
            if sigma_applied is None:
                raise ValueError("creep mode requires sigma_applied")
            ode_fn = saramito_local_creep_ode_rhs
            sigma_val = sigma_applied
            args["sigma_applied"] = sigma_val
            # FS-006: Include initial elastic jump γ_e(0) = σ₀/G
            gamma_elastic = sigma_val / (G + 1e-20)
            # State: [γ, f]
            y0 = jnp.array([gamma_elastic, f_init])
        elif mode == "startup":
            # Startup: constant rate, track tensorial stress
            if gamma_dot is None:
                raise ValueError("startup mode requires gamma_dot")
            ode_fn = saramito_local_ode_rhs
            args["gamma_dot"] = gamma_dot
            # State: [τ_xx, τ_yy, τ_xy, f, γ]
            y0 = jnp.array([0.0, 0.0, 0.0, f_init, 0.0])
        else:  # relaxation
            # Relaxation: rate = 0, stress decays
            ode_fn = saramito_local_relaxation_ode_rhs
            # gamma_0 keeps sigma_init consistent with G during NLSQ optimization;
            # sigma_0 (fixed) is kept for backward compat but causes IC inconsistency
            # when G is a free parameter (tau_xx_init = sigma_0**2/G changes with G).
            if gamma_0 is not None:
                sigma_init = G * gamma_0  # Scales with current G → consistent IC
            elif sigma_0 is not None:
                sigma_init = sigma_0
            else:
                sigma_init = params["tau_y0"]
            # Start with elevated fluidity (just flowed) and initial stress
            f_init_relax = waiting_fluidity(f_age, f_flow, t_a, t_wait, f_flow)
            # FS-007: Initial normal stress from step strain: τ_xx(0) = σ₀²/G
            tau_xx_init = sigma_init**2 / (G + 1e-20)
            # State: [τ_xx, τ_yy, τ_xy, f]
            y0 = jnp.array([tau_xx_init, 0.0, sigma_init, f_init_relax])

        # Diffrax setup
        term = diffrax.ODETerm(
            jax.checkpoint(lambda ti, yi, args_i: ode_fn(cast(float, ti), yi, args_i))
        )
        solver = diffrax.Tsit5()
        stepsize_controller = diffrax.PIDController(rtol=1e-5, atol=1e-7)

        t0 = _protocol_origin(t)
        t1 = t[-1]
        dt0 = (t1 - t0) / max(len(t), 1000)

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
            throw=False,  # Return partial result on failure (for optimization)
        )

        # Extract primary variable
        if mode == "creep":
            # Return strain (index 0)
            result = sol.ys[:, 0]
        elif mode == "startup":
            # Return shear stress τ_xy (index 2)
            result = sol.ys[:, 2]
        else:  # relaxation
            # Return shear stress τ_xy (index 2)
            result = sol.ys[:, 2]

        # Handle solver failure by returning NaN (optimization will avoid this)
        result = jnp.where(sol.result == diffrax.RESULTS.successful, result, jnp.nan)

        return result

    def _resolve_relaxation_ic(
        self, sigma_0: float | None, gamma_0: float | None
    ) -> tuple[float | None, float | None]:
        """Resolve the relaxation initial condition ``(sigma_0, gamma_0)``.

        If either value is given explicitly, only the explicit pair is used
        and both cached values are ignored; otherwise the pair cached by
        ``fit`` / ``simulate_relaxation`` is used. When both are set,
        ``_simulate_transient`` uses ``G * gamma_0`` (it tracks G during
        fitting and sampling) and ignores ``sigma_0``.
        """
        if sigma_0 is not None or gamma_0 is not None:
            return sigma_0, gamma_0
        return getattr(self, "_sigma_0", None), getattr(self, "_gamma_0", None)

    def _predict_transient(
        self,
        t: np.ndarray,
        mode: str | None = None,
        sigma_0: float | None = None,
        gamma_dot: Any = _MISSING,
        sigma_applied: Any = _MISSING,
        gamma_0: float | None = None,
        t_wait: Any = _MISSING,
    ) -> np.ndarray:
        """Predict transient response.

        Protocol inputs (``gamma_dot`` for startup, ``sigma_applied`` for
        creep, ``sigma_0``/``gamma_0`` for relaxation) are read from keyword
        arguments when supplied so ``predict()`` works without a prior
        ``fit()``. Any argument left as ``_MISSING`` falls back to the
        instance attribute populated by ``_fit_*`` (legacy path); the
        relaxation pair follows :meth:`_resolve_relaxation_ic`.
        """
        t_jax = jnp.asarray(t, dtype=jnp.float64)
        p = self.get_parameter_dict()

        mode = mode if mode is not None else self._test_mode
        if mode is None:
            raise ValueError("Test mode not specified for prediction")

        if gamma_dot is _MISSING:
            gamma_dot = getattr(self, "_gamma_dot_applied", None)
        if sigma_applied is _MISSING:
            sigma_applied = getattr(self, "_sigma_applied", None)
        sigma_0, gamma_0 = self._resolve_relaxation_ic(sigma_0, gamma_0)
        if t_wait is _MISSING:
            t_wait = getattr(self, "_t_wait", None)

        result = self._simulate_transient(
            t_jax,
            p,
            mode,
            gamma_dot,
            sigma_applied,
            sigma_0,
            t_wait,
            gamma_0=gamma_0,
        )
        return np.array(result)

    def _solve_ode(
        self,
        ode_fn,
        y0: jnp.ndarray,
        t: jnp.ndarray,
        args: dict,
    ):
        """Shared diffrax ODE integration helper (FS-017).

        Parameters
        ----------
        ode_fn : callable
            ODE right-hand side function (t, y, args) -> dy/dt
        y0 : jnp.ndarray
            Initial condition
        t : jnp.ndarray
            Time array for saveat
        args : dict
            ODE args dictionary

        Returns
        -------
        diffrax.Solution
            Solver output
        """
        term = diffrax.ODETerm(
            jax.checkpoint(lambda ti, yi, args_i: ode_fn(cast(float, ti), yi, args_i))
        )
        solver = diffrax.Tsit5()
        stepsize_controller = diffrax.PIDController(rtol=1e-5, atol=1e-7)

        t0, t1 = _protocol_origin(t), t[-1]
        dt0 = (t1 - t0) / max(len(t), 1000)

        return diffrax.diffeqsolve(
            term,
            solver,
            t0,
            t1,
            dt0,
            y0,
            args=args,
            saveat=diffrax.SaveAt(ts=t),
            stepsize_controller=stepsize_controller,
            max_steps=_MAX_STEPS,
            throw=False,
        )

    def simulate_startup(
        self,
        t: np.ndarray,
        gamma_dot: float,
        t_wait: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Simulate startup response with full trajectory.

        Parameters
        ----------
        t : np.ndarray
            Time array (s)
        gamma_dot : float
            Applied shear rate (1/s)
        t_wait : float or None, default None
            Rest time before startup (s); 0 is just-flowed (f_flow).
            None: fully aged (f_age).

        Returns
        -------
        strain : np.ndarray
            Accumulated strain γ(t)
        stress : np.ndarray
            Shear stress τ_xy(t) (Pa)
        fluidity : np.ndarray
            Fluidity f(t) (1/(Pa·s))
        """
        t_jax = jnp.asarray(t, dtype=jnp.float64)
        p = self.get_parameter_dict()
        args = self._get_saramito_ode_args(p)
        args["gamma_dot"] = gamma_dot

        # Initial fluidity
        f_age = p["f_age"]
        f_flow = p["f_flow"]
        t_a = p["t_a"]

        f_init = waiting_fluidity(f_age, f_flow, t_a, t_wait, f_age)

        # State: [τ_xx, τ_yy, τ_xy, f, γ]
        y0 = jnp.array([0.0, 0.0, 0.0, f_init, 0.0])

        sol = self._solve_ode(saramito_local_ode_rhs, y0, t_jax, args)

        # Handle solver failure
        sol_ys = jnp.where(
            sol.result == diffrax.RESULTS.successful,
            sol.ys,
            jnp.nan * jnp.ones_like(sol.ys),
        )

        stress = np.array(sol_ys[:, 2])  # τ_xy
        fluidity = np.array(sol_ys[:, 3])  # f
        strain = np.array(sol_ys[:, 4])  # γ

        # Store trajectory
        self._trajectory = {
            "t": np.array(t),
            "tau_xx": np.array(sol_ys[:, 0]),
            "tau_yy": np.array(sol_ys[:, 1]),
            "tau_xy": stress,
            "fluidity": fluidity,
            "strain": strain,
        }

        return strain, stress, fluidity

    def simulate_creep(
        self,
        t: np.ndarray,
        sigma_applied: float,
        t_wait: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Simulate creep response.

        Parameters
        ----------
        t : np.ndarray
            Time array (s)
        sigma_applied : float
            Applied stress (Pa)
        t_wait : float or None, default None
            Rest time before creep (s); 0 is just-flowed (f_flow).
            None: fully aged (f_age).

        Returns
        -------
        strain : np.ndarray
            Accumulated strain γ(t)
        fluidity : np.ndarray
            Fluidity f(t) (1/(Pa·s))
        """
        t_jax = jnp.asarray(t, dtype=jnp.float64)
        p = self.get_parameter_dict()
        args = self._get_saramito_ode_args(p)
        args["sigma_applied"] = sigma_applied

        # Initial fluidity
        f_age = p["f_age"]
        f_flow = p["f_flow"]
        t_a = p["t_a"]
        G = p["G"]

        f_init = waiting_fluidity(f_age, f_flow, t_a, t_wait, f_age)

        # FS-006: Include initial elastic jump γ_e(0) = σ₀/G
        gamma_elastic = sigma_applied / (G + 1e-20)
        # State: [γ, f]
        y0 = jnp.array([gamma_elastic, f_init])

        sol = self._solve_ode(saramito_local_creep_ode_rhs, y0, t_jax, args)

        # Handle solver failure
        sol_ys = jnp.where(
            sol.result == diffrax.RESULTS.successful,
            sol.ys,
            jnp.nan * jnp.ones_like(sol.ys),
        )

        strain = np.array(sol_ys[:, 0])
        fluidity = np.array(sol_ys[:, 1])

        # Store trajectory
        self._trajectory = {
            "t": np.array(t),
            "strain": strain,
            "fluidity": fluidity,
        }

        return strain, fluidity

    def simulate_relaxation(
        self,
        t: np.ndarray,
        gamma_0: float | None = None,
        sigma_0: float | None = None,
        t_wait: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Simulate stress relaxation after a step strain.

        After an instantaneous step strain ``γ_0``, the stress jumps
        elastically to ``σ_0 = G·γ_0`` and then decays under zero
        applied rate. This is the analogue of :meth:`simulate_creep` /
        :meth:`simulate_startup` for the relaxation protocol — without
        it the only public path is :meth:`predict`, which silently
        falls back to ``sigma_init = tau_y0`` (the von Mises plasticity
        parameter is then exactly zero and stress never decays).

        Parameters
        ----------
        t : np.ndarray
            Time array (s).
        gamma_0 : float, optional
            Step strain amplitude. The initial stress is taken as
            ``G * gamma_0``. Takes precedence over ``sigma_0`` if both are
            given (same rule as ``fit`` and ``predict``).
        sigma_0 : float, optional
            Initial shear stress (Pa) immediately after the step.
        t_wait : float or None, default None
            Pre-relaxation aging time (s). Sets the initial fluidity
            via the same exponential schedule used by the other
            simulate_* helpers. None: just-flowed (f_flow).

        Returns
        -------
        stress : np.ndarray
            Shear stress τ_xy(t) (Pa).
        fluidity : np.ndarray
            Fluidity f(t) (1/(Pa·s)).
        """
        t_jax = jnp.asarray(t, dtype=jnp.float64)
        p = self.get_parameter_dict()
        args = self._get_saramito_ode_args(p)

        f_age = p["f_age"]
        f_flow = p["f_flow"]
        t_a = p["t_a"]
        G = p["G"]

        # Resolve initial stress: G*gamma_0 wins, else explicit sigma_0.
        if gamma_0 is not None:
            sigma_init = float(G) * float(gamma_0)
            sigma_0 = None
        elif sigma_0 is not None:
            sigma_init = float(sigma_0)
        else:
            raise ValueError("simulate_relaxation requires either sigma_0 or gamma_0")

        # Initial fluidity: just-flowed (f_flow) unless a waiting time is given.
        f_init = waiting_fluidity(f_age, f_flow, t_a, t_wait, f_flow)

        # FS-007: τ_xx(0) = σ₀² / G from the upper-convected step.
        tau_xx_init = sigma_init**2 / (G + 1e-20)
        # State: [τ_xx, τ_yy, τ_xy, f]
        y0 = jnp.array([tau_xx_init, 0.0, sigma_init, f_init])

        sol = self._solve_ode(saramito_local_relaxation_ode_rhs, y0, t_jax, args)

        sol_ys = jnp.where(
            sol.result == diffrax.RESULTS.successful,
            sol.ys,
            jnp.nan * jnp.ones_like(sol.ys),
        )

        stress = np.array(sol_ys[:, 2])  # τ_xy
        fluidity = np.array(sol_ys[:, 3])

        # Cache the IC so a downstream predict() reproduces this trace
        # (matching the FluidityLocal._fit_transient pattern).
        self._sigma_0 = sigma_0
        self._gamma_0 = gamma_0

        self._trajectory = {
            "t": np.array(t),
            "tau_xx": np.array(sol_ys[:, 0]),
            "tau_yy": np.array(sol_ys[:, 1]),
            "tau_xy": stress,
            "fluidity": fluidity,
        }

        return stress, fluidity

    # =========================================================================
    # Oscillatory Protocols (SAOS, LAOS)
    # =========================================================================

    def _fit_oscillation(self, X: np.ndarray, y: np.ndarray, **kwargs) -> None:
        """Fit SAOS data.

        Fits the phenomenological SAOS law (Maxwell at the aged fluidity,
        λ = 1/(G*f_age)); only G and f_age enter it. See _predict_saos_jit
        for why f_age from SAOS does not transfer to the transient law.

        Parameters
        ----------
        X : np.ndarray
            Frequency array (rad/s)
        y : np.ndarray
            Complex modulus [G', G''] or complex G*
        **kwargs
            Optimizer options
        """
        from rheojax.utils.optimization import (
            create_least_squares_objective,
            nlsq_optimize,
        )

        omega_jax = jnp.asarray(X, dtype=jnp.float64)

        # Handle G_star format
        G_star_np = np.asarray(y)
        if np.iscomplexobj(G_star_np):
            G_star_2d = np.column_stack([np.real(G_star_np), np.imag(G_star_np)])
        elif G_star_np.ndim == 2 and G_star_np.shape[1] == 2:
            G_star_2d = G_star_np
        else:
            raise ValueError(f"G_star must be complex or (M, 2), got {G_star_np.shape}")

        G_star_jax = jnp.asarray(G_star_2d, dtype=jnp.float64)

        def model_fn(x_data, params):
            p_map = dict(zip(self.parameters.keys(), params, strict=True))
            return self._predict_saos_jit(
                x_data,
                p_map["G"],
                p_map["f_age"],
            )

        objective = create_least_squares_objective(
            model_fn,
            omega_jax,
            G_star_jax,
            normalize=True,
        )

        # FS-005: Strip protocol/meta kwargs before forwarding to nlsq_optimize
        nlsq_kwargs = {k: v for k, v in kwargs.items() if k not in _NLSQ_RESERVED}
        result = nlsq_optimize(objective, self.parameters, **nlsq_kwargs)
        self._last_fit_r_squared = result.r_squared
        if not result.success:
            logger.warning(f"Saramito SAOS fit warning: {result.message}")

    @staticmethod
    @jax.jit
    def _predict_saos_jit(
        omega: jnp.ndarray,
        G: float,
        f_eq: float,
    ) -> jnp.ndarray:
        """Phenomenological SAOS law: Maxwell at the aged fluidity.

        G*(ω) = G * (iωτ) / (1 + iωτ),  τ = 1/(G*f_age)

        This is the response with the yield criterion switched off (α = 1)
        at f = f_age. It is NOT the small-amplitude limit of this model's own
        equations: below yield α → 0 and the stress equation is elastic,
        G' = G, G'' = 0 (η_s does not enter the time-domain ODE; see
        tests/models/fluidity/test_saos_validity.py). A SAOS fit therefore
        returns an f_age that does not transfer to startup, creep,
        relaxation or LAOS predictions; only G is shared consistently.

        Parameters
        ----------
        omega : jnp.ndarray
            Angular frequency (rad/s)
        G : float
            Elastic modulus (Pa)
        f_eq : float
            Equilibrium fluidity (1/(Pa·s))

        Returns
        -------
        jnp.ndarray
            Shape (N, 2) with [G', G'']
        """
        # Effective relaxation time
        tau_eff = 1.0 / (G * f_eq + 1e-30)

        omega_tau = omega * tau_eff
        denom = 1.0 + omega_tau**2

        G_prime = G * omega_tau**2 / denom
        G_double_prime = G * omega_tau / denom

        return jnp.stack([G_prime, G_double_prime], axis=1)

    def _fit_laos(self, t: np.ndarray, sigma: np.ndarray, **kwargs) -> None:
        """Fit LAOS data using full ODE integration.

        Parameters
        ----------
        t : np.ndarray
            Time array (s)
        sigma : np.ndarray
            Stress response (Pa)
        **kwargs
            Must include gamma_0 and omega
        """
        from rheojax.utils.optimization import (
            create_least_squares_objective,
            nlsq_optimize,
        )

        gamma_0 = kwargs.pop("gamma_0", None)
        omega = kwargs.pop("omega", None)

        if gamma_0 is None or omega is None:
            raise ValueError("LAOS fitting requires gamma_0 and omega")

        # LAOS amplitude is cached apart from the relaxation step strain
        # (_gamma_0) so one protocol cannot overwrite the other.
        self._laos_gamma_0 = gamma_0
        self._omega_laos = omega

        t_jax = jnp.asarray(t, dtype=jnp.float64)
        sigma_jax = jnp.asarray(sigma, dtype=jnp.float64)

        def model_fn(x_data, params):
            p_map = dict(zip(self.parameters.keys(), params, strict=True))
            _, stress = self._simulate_laos_internal(x_data, p_map, gamma_0, omega)
            return stress

        # See FluidityLocal._fit_laos for the rationale: LAOS stress
        # crosses zero, so relative residuals (normalize=True) blow up
        # at the zero crossings.
        objective = create_least_squares_objective(
            model_fn,
            t_jax,
            sigma_jax,
            normalize=False,
        )

        # FS-005: Strip protocol/meta kwargs before forwarding to nlsq_optimize
        # LAOS integrates a diffrax ODE: keep "method" and default to scipy.
        nlsq_kwargs = {k: v for k, v in kwargs.items() if k not in _NLSQ_RESERVED_ODE}
        nlsq_kwargs["method"] = resolve_nlsq_method(nlsq_kwargs, "scipy")
        result = nlsq_optimize(objective, self.parameters, **nlsq_kwargs)
        self._last_fit_r_squared = result.r_squared
        if not result.success:
            logger.warning(f"Saramito LAOS fit warning: {result.message}")

    def _simulate_laos_internal(
        self,
        t: jnp.ndarray,
        params: dict,
        gamma_0: float,
        omega: float,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Simulate LAOS response using Diffrax.

        Parameters
        ----------
        t : jnp.ndarray
            Time array
        params : dict
            Parameter dictionary
        gamma_0 : float
            Strain amplitude
        omega : float
            Angular frequency (rad/s)

        Returns
        -------
        strain : jnp.ndarray
            Strain array γ(t) = γ_0 sin(ωt)
        stress : jnp.ndarray
            Stress array τ_xy(t)
        """
        args = self._get_saramito_ode_args(params)

        # Initial conditions (aged state)
        f_init = params["f_age"]
        y0 = jnp.array([0.0, 0.0, 0.0, f_init, 0.0])  # [τ_xx, τ_yy, τ_xy, f, γ]

        # ODE with time-varying gamma_dot
        def laos_ode(ti, yi, args_i):
            gamma_dot_t = gamma_0 * omega * jnp.cos(omega * ti)
            args_with_rate = {**args_i, "gamma_dot": gamma_dot_t}
            return saramito_local_ode_rhs(ti, yi, args_with_rate)

        term = diffrax.ODETerm(jax.checkpoint(laos_ode))
        solver = diffrax.Tsit5()
        stepsize_controller = diffrax.PIDController(rtol=1e-5, atol=1e-7)

        t0, t1 = _protocol_origin(t), t[-1]
        dt0 = (t1 - t0) / max(len(t), 1000)

        sol = diffrax.diffeqsolve(
            term,
            solver,
            t0,
            t1,
            dt0,
            y0,
            args=args,
            saveat=diffrax.SaveAt(ts=t),
            stepsize_controller=stepsize_controller,
            max_steps=_MAX_STEPS,
            throw=False,  # Return partial result on failure (for optimization)
        )

        stress = sol.ys[:, 2]  # τ_xy
        strain = gamma_0 * jnp.sin(omega * t)

        # Handle solver failure by returning NaN
        stress = jnp.where(sol.result == diffrax.RESULTS.successful, stress, jnp.nan)

        return strain, stress

    def simulate_laos(
        self,
        gamma_0: float,
        omega: float,
        n_cycles: int = 3,
        n_points_per_cycle: int = 256,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Simulate LAOS response.

        Parameters
        ----------
        gamma_0 : float
            Strain amplitude
        omega : float
            Angular frequency (rad/s)
        n_cycles : int, default 3
            Number of oscillation cycles
        n_points_per_cycle : int, default 256
            Points per cycle

        Returns
        -------
        t : np.ndarray
            Time array (s)
        strain : np.ndarray
            Strain array
        stress : np.ndarray
            Stress array (Pa)
        """
        self._laos_gamma_0 = gamma_0
        self._omega_laos = omega

        period = 2.0 * np.pi / omega
        t_max = n_cycles * period
        n_points = n_cycles * n_points_per_cycle
        t = np.linspace(0, t_max, n_points, endpoint=False)
        t_jax = jnp.asarray(t, dtype=jnp.float64)

        p = self.get_parameter_dict()

        strain, stress = self._simulate_laos_internal(t_jax, p, gamma_0, omega)

        return t, np.array(strain), np.array(stress)

    def extract_harmonics(
        self,
        stress: np.ndarray,
        n_points_per_cycle: int = 256,
    ) -> dict:
        """Extract Fourier harmonics from LAOS stress response.

        Parameters
        ----------
        stress : np.ndarray
            Stress array from simulate_laos
        n_points_per_cycle : int, default 256
            Points per cycle

        Returns
        -------
        dict
            Dictionary with I_1, I_3, I_5 amplitudes and ratios
        """
        # Use last complete cycle
        stress_cycle = stress[-n_points_per_cycle:]

        # FFT
        stress_fft = np.fft.fft(stress_cycle)
        n = len(stress_cycle)

        harmonics = {}

        # Fundamental
        I_1 = 2.0 * np.abs(stress_fft[1]) / n
        harmonics["I_1"] = I_1

        # Third harmonic
        if 3 < n // 2:
            I_3 = 2.0 * np.abs(stress_fft[3]) / n
        else:
            I_3 = 0.0
        harmonics["I_3"] = I_3

        # Fifth harmonic
        if 5 < n // 2:
            I_5 = 2.0 * np.abs(stress_fft[5]) / n
        else:
            I_5 = 0.0
        harmonics["I_5"] = I_5

        # Ratios (nonlinearity measures)
        if I_1 > 0:
            harmonics["I_3_I_1"] = I_3 / I_1
            harmonics["I_5_I_1"] = I_5 / I_1
        else:
            harmonics["I_3_I_1"] = 0.0
            harmonics["I_5_I_1"] = 0.0

        return harmonics

    # =========================================================================
    # Bayesian / Model Function Interface
    # =========================================================================

    def model_function(self, X, params, test_mode=None, **kwargs):
        """NumPyro/BayesianMixin model function.

        Routes to appropriate prediction based on test_mode.
        Accepts protocol-specific kwargs (gamma_dot, sigma_applied, etc.).

        Parameters
        ----------
        X : array-like
            Independent variable
        params : array-like
            Parameter values in order
        test_mode : str, optional
            Override stored test mode
        **kwargs
            Protocol-specific arguments (gamma_dot, sigma_applied, gamma_0, omega)

        Returns
        -------
        jnp.ndarray
            Predicted response
        """
        p_values = dict(zip(self.parameters.keys(), params, strict=True))
        mode = test_mode if test_mode is not None else self._test_mode
        if mode is None:
            mode = "flow_curve"

        X_jax = jnp.asarray(X, dtype=jnp.float64)

        # FS-013: Use _MISSING sentinel to avoid stale self._ reads during NUTS
        gamma_dot_raw = kwargs.get("gamma_dot", _MISSING)
        gamma_dot = (
            gamma_dot_raw
            if gamma_dot_raw is not _MISSING
            else getattr(self, "_gamma_dot_applied", None)
        )

        sigma_raw = kwargs.get("sigma_applied", _MISSING)
        sigma_applied = (
            sigma_raw
            if sigma_raw is not _MISSING
            else getattr(self, "_sigma_applied", None)
        )

        gamma_0_raw = kwargs.get("gamma_0", _MISSING)
        gamma_0 = (
            gamma_0_raw
            if gamma_0_raw is not _MISSING
            else getattr(self, "_laos_gamma_0", None)
        )
        relax_sigma_0, relax_gamma_0 = self._resolve_relaxation_ic(
            kwargs.get("sigma_0"), kwargs.get("gamma_0")
        )

        omega_raw = kwargs.get("omega", _MISSING)
        omega = (
            omega_raw
            if omega_raw is not _MISSING
            else getattr(self, "_omega_laos", None)
        )

        t_wait_raw = kwargs.get("t_wait", _MISSING)
        t_wait = (
            t_wait_raw if t_wait_raw is not _MISSING else getattr(self, "_t_wait", None)
        )

        if mode in ["steady_shear", "rotation", "flow_curve"]:
            tau_y_coupling = (
                p_values.get("tau_y_coupling", 0.0) if self.coupling == "full" else 0.0
            )
            m_yield = p_values.get("m_yield", 1.0) if self.coupling == "full" else 1.0

            return saramito_flow_curve_steady(
                X_jax,
                p_values["tau_y0"],
                p_values["K_HB"],
                p_values["n_HB"],
                p_values["f_age"],
                p_values["f_flow"],
                p_values["t_a"],
                p_values["b"],
                p_values["n_rej"],
                self.coupling,
                tau_y_coupling,
                m_yield,
                p_values.get("eta_s", 0.0),
            )
        elif mode == "oscillation":
            return self._predict_saos_jit(
                X_jax,
                p_values["G"],
                p_values["f_age"],
            )
        elif mode in ["startup", "relaxation", "creep"]:
            return self._simulate_transient(
                X_jax,
                p_values,
                mode,
                gamma_dot,
                sigma_applied,
                relax_sigma_0,
                t_wait,
                gamma_0=relax_gamma_0,
            )
        elif mode == "laos":
            if gamma_0 is None or omega is None:
                raise ValueError("LAOS mode requires gamma_0 and omega")
            _, stress = self._simulate_laos_internal(X_jax, p_values, gamma_0, omega)
            return stress

        return jnp.zeros_like(X_jax)

    # =========================================================================
    # Prediction Interface
    # =========================================================================

    def _predict(self, X: np.ndarray, **kwargs: Any) -> np.ndarray:
        """Predict based on fitted state.

        Parameters
        ----------
        X : np.ndarray
            Independent variable
        **kwargs
            Additional options

        Returns
        -------
        np.ndarray
            Predicted response
        """
        X_jax = jnp.asarray(X, dtype=jnp.float64)
        p = self.get_parameter_dict()

        # Get test_mode from kwargs or instance attribute
        _kw_mode = kwargs.get("test_mode")
        test_mode = (
            _kw_mode if _kw_mode is not None else getattr(self, "_test_mode", None)
        )
        if test_mode is None:
            raise ValueError("test_mode must be specified for prediction")

        if test_mode in ["steady_shear", "rotation", "flow_curve"]:
            return self._predict_flow_curve(X)

        elif test_mode == "oscillation":
            result = self._predict_saos_jit(
                X_jax,
                p["G"],
                p["f_age"],
            )
            # Convert (N,2) [G', G''] to complex G* for consistent API
            result = np.array(result)
            return result[:, 0] + 1j * result[:, 1]

        elif test_mode in ["startup", "relaxation", "creep"]:
            return self._predict_transient(
                X,
                mode=test_mode,
                sigma_0=kwargs.get("sigma_0"),
                gamma_dot=kwargs.get("gamma_dot", _MISSING),
                sigma_applied=kwargs.get("sigma_applied", _MISSING),
                gamma_0=kwargs.get("gamma_0"),
                t_wait=kwargs.get("t_wait", _MISSING),
            )

        elif test_mode == "laos":
            # Explicit predict(..., gamma_0=, omega=) wins over the values stored by
            # fit()/simulate_laos(); they were previously ignored.
            gamma_0 = kwargs.get("gamma_0", getattr(self, "_laos_gamma_0", None))
            omega = kwargs.get(
                "omega", kwargs.get("omega_laos", getattr(self, "_omega_laos", None))
            )
            if gamma_0 is None or omega is None:
                raise ValueError("LAOS prediction requires gamma_0 and omega")
            _, stress = self._simulate_laos_internal(X_jax, p, gamma_0, omega)
            return np.array(stress)

        return np.zeros_like(X)

    # =========================================================================
    # Additional Analysis Methods
    # =========================================================================

    def get_overshoot_ratio(
        self,
        gamma_dot: float,
        t_max: float = 100.0,
        n_points: int = 1000,
    ) -> float:
        """Compute stress overshoot ratio σ_max / σ_ss.

        Parameters
        ----------
        gamma_dot : float
            Shear rate (1/s)
        t_max : float, default 100.0
            Maximum simulation time (s)
        n_points : int, default 1000
            Number of time points

        Returns
        -------
        float
            Overshoot ratio (1.0 = no overshoot)
        """
        t = np.linspace(0, t_max, n_points)
        _, stress, _ = self.simulate_startup(t, gamma_dot)

        sigma_max = np.max(stress)
        sigma_ss = stress[-1]

        return sigma_max / sigma_ss if sigma_ss > 0 else 1.0

    def get_critical_stress(self) -> float:
        """Get critical stress for creep bifurcation.

        Returns
        -------
        float
            Critical stress σ_c ≈ τ_y (Pa)
        """
        return self.parameters.get_value("tau_y0") or 0.0
