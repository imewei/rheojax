"""Local Fluidity Model Implementation.

This module implements the Local (0D, homogeneous) Fluidity model for
yield-stress fluids, supporting multiple protocols via JAX and Diffrax.
"""

from __future__ import annotations

import warnings
from typing import Any, cast

import numpy as np

from rheojax.core.inventory import Protocol
from rheojax.core.jax_config import lazy_import, safe_import_jax

diffrax = lazy_import("diffrax")
from rheojax.core.registry import ModelRegistry
from rheojax.logging import get_logger, log_fit
from rheojax.models.fluidity._base import FluidityBase
from rheojax.models.fluidity._kernels import (
    _protocol_origin,
    fluidity_local_creep_ode_rhs,
    fluidity_local_ode_rhs,
    fluidity_local_steady_state,
)

# Safe JAX import
jax, jnp = safe_import_jax()

# Logger
logger = get_logger(__name__)

# Sentinel for distinguishing "not provided" from falsy values (FL-009)
_MISSING = object()

# diffrax.diffeqsolve max_steps ceilings. LAOS integrates a continuously
# oscillating gamma_dot(t) = gamma_0*omega*cos(omega*t) forcing term over
# many cycles with a PID step-size controller, so it needs a higher ceiling
# than the monotonic transient protocols (flow curve, creep, relaxation,
# startup) sharing _MAX_STEPS_TRANSIENT.
_MAX_STEPS_TRANSIENT = 10_000_000
_MAX_STEPS_LAOS = 16_000_000


def _warn_if_nonfinite(out: np.ndarray, protocol: str) -> None:
    """Warn when a public transient/LAOS prediction is non-finite.

    The simulators map a failed diffrax solve (step limit or non-finite
    right-hand side) to NaN so fit and NUTS trials are rejected rather than
    raised; public prediction surfaces it here instead of returning silent NaN.
    """
    bad = int((~np.isfinite(out)).sum())
    if bad:
        warnings.warn(
            f"FluidityLocal {protocol}: ODE solver did not succeed ({bad} of "
            f"{out.size} points non-finite, returned as NaN). Check the "
            "parameters against the time span and loading amplitude.",
            RuntimeWarning,
            stacklevel=3,
        )


# FL-006: kwargs to pop before forwarding to nlsq_optimize.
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
    "sigma_0",
}

# Filter used for ODE protocols: keep "method" so user-supplied or default
# routing reaches nlsq_optimize. ODE protocols must default to scipy because
# diffrax's adjoint uses custom_vjp (reverse-mode only), which is incompatible
# with NLSQ's jacfwd-based Jacobian.
_NLSQ_RESERVED_ODE = _NLSQ_RESERVED - {"method"}


@ModelRegistry.register(
    "fluidity_local",
    protocols=[
        Protocol.FLOW_CURVE,
        Protocol.CREEP,
        Protocol.RELAXATION,
        Protocol.STARTUP,
        Protocol.OSCILLATION,
        Protocol.LAOS,
    ],
)
class FluidityLocal(FluidityBase):
    """Local (0D) Fluidity Model for yield-stress fluids.

    Implements a homogeneous fluidity model where the material state
    is characterized by a single fluidity value f(t) that evolves via:

    df/dt = (f_eq - f)/θ + a|γ̇|^n(f_inf - f)

    This captures:
    - Aging: structural build-up at rest, f → f_eq
    - Rejuvenation: flow-induced breakdown, f → f_inf

    The stress evolves as a viscoelastic solid with plastic flow:
    dσ/dt = G(γ̇ - σf)

    Protocols:
    - Flow Curve: Algebraic steady-state solution
    - Startup: ODE integration with constant γ̇
    - Relaxation: ODE integration with γ̇=0, stress decays
    - Creep: ODE integration with constant σ
    - SAOS/LAOS: ODE integration + FFT for moduli
    """

    flow_quantity = "stress"

    def __init__(self):
        """Initialize Local Fluidity Model."""
        super().__init__()

    def _fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        **kwargs,
    ) -> FluidityLocal:
        """Fit Fluidity model to data.

        Args:
            X: Independent variable (time, frequency, or shear rate)
            y: Dependent variable (stress, modulus, viscosity)
            **kwargs: Optimizer options. Must include 'test_mode'.
        """
        test_mode = kwargs.get("test_mode")
        if test_mode is None:
            if hasattr(self, "_test_mode") and self._test_mode is not None:
                test_mode = self._test_mode
            else:
                raise ValueError("test_mode must be specified for Fluidity fitting")

        # FL-001: Normalize aliases early so self._test_mode is canonical
        if test_mode == "saos":
            test_mode = "oscillation"

        with log_fit(logger, model="FluidityLocal", data_shape=X.shape) as ctx:
            self._test_mode = cast(str, test_mode)
            ctx["test_mode"] = test_mode

            if test_mode in ["steady_shear", "rotation", "flow_curve"]:
                self._fit_flow_curve(X, y, **kwargs)
            elif test_mode == "startup":
                self._fit_transient(X, y, mode="startup", **kwargs)
            elif test_mode == "relaxation":
                self._fit_transient(X, y, mode="relaxation", **kwargs)
            elif test_mode == "creep":
                self._fit_transient(X, y, mode="creep", **kwargs)
            elif test_mode == "oscillation":
                self._fit_oscillation(X, y, **kwargs)
            elif test_mode == "laos":
                self._fit_laos(X, y, **kwargs)
            else:
                raise ValueError(f"Unsupported test_mode: {test_mode}")

            self.fitted_ = True

        return self

    # =========================================================================
    # Flow Curve (Steady State)
    # =========================================================================

    def _fit_flow_curve(
        self, gamma_dot: np.ndarray, stress: np.ndarray, **kwargs
    ) -> None:
        """Fit steady-state Herschel-Bulkley flow curve.

        At steady state the kernel reduces to the HB form:
            σ_ss = τ_y + K * |γ̇|^n_flow

        Only ``tau_y``, ``K`` and ``n_flow`` are constrained by this
        protocol; the dynamic-fluidity parameters
        (``f_eq``, ``f_inf``, ``theta``, ``a``, ``n_rejuv``) are inert
        at steady state and remain at their initial values.

        Args:
            gamma_dot: Shear rate array (1/s)
            stress: Shear stress array (Pa)
            **kwargs: Optimizer options
        """
        from rheojax.utils.optimization import (
            create_least_squares_objective,
            nlsq_optimize,
        )

        gamma_dot_jax = jnp.asarray(gamma_dot, dtype=jnp.float64)
        stress_jax = jnp.asarray(stress, dtype=jnp.float64)

        # Data-driven initialization for the HB parameters.
        # Without this, the optimizer terminates after one step from
        # generic defaults that are orders-of-magnitude away from data.
        self._init_hb_from_data(gamma_dot, stress)

        def model_fn(x_data, params):
            p_map = dict(zip(self.parameters.keys(), params, strict=True))
            return fluidity_local_steady_state(
                x_data,
                p_map["G"],
                p_map["tau_y"],
                p_map["K"],
                p_map["n_flow"],
                p_map["f_eq"],
                p_map["f_inf"],
                p_map["theta"],
                p_map["a"],
                p_map["n_rejuv"],
            )

        objective = create_least_squares_objective(
            model_fn,
            gamma_dot_jax,
            stress_jax,
            use_log_residuals=kwargs.get("use_log_residuals", True),
        )

        # FL-006: Pop protocol/meta kwargs before forwarding to nlsq_optimize
        nlsq_kwargs = {k: v for k, v in kwargs.items() if k not in _NLSQ_RESERVED}
        result = nlsq_optimize(objective, self.parameters, **nlsq_kwargs)
        if not result.success:
            logger.warning(f"Fluidity flow curve fit warning: {result.message}")

    # FL-013: _predict_flow_curve is not used by _predict() or model_function()
    # (flow curve routing goes through fluidity_local_steady_state directly).
    # Kept as a thin compatibility wrapper for external callers.
    def _predict_flow_curve(self, gamma_dot: np.ndarray) -> np.ndarray:
        """Predict steady-state flow curve (compatibility wrapper)."""
        return np.array(self._predict(gamma_dot, test_mode="flow_curve"))

    # =========================================================================
    # Transient Protocols (Startup, Relaxation, Creep)
    # =========================================================================

    def _fit_transient(self, t: np.ndarray, y: np.ndarray, mode: str, **kwargs) -> None:
        """Fit transient response.

        Args:
            t: Time array (s)
            y: Response data (stress for startup/relaxation, strain for creep)
            mode: 'startup', 'relaxation', or 'creep'
            **kwargs: Protocol-specific inputs and optimizer options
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

        # Extract protocol-specific inputs
        gamma_dot = kwargs.pop("gamma_dot", None)
        sigma_applied = kwargs.pop("sigma_applied", None)
        sigma_0 = kwargs.pop("sigma_0", None)

        if mode == "startup" and gamma_dot is None:
            raise ValueError("startup mode requires gamma_dot in kwargs")
        if mode == "creep" and sigma_applied is None:
            raise ValueError("creep mode requires sigma_applied in kwargs")

        # Store for prediction
        self._gamma_dot_applied = gamma_dot
        self._sigma_applied = sigma_applied
        # Cache the relaxation initial stress so predict() reproduces
        # the IC the optimizer fitted against (otherwise predict()
        # silently uses params["tau_y"] and the residual scale changes).
        self._sigma_0 = sigma_0

        def model_fn(x_data, params):
            p_map = dict(zip(self.parameters.keys(), params, strict=True))
            return self._simulate_transient(
                x_data, p_map, mode, gamma_dot, sigma_applied, sigma_0
            )

        # NOTE: normalize=False because creep strain starts near zero (σ/G) and
        # startup stress crosses zero on the first step, so the relative
        # residuals (default normalize=True) divide by ~0 at the first
        # few points and the optimizer chases noise there instead of
        # fitting the bulk dynamics. Empirically this lifts the creep R^2
        # from ~0.87 (gets stuck) to ~0.998 on synthetic data.
        objective = create_least_squares_objective(
            model_fn,
            t_jax,
            y_jax,
            normalize=False,
            use_log_residuals=kwargs.get("use_log_residuals", False),
        )

        # FL-006: Pop protocol/meta kwargs but keep "method" so it reaches
        # nlsq_optimize. Transient protocols integrate a diffrax ODE whose
        # adjoint is custom_vjp — incompatible with NLSQ's forward-mode AD —
        # so default to scipy (finite differences) if the caller did not
        # specify a method.
        nlsq_kwargs = {k: v for k, v in kwargs.items() if k not in _NLSQ_RESERVED_ODE}
        nlsq_kwargs["method"] = resolve_nlsq_method(nlsq_kwargs, "scipy")
        result = nlsq_optimize(objective, self.parameters, **nlsq_kwargs)
        if not result.success:
            logger.warning(f"Fluidity transient fit warning: {result.message}")

    def _simulate_transient(
        self,
        t: jnp.ndarray,
        params: dict,
        mode: str,
        gamma_dot: float | None,
        sigma_applied: float | None,
        sigma_0: float | None,
    ) -> jnp.ndarray:
        """Simulate transient response using Diffrax ODE integration.

        Args:
            t: Time array
            params: Parameter dictionary
            mode: 'startup', 'relaxation', or 'creep'
            gamma_dot: Applied shear rate (for startup)
            sigma_applied: Applied stress (for creep)
            sigma_0: Initial stress (for relaxation)

        Returns:
            Stress (for startup/relaxation) or strain (for creep)
        """
        # Build args for ODE RHS
        args = {
            "G": params["G"],
            "f_eq": params["f_eq"],
            "f_inf": params["f_inf"],
            "theta": params["theta"],
            "a": params["a"],
            "n_rejuv": params["n_rejuv"],
        }

        # Initial fluidity (equilibrium state)
        f_init = params["f_eq"]

        # Mode-specific setup
        if mode == "creep":
            # Creep: constant stress, track strain
            if sigma_applied is None:
                raise ValueError("creep mode requires sigma_applied")
            ode_fn = fluidity_local_creep_ode_rhs
            args["sigma_applied"] = sigma_applied
            # State: [strain, f]. A step stress gives the elastic strain σ/G
            # at t=0+ (dσ/dt = G(γ̇ - σf)); the ODE then adds the viscous part.
            y0 = jnp.array([sigma_applied / params["G"], f_init])
        elif mode == "startup":
            # Startup: constant rate, track stress
            if gamma_dot is None:
                raise ValueError("startup mode requires gamma_dot")
            ode_fn = fluidity_local_ode_rhs
            args["gamma_dot"] = gamma_dot
            # State: [sigma, f]
            y0 = jnp.array([0.0, f_init])
        else:  # relaxation
            # Relaxation: rate = 0, stress decays
            ode_fn = fluidity_local_ode_rhs
            args["gamma_dot"] = 0.0
            sigma_init = sigma_0 if sigma_0 is not None else params["tau_y"]
            # Start with elevated fluidity (just flowed)
            f_init_relax = params["f_inf"]
            y0 = jnp.array([sigma_init, f_init_relax])

        # Diffrax setup
        term = diffrax.ODETerm(
            jax.checkpoint(lambda ti, yi, args_i: ode_fn(cast(float, ti), yi, args_i))
        )
        # Implicit solver: the stiffness scale G*f reaches G*f_inf (~1e7 1/s at
        # in-bounds parameters), where explicit Tsit5 exhausts max_steps.
        solver = diffrax.Kvaerno5()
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
            max_steps=_MAX_STEPS_TRANSIENT,
            throw=False,  # Return partial result on failure (for optimization)
        )

        # Extract primary variable (index 0)
        # For creep: strain; for startup/relaxation: stress
        result = sol.ys[:, 0]

        # Solver failure -> NaN (as FluidityNonlocal, Saramito and STZ do): the
        # fit's non-finite residual guard rejects the trial and NUTS treats it
        # as divergent; public prediction warns via _warn_if_nonfinite.
        result = jnp.where(sol.result == diffrax.RESULTS.successful, result, jnp.nan)

        return result

    def _predict_transient(
        self,
        t: np.ndarray,
        mode: str | None = None,
        sigma_0: float | None = None,
        gamma_dot: Any = _MISSING,
        sigma_applied: Any = _MISSING,
    ) -> np.ndarray:
        """Predict transient response.

        Protocol inputs (``gamma_dot`` for startup, ``sigma_applied`` for
        creep, ``sigma_0`` for relaxation) are read from keyword arguments
        when supplied so ``predict()`` works without a prior ``fit()``.
        Any argument left as ``_MISSING`` falls back to the instance
        attribute populated by ``_fit_*`` (legacy path).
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
        if sigma_0 is None:
            sigma_0 = getattr(self, "_sigma_0", None)

        result = self._simulate_transient(
            t_jax,
            p,
            mode,
            gamma_dot,
            sigma_applied,
            sigma_0,
        )
        out = np.array(result)
        _warn_if_nonfinite(out, mode)
        return out

    # =========================================================================
    # Oscillatory Protocols (SAOS, LAOS)
    # =========================================================================

    def _fit_oscillation(self, X: np.ndarray, y: np.ndarray, **kwargs) -> None:
        """Fit SAOS data.

        For small amplitude, uses linear viscoelastic approximation.

        Only G and f_eq affect the Maxwell-limit residual; optimizing the
        full 9-parameter ParameterSet produces a rank-2 Jacobian in 9-D and
        causes NLSQ's trust-region to terminate prematurely on xtol. We fit
        the reduced (G, f_eq) set and copy the result back.

        Args:
            X: Frequency array (rad/s)
            y: Complex modulus [G', G'']
            **kwargs: Optimizer options
        """
        from rheojax.core.parameters import ParameterSet
        from rheojax.utils.optimization import (
            create_least_squares_objective,
            nlsq_optimize,
        )

        omega_jax = jnp.asarray(X, dtype=jnp.float64)

        # Handle G_star format
        G_star_np = np.asarray(y)
        if np.iscomplexobj(G_star_np):
            G_prime_np = np.real(G_star_np)
            G_dp_np = np.imag(G_star_np)
            G_star_2d = np.column_stack([G_prime_np, G_dp_np])
        elif G_star_np.ndim == 2 and G_star_np.shape[1] == 2:
            G_prime_np = G_star_np[:, 0]
            G_dp_np = G_star_np[:, 1]
            G_star_2d = G_star_np
        else:
            raise ValueError(f"G_star must be complex or (M, 2), got {G_star_np.shape}")

        G_star_jax = jnp.asarray(G_star_2d, dtype=jnp.float64)

        # Data-driven warm-start. Without this the default G=1e6, f_eq=1e-6
        # can leave tau_eff orders of magnitude from the true crossover and
        # NLSQ converges slowly or hits a shallow local minimum.
        self._seed_saos_from_data(np.asarray(X, dtype=float), G_prime_np, G_dp_np)

        # Build a reduced 2-parameter set with only the active SAOS parameters.
        reduced = ParameterSet()
        for name in ("G", "f_eq"):
            src = self.parameters[name]
            reduced.add(
                name=name,
                value=src.value,
                bounds=src.bounds,
                units=src.units,
                description=src.description,
            )
            reduced[name].fixed = src.fixed

        def model_fn(x_data, params):
            p_map = dict(zip(reduced.keys(), params, strict=True))
            return self._predict_saos_jit(
                x_data,
                p_map["G"],
                p_map["f_eq"],
            )

        objective = create_least_squares_objective(
            model_fn,
            omega_jax,
            G_star_jax,
            normalize=True,
        )

        # FL-006: Pop protocol/meta kwargs before forwarding to nlsq_optimize
        nlsq_kwargs = {k: v for k, v in kwargs.items() if k not in _NLSQ_RESERVED}
        result = nlsq_optimize(objective, reduced, **nlsq_kwargs)
        if not result.success:
            logger.warning(f"Fluidity SAOS fit warning: {result.message}")

        # Copy fitted values back into the full ParameterSet.
        G_fit = reduced["G"].value
        f_eq_fit = reduced["f_eq"].value
        if G_fit is None or f_eq_fit is None:
            raise RuntimeError("NLSQ returned no value for SAOS parameters")
        self.parameters.set_value("G", float(G_fit))
        self.parameters.set_value("f_eq", float(f_eq_fit))

    def _seed_saos_from_data(
        self,
        omega: np.ndarray,
        G_prime: np.ndarray,
        G_double_prime: np.ndarray,
    ) -> None:
        """Seed G and f_eq from SAOS data so NLSQ starts near the minimum.

        G is seeded from the high-frequency G' plateau (where G' -> G), and
        tau_eff from the crossover frequency (where G' == G'') or, if no
        crossover is present in the window, from the location of the G''
        peak. f_eq is then 1/(G*tau_eff). All seeds are clipped to bounds.
        """
        omega = np.asarray(omega, dtype=float)
        Gp = np.asarray(G_prime, dtype=float)
        Gpp = np.asarray(G_double_prime, dtype=float)
        if omega.size < 2:
            return

        # G plateau: the largest high-ω G' values. Use the top 20% of
        # sorted-by-ω data, guarded against small N.
        order = np.argsort(omega)
        Gp_sorted = Gp[order]
        n_top = max(1, len(Gp_sorted) // 5)
        G_seed = float(np.max(Gp_sorted[-n_top:]))

        # Crossover: ω where G' == G''. Use log-space interpolation on
        # the sign change of (log G' - log G'').
        with np.errstate(divide="ignore", invalid="ignore"):
            diff = np.log(np.maximum(Gp, 1e-300)) - np.log(np.maximum(Gpp, 1e-300))
        sign_change = np.where(np.diff(np.sign(diff[order])) != 0)[0]
        if sign_change.size > 0:
            i = int(sign_change[0])
            d0, d1 = diff[order][i], diff[order][i + 1]
            w0, w1 = np.log(omega[order][i]), np.log(omega[order][i + 1])
            # Linear interp in log(ω) for zero of d.
            if d1 != d0:
                w_cross = w0 + (0.0 - d0) * (w1 - w0) / (d1 - d0)
            else:
                w_cross = 0.5 * (w0 + w1)
            tau_seed = float(np.exp(-w_cross))
        else:
            # No crossover: use location of G'' maximum.
            i_peak = int(np.argmax(Gpp[order]))
            tau_seed = 1.0 / float(omega[order][i_peak])

        f_eq_seed = 1.0 / max(G_seed * tau_seed, 1e-30)

        self.parameters.set_value("G", self._clip_to_bounds("G", G_seed))
        self.parameters.set_value("f_eq", self._clip_to_bounds("f_eq", f_eq_seed))

    # _predict_saos_jit and its bounds-clamping helper are inherited from
    # FluidityBase — FL-010: this class and FluidityNonlocal previously
    # carried byte-identical copies of _predict_saos_jit.

    def _fit_laos(self, t: np.ndarray, sigma: np.ndarray, **kwargs) -> None:
        """Fit LAOS data using full ODE integration.

        Args:
            t: Time array (s)
            sigma: Stress response (Pa)
            **kwargs: Must include gamma_0 and omega
        """
        from rheojax.utils.optimization import (
            create_least_squares_objective,
            nlsq_optimize,
        )

        gamma_0 = kwargs.pop("gamma_0", None)
        omega = kwargs.pop("omega", None)

        if gamma_0 is None or omega is None:
            raise ValueError("LAOS fitting requires gamma_0 and omega")

        self._gamma_0 = gamma_0
        self._omega_laos = omega

        t_jax = jnp.asarray(t, dtype=jnp.float64)
        sigma_jax = jnp.asarray(sigma, dtype=jnp.float64)

        def model_fn(x_data, params):
            p_map = dict(zip(self.parameters.keys(), params, strict=True))
            _, stress = self._simulate_laos_internal(x_data, p_map, gamma_0, omega)
            return stress

        # NOTE: normalize=False here. LAOS stress crosses zero at every
        # half-cycle; relative residuals (default) divide by |y_data|, which
        # blows up at the zero crossings and pulls the optimizer into bad
        # regions of parameter space (R^2 dropping by orders of magnitude
        # from a near-perfect default initial guess). Absolute residuals
        # respect the natural Pa-scale of the data.
        objective = create_least_squares_objective(
            model_fn,
            t_jax,
            sigma_jax,
            normalize=False,
        )

        # FL-006: Pop protocol/meta kwargs but keep "method". LAOS uses a
        # diffrax ODE (custom_vjp), so default to scipy unless caller chose.
        nlsq_kwargs = {k: v for k, v in kwargs.items() if k not in _NLSQ_RESERVED_ODE}
        nlsq_kwargs["method"] = resolve_nlsq_method(nlsq_kwargs, "scipy")
        result = nlsq_optimize(objective, self.parameters, **nlsq_kwargs)
        if not result.success:
            logger.warning(f"Fluidity LAOS fit warning: {result.message}")

    def _simulate_laos_internal(
        self,
        t: jnp.ndarray,
        params: dict,
        gamma_0: float,
        omega: float,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Simulate LAOS response using Diffrax.

        Args:
            t: Time array
            params: Parameter dictionary
            gamma_0: Strain amplitude
            omega: Angular frequency

        Returns:
            (strain, stress) arrays
        """
        # Base args
        base_args = {
            "G": params["G"],
            "f_eq": params["f_eq"],
            "f_inf": params["f_inf"],
            "theta": params["theta"],
            "a": params["a"],
            "n_rejuv": params["n_rejuv"],
        }

        # Initial conditions (steady state at rest)
        f_init = params["f_eq"]
        y0 = jnp.array([0.0, f_init])  # [sigma, f]

        # ODE with time-varying gamma_dot
        def laos_ode(ti, yi, args_i):
            gamma_dot_t = gamma_0 * omega * jnp.cos(omega * ti)
            args_with_rate = {**args_i, "gamma_dot": gamma_dot_t}
            return fluidity_local_ode_rhs(ti, yi, args_with_rate)

        term = diffrax.ODETerm(jax.checkpoint(laos_ode))
        # Implicit solver: same stiffness as the transient protocols.
        solver = diffrax.Kvaerno5()
        # Use same tolerances as transient protocols to avoid O(1%) trajectory
        # error accumulating over oscillation cycles (P1-3 fix).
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
            args=base_args,
            saveat=saveat,
            stepsize_controller=stepsize_controller,
            max_steps=_MAX_STEPS_LAOS,
            throw=False,  # failure -> NaN below, not an exception in fit/NUTS
        )

        stress = jnp.where(
            sol.result == diffrax.RESULTS.successful, sol.ys[:, 0], jnp.nan
        )
        strain = gamma_0 * jnp.sin(omega * t)

        return strain, stress

    def simulate_laos(
        self,
        gamma_0: float,
        omega: float,
        n_cycles: int = 2,
        n_points_per_cycle: int = 256,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Simulate LAOS response.

        Args:
            gamma_0: Strain amplitude
            omega: Angular frequency (rad/s)
            n_cycles: Number of oscillation cycles
            n_points_per_cycle: Points per cycle

        Returns:
            (strain, stress) arrays
        """
        self._gamma_0 = gamma_0
        self._omega_laos = omega

        period = 2.0 * np.pi / omega
        t_max = n_cycles * period
        n_points = n_cycles * n_points_per_cycle
        t = np.linspace(0, t_max, n_points, endpoint=False)
        t_jax = jnp.asarray(t, dtype=jnp.float64)

        p = self.get_parameter_dict()

        strain, stress = self._simulate_laos_internal(t_jax, p, gamma_0, omega)
        stress_np = np.array(stress)
        _warn_if_nonfinite(stress_np, "laos")

        return np.array(strain), stress_np

    def extract_harmonics(
        self,
        stress: np.ndarray,
        n_points_per_cycle: int = 256,
    ) -> dict:
        """Extract Fourier harmonics from LAOS stress response.

        Args:
            stress: Stress array from simulate_laos
            n_points_per_cycle: Points per cycle

        Returns:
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

        # Ratios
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
        """
        p_values = dict(zip(self.parameters.keys(), params, strict=True))
        mode = test_mode if test_mode is not None else self._test_mode
        if mode is None:
            mode = "oscillation"

        # FL-001: Normalize aliases
        if mode == "saos":
            mode = "oscillation"

        X_jax = jnp.asarray(X, dtype=jnp.float64)

        # FL-009: Use sentinel pattern to avoid swallowing falsy values (e.g. 0.0)
        gamma_dot = kwargs.get("gamma_dot", _MISSING)
        if gamma_dot is _MISSING:
            gamma_dot = getattr(self, "_gamma_dot_applied", None)
        sigma_applied = kwargs.get("sigma_applied", _MISSING)
        if sigma_applied is _MISSING:
            sigma_applied = getattr(self, "_sigma_applied", None)
        # Same resolution as _predict_transient: kwarg, else the fit cache.
        sigma_0 = kwargs.get("sigma_0")
        if sigma_0 is None:
            sigma_0 = getattr(self, "_sigma_0", None)
        gamma_0 = kwargs.get("gamma_0", _MISSING)
        if gamma_0 is _MISSING:
            gamma_0 = getattr(self, "_gamma_0", None)
        omega = kwargs.get("omega", _MISSING)
        if omega is _MISSING:
            omega = getattr(self, "_omega_laos", None)

        if mode in ["steady_shear", "rotation", "flow_curve"]:
            return fluidity_local_steady_state(
                X_jax,
                p_values["G"],
                p_values["tau_y"],
                p_values["K"],
                p_values["n_flow"],
                p_values["f_eq"],
                p_values["f_inf"],
                p_values["theta"],
                p_values["a"],
                p_values["n_rejuv"],
            )
        elif mode == "oscillation":
            return self._predict_saos_jit(
                X_jax,
                p_values["G"],
                p_values["f_eq"],
            )
        elif mode in ["startup", "relaxation", "creep"]:
            return self._simulate_transient(
                X_jax,
                p_values,
                mode,
                gamma_dot,
                sigma_applied,
                sigma_0,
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
        """Predict based on fitted state."""
        X_jax = jnp.asarray(X, dtype=jnp.float64)
        p = self.get_parameter_dict()

        # Get test_mode from kwargs or instance attribute
        _kw_mode = kwargs.get("test_mode")
        test_mode = (
            _kw_mode if _kw_mode is not None else getattr(self, "_test_mode", None)
        )
        if test_mode is None:
            raise ValueError("test_mode must be specified for prediction")

        # FL-001: Normalize aliases
        if test_mode == "saos":
            test_mode = "oscillation"

        if test_mode in ["steady_shear", "rotation", "flow_curve"]:
            result = fluidity_local_steady_state(
                X_jax,
                p["G"],
                p["tau_y"],
                p["K"],
                p["n_flow"],
                p["f_eq"],
                p["f_inf"],
                p["theta"],
                p["a"],
                p["n_rejuv"],
            )
            return np.array(result)

        elif test_mode == "oscillation":
            result = self._predict_saos_jit(
                X_jax,
                p["G"],
                p["f_eq"],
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
            )

        elif test_mode == "laos":
            # Get gamma_0 and omega from kwargs or instance attributes
            gamma_0 = kwargs.get("gamma_0", self._gamma_0)
            omega = kwargs.get("omega", self._omega_laos)
            if gamma_0 is None or omega is None:
                raise ValueError("LAOS prediction requires gamma_0 and omega")
            _, stress = self._simulate_laos_internal(X_jax, p, gamma_0, omega)
            out = np.array(stress)
            _warn_if_nonfinite(out, "laos")
            return out

        return np.zeros_like(X)
