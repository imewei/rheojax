"""Maxwell viscoelastic model.

The Maxwell model consists of a spring (G0) and dashpot (eta) in series,
representing the simplest linear viscoelastic behavior with stress relaxation.

Theory:
    - Relaxation modulus: G(t) = G0 * exp(-t/tau) where tau = eta/G0
    - Complex modulus: G*(omega) = G0*(omega*tau)^2/(1+(omega*tau)^2) + i*G0*omega*tau/(1+(omega*tau)^2)
    - Creep compliance: J(t) = 1/G0 + t/eta
    - Steady shear viscosity: eta(gamma_dot) = eta (constant)

References:
    - Ferry, J. D. (1980). Viscoelastic properties of polymers.
    - Tschoegl, N. W. (1989). The phenomenological theory of linear viscoelastic behavior.
"""

from __future__ import annotations

from rheojax.core.jax_config import safe_import_jax

jax, jnp = safe_import_jax()


import numpy as np

from rheojax.core.base import BaseModel
from rheojax.core.data import RheoData
from rheojax.core.inventory import Protocol
from rheojax.core.parameters import ParameterSet
from rheojax.core.registry import ModelRegistry
from rheojax.core.test_modes import TestMode, detect_test_mode
from rheojax.logging import get_logger

# Module logger
logger = get_logger(__name__)


@ModelRegistry.register(
    "maxwell",
    protocols=[
        Protocol.RELAXATION,
        Protocol.CREEP,
        Protocol.OSCILLATION,
        Protocol.FLOW_CURVE,
    ],
)
class Maxwell(BaseModel):
    """Maxwell viscoelastic model (spring and dashpot in series).

    The Maxwell model is the simplest viscoelastic model, consisting of a linear
    spring (elastic modulus G0) in series with a linear dashpot (viscosity eta).

    Parameters:
        G0 (float): Elastic modulus in Pa, range [1e-3, 1e9], default 1e5
        eta (float): Viscosity in Pa·s, range [1e-6, 1e12], default 1e3

    Supported test modes:
        - Relaxation: Stress relaxation under constant strain
        - Creep: Strain development under constant stress
        - Oscillation: Small amplitude oscillatory shear (SAOS)
        - Rotation: Steady shear flow

    Example:
        >>> from rheojax.models.maxwell import Maxwell
        >>> from rheojax.core.data import RheoData
        >>> import jax.numpy as jnp
        >>>
        >>> # Create model
        >>> model = Maxwell()
        >>> model.parameters.set_value('G0', 1e5)
        >>> model.parameters.set_value('eta', 1e3)
        >>>
        >>> # Predict relaxation
        >>> t = jnp.linspace(0.01, 10, 100)
        >>> data = RheoData(x=t, y=jnp.zeros_like(t), domain='time')
        >>> G_t = model.predict(data)
    """

    flow_quantity = "stress"

    def __init__(self):
        """Initialize Maxwell model with default parameters."""
        super().__init__()

        # Define parameters with physical bounds
        self.parameters = ParameterSet()
        self.parameters.add(
            name="G0",
            value=1e5,
            bounds=(1e-3, 1e9),
            units="Pa",
            description="Elastic modulus",
        )
        self.parameters.add(
            name="eta",
            value=1e3,
            bounds=(1e-6, 1e12),
            units="Pa·s",
            description="Viscosity",
        )

        self.fitted_ = False
        self._relaxation_offset = 0.0
        self._test_mode = TestMode.RELAXATION  # Store test mode for model_function

    def bayesian_prior_factory(self, name: str, lower: float, upper: float):
        """Log-uniform default prior on G0 and eta over their bounds.

        Both bounds span 12 or more decades. A linear-uniform prior puts almost
        all its mass in the top decade, and NUTS started without a prior
        ``fit()`` can return values orders of magnitude off with R-hat near 1.

        Returns None (the shared default) for noise sites, for a parameter with
        a usable ``Parameter.prior`` dict, and for bounds that are negative,
        infinite or pinned. A zero lower bound is replaced by the registered
        one (1e-3 Pa, 1e-6 Pa·s). To restore the linear-uniform prior, set
        ``model.parameters.get(name).prior`` to
        ``{"type": "uniform", "low": lo, "high": hi}``.
        """
        if name not in ("G0", "eta"):
            return None
        import numpyro.distributions as dist

        from rheojax.core.numpyro_model_builder import prior_dict_to_dist

        # A dict the builder cannot parse would give the linear-uniform prior.
        spec = getattr(self.parameters.get(name), "prior", None)
        if isinstance(spec, dict) and prior_dict_to_dist(spec, dist) is not None:
            return None
        if lower == 0.0:  # log-uniform has no zero endpoint
            lower = {"G0": 1e-3, "eta": 1e-6}[name]
        # Same width tolerance the model builder uses to pin a parameter.
        if not (0.0 < lower < upper < np.inf) or upper - lower < 1e-10 * max(
            lower, 1.0
        ):
            return None
        return dist.LogUniform(float(lower), float(upper))

    def _fit(self, X, y, **kwargs):
        """Fit Maxwell model to data.

        Args:
            X: RheoData object or independent variable array
            y: Dependent variable array (if X is not RheoData)
            **kwargs: Additional fitting options

        Returns:
            self for method chaining
        """

        # Handle RheoData input
        def _to_array(values):
            arr = np.asarray(values)
            if np.iscomplexobj(arr):
                return arr.astype(np.complex128)
            return arr.astype(float)

        # Popped (not just read) so it isn't also present in **kwargs when
        # forwarded to _standard_nlsq_fit below, which takes test_mode as an
        # explicit keyword and would otherwise collide with it.
        supplied_mode = kwargs.pop("test_mode", None)

        if isinstance(X, RheoData):
            rheo_data = X
            x_np = np.asarray(rheo_data.x, dtype=float)
            y_np = _to_array(rheo_data.y)
            test_mode = rheo_data.test_mode
        else:
            x_np = np.asarray(X, dtype=float)
            y_np = _to_array(y)
            if supplied_mode is None and np.iscomplexobj(y_np):
                test_mode = TestMode.OSCILLATION
            else:
                test_mode = (
                    supplied_mode if supplied_mode is not None else TestMode.RELAXATION
                )

        if isinstance(test_mode, str):
            try:
                test_mode = TestMode[test_mode.upper()]
            except KeyError:
                test_mode = TestMode.RELAXATION

        # Store test mode for model_function
        self._test_mode = test_mode
        self._relaxation_offset = 0.0

        if test_mode == TestMode.RELAXATION:
            tail = max(3, y_np.size // 6)
            tail_vals = y_np[-tail:]
            offset = float(np.median(tail_vals))
            tail_noise = float(np.std(tail_vals))
            # Only treat the tail median as an instrument baseline (and
            # subtract it) when it is statistically indistinguishable
            # from zero relative to the tail's own noise floor. If the tail
            # carries a real, noise-exceeding offset, the observation window
            # simply hasn't fully relaxed (G(t)->0 is the documented model);
            # subtracting it would silently bias G0/eta, so leave the data
            # untouched and warn instead.
            noise_scale = tail_noise / np.sqrt(tail) if tail_noise > 0 else 0.0
            # A strictly positive, monotonically decaying tail is a deterministic
            # decay, not noise: its spread must not be read as a noise floor.
            tail_is_decay = bool(
                np.all(tail_vals > 0) and np.all(np.diff(tail_vals) <= 0)
            )
            offset_is_noise = (not tail_is_decay) and abs(offset) <= 3.0 * noise_scale
            if offset_is_noise:
                y_np = y_np - offset
                self._relaxation_offset = offset
                # Store in _last_fit_kwargs for Bayesian pipeline forwarding
                self._last_fit_kwargs["_relaxation_offset"] = offset
                logger.debug(
                    "Applied relaxation offset correction",
                    offset=offset,
                    tail_points=tail,
                )
            elif not tail_is_decay or abs(offset) > 1e-2 * float(np.max(np.abs(y_np))):
                # A clean monotone tail is not subtracted, but it still means
                # "not relaxed" unless it has decayed to <1% of the peak.
                logger.warning(
                    "Relaxation data tail has not decayed to zero within "
                    "noise; fitting G0*exp(-t/tau) without baseline "
                    "subtraction (data may not span the full decay).",
                    tail_median=offset,
                    tail_noise=tail_noise,
                )

        # Provide simple heuristics for relaxation data to improve deterministic fits
        if test_mode == TestMode.RELAXATION:
            init_success = self._initialize_relaxation_parameters(
                jnp.array(x_np), jnp.array(y_np)
            )
            logger.debug(
                "Relaxation parameter initialization",
                success=init_success,
                G0_init=self.parameters.get_value("G0"),
                eta_init=self.parameters.get_value("eta"),
            )

        # Create objective function with stateless predictions
        def model_fn(x, params):
            """Model function for optimization (stateless)."""
            G0, eta = params[0], params[1]
            # self._test_mode is set above, before this is invoked by the optimizer.
            tm = self._test_mode

            # Direct prediction based on test mode (stateless)
            if tm == TestMode.RELAXATION:
                return self._predict_relaxation(x, G0, eta)
            elif tm == TestMode.CREEP:
                return self._predict_creep(x, G0, eta)
            elif tm == TestMode.OSCILLATION:
                return self._predict_oscillation(x, G0, eta)
            elif tm in (TestMode.ROTATION, TestMode.FLOW_CURVE):
                return self._predict_rotation(x, G0, eta)
            else:
                raise ValueError(f"Unsupported test mode: {tm}")

        # Delegate objective build -> optimize -> validate -> fitted_ bookkeeping
        # to the shared pipeline (BaseModel._standard_nlsq_fit). test_mode is
        # already resolved above (incl. the relaxation baseline-offset
        # correction folded into y_np), so pass it explicitly rather than
        # letting _standard_nlsq_fit re-resolve it from raw X/y.
        self._standard_nlsq_fit(
            x_np,
            y_np,
            model_fn,
            test_mode=test_mode,
            normalize=True,
            **kwargs,
        )
        if test_mode == TestMode.RELAXATION:
            self._refit_if_stalled(x_np, y_np, model_fn, kwargs)
        return self

    def _refit_if_stalled(self, t, g, model_fn, kwargs) -> None:
        """Refit when a search over tau = eta/G0 halves the first cost.

        The first start uses the slope between two early points. Noise can make
        that unusable or far too steep, and the optimizer then stops where the
        model is flat and reports success. A coarse search cannot beat a real
        minimum, so only fits that missed one are run again. The factor of two
        keeps noise-level differences from moving a result.
        """
        first = self._nlsq_result
        first_success = self._fit_success  # restored together with the result
        stopped = "callback" in str(first.message)  # the user asked to stop
        if stopped or np.ndim(g) != 1 or np.iscomplexobj(g) or not np.max(t) > 0:
            return

        g0_param = self.parameters.get("G0")
        eta_param = self.parameters.get("eta")
        assert g0_param is not None and eta_param is not None, (
            "Maxwell model must define 'G0' and 'eta' parameters"
        )
        fitted = (
            self.parameters.get_value("G0"),
            self.parameters.get_value("eta"),
        )

        from rheojax.utils.optimization import create_least_squares_objective

        after = np.asarray(t) >= 0  # earlier samples cost the same for any fit
        x, y = jnp.asarray(t[after]), jnp.asarray(g[after])
        objective = create_least_squares_objective(
            model_fn,
            x,
            y,
            normalize=True,
            use_log_residuals=kwargs.get("use_log_residuals", False),
        )
        g0_bounds = g0_param.bounds or (1e-3, 1e9)
        eta_bounds = eta_param.bounds or (1e-6, 1e12)
        t_min = float(np.min(t[after]))

        def trial(tau):
            if g0_param.fixed:
                g0 = fitted[0]
            elif eta_param.fixed:
                g0 = fitted[1] / tau
            else:  # least-squares amplitude, shifted so it cannot underflow
                basis = jnp.exp(-(x - t_min) / tau)
                amplitude = jnp.dot(basis, y) / jnp.dot(basis, basis)
                g0 = amplitude * jnp.exp(jnp.minimum(t_min / tau, 700.0))
            g0 = jnp.clip(g0, *g0_bounds)
            eta = fitted[1] if eta_param.fixed else jnp.clip(g0 * tau, *eta_bounds)
            start = jnp.array([g0, eta])
            return jnp.sum(objective(start) ** 2), start

        taus = jnp.asarray(np.max(t) * np.logspace(-4, 3, 300))
        costs, starts = jax.lax.map(trial, taus)
        costs = np.where(np.isfinite(costs), costs, np.inf)
        best = int(np.argmin(costs))
        if not costs[best] < 0.5 * float(jnp.sum(objective(jnp.array(fitted)) ** 2)):
            return
        g0, eta = (float(value) for value in starts[best])

        try:
            # Together: a constraint may relate the two parameters.
            self.parameters.set_values([g0, eta])
            self._standard_nlsq_fit(
                t,
                g,
                model_fn,
                test_mode=self._test_mode,
                normalize=True,
                **{**kwargs, "use_multi_start": False},
            )
            if self._nlsq_result.fun < first.fun:
                return
        except (ValueError, RuntimeError) as exc:  # e.g. a custom constraint
            logger.debug("Relaxation refit rejected", error_message=str(exc))
        self._nlsq_result = first
        self._fit_success = first_success
        self.parameters.set_values(list(fitted))

    def _initialize_relaxation_parameters(self, X, y) -> bool:
        """Estimate G0 and eta from relaxation data for faster convergence."""
        try:
            t = np.asarray(X, dtype=float).ravel()
            g = np.asarray(y, dtype=float).ravel()
            if t.shape != g.shape or t.size < 3:
                logger.debug(
                    "Initialization skipped: insufficient data",
                    t_shape=t.shape,
                    g_shape=g.shape,
                )
                return False

            order = np.argsort(t)
            t_sorted = t[order]
            g_sorted = g[order]

            tail = max(3, t_sorted.size // 6)
            baseline = float(np.median(g_sorted[-tail:]))
            transient = g_sorted - baseline

            g0_param = self.parameters.get("G0")
            eta_param = self.parameters.get("eta")
            assert g0_param is not None and eta_param is not None, (
                "Maxwell model must define 'G0' and 'eta' parameters"
            )
            g0_bounds = g0_param.bounds or (1e-3, 1e9)
            eta_bounds = eta_param.bounds or (1e-6, 1e12)

            # Attempt to estimate parameters from the first two signal-dominant points
            positive_mask = transient > 0
            signal_floor = max(float(np.max(transient)), 1e-12) * 1e-3
            idx_candidates = np.where(positive_mask & (transient > signal_floor))[0]
            if idx_candidates.size < 2:
                idx_candidates = np.where(positive_mask)[0]
            if idx_candidates.size < 2:
                logger.debug(
                    "Initialization skipped: insufficient positive transient points",
                    n_candidates=idx_candidates.size,
                )
                return False

            i0, i1 = idx_candidates[0], idx_candidates[1]
            t0, t1 = t_sorted[i0], t_sorted[i1]
            y0, y1 = transient[i0], transient[i1]
            if not (y0 > 0 and y1 > 0 and t1 > t0 and y1 != y0):
                logger.debug(
                    "Initialization skipped: invalid transient values",
                    y0=y0,
                    y1=y1,
                    t0=t0,
                    t1=t1,
                )
                return False

            ratio = y1 / y0
            if ratio <= 0 or ratio < 1e-3:
                logger.debug(
                    "Initialization skipped: invalid decay ratio",
                    ratio=ratio,
                )
                return False
            with np.errstate(divide="ignore"):
                tau_estimate = -(t1 - t0) / np.log(ratio)
            if not (np.isfinite(tau_estimate) and tau_estimate > 0):
                logger.debug(
                    "Initialization skipped: invalid tau estimate",
                    tau_estimate=tau_estimate,
                )
                return False

            g0_estimate = float(y0 * np.exp(t0 / tau_estimate))
            g0_guess = float(np.clip(g0_estimate, g0_bounds[0], g0_bounds[1]))
            eta_guess = float(
                np.clip(g0_guess * tau_estimate, eta_bounds[0], eta_bounds[1])
            )

            self.parameters.set_value("G0", g0_guess)
            self.parameters.set_value("eta", eta_guess)
            logger.debug(
                "Maxwell relaxation initialization successful",
                G0=g0_guess,
                eta=eta_guess,
                tau_estimate=tau_estimate,
                baseline=baseline,
            )
            return True
        except Exception as exc:  # pragma: no cover - heuristic best effort
            logger.debug(
                "Maxwell relaxation initialization failed",
                error_type=type(exc).__name__,
                error_message=str(exc),
                exc_info=True,
            )
            return False

    def _predict(self, X, **kwargs):
        """Predict response based on input data.

        Args:
            X: RheoData object or independent variable array
            **kwargs: Additional arguments (ignored for Maxwell)

        Returns:
            Predicted values as JAX array
        """
        # Handle RheoData input
        if isinstance(X, RheoData):
            rheo_data = X
            test_mode = detect_test_mode(rheo_data)
            x_data = jnp.array(rheo_data.x)
        else:
            x_data = jnp.array(X)
            # Use test_mode from last fit if available, otherwise default to RELAXATION
            test_mode = getattr(self, "_test_mode", TestMode.RELAXATION)

        # Get parameter values
        G0 = self.parameters.get_value("G0")
        eta = self.parameters.get_value("eta")

        # Dispatch to appropriate prediction method
        if test_mode == TestMode.RELAXATION:
            return self._predict_relaxation(x_data, G0, eta) + getattr(
                self, "_relaxation_offset", 0.0
            )
        elif test_mode == TestMode.CREEP:
            return self._predict_creep(x_data, G0, eta)
        elif test_mode == TestMode.OSCILLATION:
            return self._predict_oscillation(x_data, G0, eta)
        elif test_mode in (TestMode.ROTATION, TestMode.FLOW_CURVE):
            return self._predict_rotation(x_data, G0, eta)
        else:
            raise ValueError(f"Unsupported test mode: {test_mode}")

    def model_function(self, X, params, test_mode=None, **kwargs):
        """Model function for Bayesian inference.

        This method is required by BayesianMixin for NumPyro NUTS sampling.
        It computes predictions given input X and a parameter array.

        CRITICAL: test_mode is now passed as parameter (NOT read from self._test_mode)
        to ensure correct posteriors in Bayesian inference (v0.4.0 fix).

        Args:
            X: Independent variable (time, frequency, or shear rate)
            params: Array of parameter values [G0, eta]
            test_mode: Explicit test mode for predictions. If None, falls back
                to self._test_mode for backward compatibility.

        Returns:
            Model predictions as JAX array
        """
        # Extract parameters from array
        G0 = params[0]
        eta = params[1]

        # Use explicit test_mode parameter (closure-captured in fit_bayesian)
        # Fall back to self._test_mode only for backward compatibility.
        # R5-JAX-009: This Python-level TestMode dispatch is safe ONLY because
        # `test_mode` is a concrete Python enum value captured at closure-build
        # time by BayesianMixin._build_numpyro_model().  It must NEVER be a
        # JAX tracer — passing a traced test_mode into model_function would
        # freeze one branch at trace time and silently produce wrong predictions.
        # All 20+ models share this pattern; enforce by keeping model_function
        # signatures as `test_mode: TestMode | str | None` (never jnp.ndarray).
        if test_mode is None:
            test_mode = getattr(self, "_test_mode", TestMode.RELAXATION)

        # Dispatch to appropriate prediction method.
        # Read offset from kwargs (forwarded by NUTS closure) if available,
        # otherwise fall back to self._ (correct when fit_bayesian follows
        # fit on the same data — the recommended workflow).
        _relaxation_offset = kwargs.get(
            "_relaxation_offset", getattr(self, "_relaxation_offset", 0.0)
        )

        if test_mode == TestMode.RELAXATION:
            return self._predict_relaxation(X, G0, eta) + _relaxation_offset
        elif test_mode == TestMode.CREEP:
            return self._predict_creep(X, G0, eta)
        elif test_mode == TestMode.OSCILLATION:
            return self._predict_oscillation(X, G0, eta)
        elif test_mode in (TestMode.ROTATION, TestMode.FLOW_CURVE):
            return self._predict_rotation(X, G0, eta)
        else:
            raise ValueError(f"Unsupported test mode: {test_mode}")

    @staticmethod
    @jax.jit
    def _predict_relaxation(t: jnp.ndarray, G0: float, eta: float) -> jnp.ndarray:
        """Predict relaxation modulus G(t).

        Theory: G(t) = G0 * exp(-t/tau) where tau = eta/G0

        Args:
            t: Time array (s)
            G0: Elastic modulus (Pa)
            eta: Viscosity (Pa·s)

        Returns:
            Relaxation modulus G(t) in Pa
        """
        # Step applied at t = 0: no response before onset (as GeneralizedMaxwell).
        tau = eta / G0  # Relaxation time
        return jnp.where(t < 0.0, 0.0, G0 * jnp.exp(-jnp.maximum(t, 0.0) / tau))

    @staticmethod
    @jax.jit
    def _predict_creep(t: jnp.ndarray, G0: float, eta: float) -> jnp.ndarray:
        """Predict creep compliance J(t).

        Theory: J(t) = 1/G0 + t/eta

        Args:
            t: Time array (s)
            G0: Elastic modulus (Pa)
            eta: Viscosity (Pa·s)

        Returns:
            Creep compliance J(t) in 1/Pa
        """
        # Step applied at t = 0: no response before onset (as GeneralizedMaxwell).
        return jnp.where(t < 0.0, 0.0, (1.0 / G0) + (t / eta))

    @staticmethod
    @jax.jit
    def _predict_oscillation(omega: jnp.ndarray, G0: float, eta: float) -> jnp.ndarray:
        """Predict complex modulus G*(omega).

        Theory:
            G'(omega) = G0 * (omega*tau)^2 / (1 + (omega*tau)^2)
            G''(omega) = G0 * omega*tau / (1 + (omega*tau)^2)
            G*(omega) = G'(omega) + i*G''(omega)

        Args:
            omega: Angular frequency array (rad/s)
            G0: Elastic modulus (Pa)
            eta: Viscosity (Pa·s)

        Returns:
            Complex modulus G*(omega) in Pa
        """
        tau = eta / G0  # Relaxation time
        omega_tau = omega * tau
        omega_tau_sq = omega_tau**2

        # Storage modulus G'
        G_prime = G0 * omega_tau_sq / (1.0 + omega_tau_sq)

        # Loss modulus G''
        G_double_prime = G0 * omega_tau / (1.0 + omega_tau_sq)

        # Complex modulus
        return G_prime + 1j * G_double_prime

    @staticmethod
    @jax.jit
    def _predict_rotation(gamma_dot: jnp.ndarray, G0: float, eta: float) -> jnp.ndarray:
        """Predict steady shear stress sigma(gamma_dot).

        Theory: sigma = eta * gamma_dot (Newtonian flow)

        Args:
            gamma_dot: Shear rate array (1/s)
            G0: Elastic modulus (Pa) - not used but kept for interface consistency
            eta: Viscosity (Pa·s)

        Returns:
            Shear stress in Pa
        """
        return eta * gamma_dot

    def get_relaxation_time(self) -> float:
        """Get characteristic relaxation time tau = eta/G0.

        Returns:
            Relaxation time in seconds
        """
        G0 = self.parameters.get_value("G0")
        eta = self.parameters.get_value("eta")
        if G0 is None or eta is None:
            raise ValueError(
                "Maxwell relaxation time requires 'G0' and 'eta' parameter values to be set"
            )
        return eta / G0

    def __repr__(self) -> str:
        """String representation of Maxwell model."""
        G0 = self.parameters.get_value("G0")
        eta = self.parameters.get_value("eta")
        tau = self.get_relaxation_time()
        return f"Maxwell(G0={G0:.2e} Pa, eta={eta:.2e} Pa·s, tau={tau:.2e} s)"


__all__ = ["Maxwell"]
