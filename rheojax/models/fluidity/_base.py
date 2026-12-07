"""Base class for Fluidity models.

Provides shared infrastructure for:
1. Parameter initialization for Local and Non-Local variants
2. Common parameter definitions for yield-stress fluid behavior
3. Shared methods for ODE/PDE integration with Diffrax
"""

from __future__ import annotations

import numpy as np

from rheojax.core.base import BaseModel
from rheojax.core.jax_config import safe_import_jax
from rheojax.core.parameters import ParameterSet
from rheojax.logging import get_logger

# Safe JAX import
jax, jnp = safe_import_jax()

# Module logger
logger = get_logger(__name__)


class FluidityBase(BaseModel):
    """Base class for Fluidity models for yield-stress fluids.

    Implements shared parameter management and trajectory storage
    for Local (0D) and Non-Local (1D) variants.

    The Fluidity model describes yield-stress fluids through a scalar
    fluidity field f(t) or f(y,t) that evolves via:
    - Aging (structural build-up) toward equilibrium fluidity f_eq
    - Rejuvenation (flow-induced breakdown) toward high-shear fluidity f_inf

    Attributes:
        parameters: ParameterSet containing model constants
    """

    def __init__(self):
        """Initialize Fluidity Base Model."""
        super().__init__()
        self._setup_parameters()

        # Internal storage for trajectories (for plotting/debugging)
        self._trajectory: dict[str, np.ndarray] | None = None

        # Protocol-specific inputs
        self._gamma_dot_applied: float | None = None
        self._sigma_applied: float | None = None
        self._gamma_0: float | None = None
        self._omega_laos: float | None = None

    def _setup_parameters(self):
        """Initialize ParameterSet with shared parameters."""
        self.parameters = ParameterSet()

        # --- Elastic/Viscoelastic Parameters ---

        # G: Elastic modulus (Pa)
        self.parameters.add(
            name="G",
            value=1e6,
            bounds=(1e3, 1e9),
            units="Pa",
            description="Elastic modulus",
        )

        # --- Yield Stress / Flow Curve Parameters (Herschel-Bulkley) ---

        # tau_y: Yield stress (Pa)
        self.parameters.add(
            name="tau_y",
            value=10.0,
            bounds=(1e-3, 1e6),
            units="Pa",
            description="Yield stress",
        )

        # K: Flow consistency (Pa·s^n)
        self.parameters.add(
            name="K",
            value=10.0,
            bounds=(1e-3, 1e6),
            units="Pa·s^n",
            description="Flow consistency (HB K parameter)",
        )

        # n_flow: Flow exponent (dimensionless)
        self.parameters.add(
            name="n_flow",
            value=0.5,
            bounds=(0.1, 2.0),
            units="dimensionless",
            description="Flow exponent (HB n parameter)",
        )

        # --- Fluidity Dynamics Parameters ---

        # f_eq: Equilibrium (low-shear) fluidity (1/(Pa·s))
        self.parameters.add(
            name="f_eq",
            value=1e-6,
            bounds=(1e-12, 1e-3),
            units="1/(Pa·s)",
            description="Equilibrium fluidity (aging limit)",
        )

        # f_inf: High-shear fluidity (1/(Pa·s))
        self.parameters.add(
            name="f_inf",
            value=1e-3,
            bounds=(1e-6, 1.0),
            units="1/(Pa·s)",
            description="High-shear fluidity (rejuvenation limit)",
        )

        # theta: Relaxation time / aging timescale (s)
        self.parameters.add(
            name="theta",
            value=10.0,
            bounds=(0.1, 1e4),
            units="s",
            description="Structural relaxation time (aging timescale)",
        )

        # a: Rejuvenation amplitude. Only truly dimensionless when
        # n_rejuv == 1; for general n_rejuv the units are s^(n_rejuv-1) so
        # that a*|gamma_dot|^n_rejuv matches df/dt's units of 1/(Pa*s^2).
        self.parameters.add(
            name="a",
            value=1.0,
            bounds=(0.0, 100.0),
            units="s^(n_rejuv-1)",
            description="Rejuvenation amplitude (dimensionless only at n_rejuv=1)",
        )

        # n_rejuv: Rejuvenation exponent (dimensionless)
        self.parameters.add(
            name="n_rejuv",
            value=1.0,
            bounds=(0.0, 2.0),
            units="dimensionless",
            description="Rejuvenation exponent",
        )

    def _init_hb_from_data(self, gamma_dot: np.ndarray, stress: np.ndarray) -> None:
        """Seed HB parameters (tau_y, K, n_flow) from flow-curve data.

        Estimates a Herschel-Bulkley fit ``σ = τ_y + K·γ̇^n`` directly
        from the data so the NLSQ optimizer starts close to the
        solution. Without this, the generic defaults are typically
        orders of magnitude away from real measurements and the
        optimizer terminates after a single step on the xtol criterion.

        - tau_y is taken as 90 % of the smallest measured stress
          (the low-rate plateau).
        - n_flow is estimated from the high-rate slope of
          log(σ - τ_y) vs log(γ̇).
        - K is back-solved at the highest reliable shear rate.

        All seeds are clipped to the parameter bounds.
        """
        gamma = np.abs(np.asarray(gamma_dot, dtype=float))
        sig = np.asarray(stress, dtype=float)

        if gamma.size == 0 or sig.size == 0:
            return

        # Sort by shear rate so the slope estimate is well-defined
        order = np.argsort(gamma)
        gamma_s = gamma[order]
        sig_s = sig[order]

        # Yield stress: low-rate plateau, slightly below the minimum
        # measured stress (so the residual at γ̇→0 is non-zero).
        sig_min = float(np.min(sig_s[sig_s > 0])) if np.any(sig_s > 0) else 1.0
        tau_y_seed = max(sig_min * 0.9, 1e-3)

        # Use the upper half of the (sorted) data to estimate the
        # high-rate slope without contamination from the plateau.
        n_pts = len(gamma_s)
        hi = max(n_pts // 2, 2)
        gamma_hi = gamma_s[-hi:]
        sig_hi = sig_s[-hi:]
        excess = sig_hi - tau_y_seed
        mask = (gamma_hi > 0) & (excess > 0)
        if np.count_nonzero(mask) >= 2:
            log_g = np.log(gamma_hi[mask])
            log_e = np.log(excess[mask])
            slope, intercept = np.polyfit(log_g, log_e, 1)
            n_seed = float(np.clip(slope, 0.1, 1.5))
            K_seed = float(np.exp(intercept))
        else:
            n_seed = 0.5
            K_seed = max((sig_s[-1] - tau_y_seed), 1.0) / max(
                gamma_s[-1] ** n_seed, 1e-6
            )

        # Clip seeds to bounds before applying so set_value() does not
        # raise on edge cases (e.g. data well below the lower bound).
        self.parameters.set_value("tau_y", self._clip_to_bounds("tau_y", tau_y_seed))
        self.parameters.set_value("K", self._clip_to_bounds("K", max(K_seed, 1e-3)))
        self.parameters.set_value("n_flow", self._clip_to_bounds("n_flow", n_seed))

    # Parameters that enter each protocol's dynamics, partitioned by role.
    # "identifiable": appear non-degenerately in the residual.
    # "product_degenerate": enter only through a product with another param
    #   (e.g. G*f in relaxation). Fitting both leaves a 1-parameter family.
    # "inactive": do not appear in the residual at all (Jacobian column = 0).
    _IDENTIFIABILITY = {
        "relaxation": {
            "identifiable": ("theta",),
            "product_degenerate": ("G", "f_eq", "f_inf"),  # only G*f identifiable
            "inactive": ("tau_y", "K", "n_flow", "a", "n_rejuv"),
        },
        "oscillation": {
            # SAOS path uses Maxwell(G, tau_eff=1/(G*f_eq)) — so G·f_eq sets tau,
            # but the high-freq plateau gives G independently → both identifiable.
            "identifiable": ("G", "f_eq"),
            "product_degenerate": (),
            "inactive": ("tau_y", "K", "n_flow", "f_inf", "theta", "a", "n_rejuv"),
        },
        "flow_curve": {
            "identifiable": ("tau_y", "K", "n_flow"),
            "product_degenerate": (),
            "inactive": ("G", "f_eq", "f_inf", "theta", "a", "n_rejuv"),
        },
        "startup": {
            # gamma_dot != 0 so G is identifiable (λG·γ̇ term breaks the scale).
            "identifiable": ("G", "f_eq", "f_inf", "theta", "a", "n_rejuv"),
            "product_degenerate": (),
            "inactive": ("tau_y", "K", "n_flow"),
        },
        "creep": {
            # γ(t) = σ/G + ∫σ·f dt: G enters only through the elastic offset
            # σ/G (weakly determined when early-time strain is not sampled).
            "identifiable": ("G", "f_eq", "f_inf", "theta", "a", "n_rejuv"),
            "product_degenerate": (),
            "inactive": ("tau_y", "K", "n_flow"),
        },
        "laos": {
            # Full ODE with time-varying gamma_dot → all dynamic params active.
            "identifiable": ("G", "f_eq", "f_inf", "theta", "a", "n_rejuv"),
            "product_degenerate": (),
            "inactive": ("tau_y", "K", "n_flow"),
        },
    }

    @classmethod
    def identifiability_check(
        cls, test_mode: str, verbose: bool = True
    ) -> dict[str, tuple[str, ...]]:
        """Report which parameters are identifiable for a given protocol.

        Fluidity models have protocol-dependent identifiability: relaxation
        alone cannot distinguish G from f (only the product G·f enters the ODE
        at γ̇=0), and flow-curve parameters (tau_y, K, n_flow) do not appear
        in any transient ODE. Fitting all 9 parameters to a single protocol
        will produce a high R² with physically meaningless parameter values.

        Args:
            test_mode: Protocol name ('relaxation', 'oscillation',
                'flow_curve', 'startup', 'creep', 'laos').
            verbose: If True, emit a logger.warning summarizing the issue.

        Returns:
            Dictionary with keys ``identifiable``, ``product_degenerate``,
            ``inactive`` mapping to tuples of parameter names. Degenerate
            groups share a one-parameter scale invariance (e.g. for
            relaxation only G·f_eq and G·f_inf are identifiable).

        Example:
            >>> from rheojax.models.fluidity import FluidityLocal
            >>> FluidityLocal.identifiability_check("relaxation")
            {'identifiable': ('theta',),
             'product_degenerate': ('G', 'f_eq', 'f_inf'),
             'inactive': ('tau_y', 'K', 'n_flow', 'a', 'n_rejuv')}
        """
        # Normalize aliases
        mode = "oscillation" if test_mode == "saos" else test_mode
        mode = "flow_curve" if mode in ("steady_shear", "rotation") else mode

        if mode not in cls._IDENTIFIABILITY:
            raise ValueError(
                f"Unknown test_mode '{test_mode}'. "
                f"Expected one of {sorted(cls._IDENTIFIABILITY)}."
            )

        report = cls._IDENTIFIABILITY[mode]

        if verbose:
            identifiable = report["identifiable"]
            degenerate = report["product_degenerate"]
            inactive = report["inactive"]
            lines = [
                f"Fluidity identifiability for test_mode='{mode}':",
                f"  Identifiable ({len(identifiable)}): "
                + (", ".join(identifiable) or "(none)"),
            ]
            if degenerate:
                lines.append(
                    f"  Product-degenerate ({len(degenerate)}): "
                    + ", ".join(degenerate)
                    + "  -- only their product(s) with G are identifiable"
                )
            if inactive:
                lines.append(
                    f"  Inactive ({len(inactive)}): "
                    + ", ".join(inactive)
                    + "  -- absent from this protocol's residual"
                )
            if degenerate or inactive:
                lines.append(
                    "  Fit only identifiable params; freeze others to "
                    "physical values or joint-fit a second protocol."
                )
            logger.warning("\n".join(lines))

        return report

    def get_initial_fluidity(self) -> float:
        """Get initial fluidity value (equilibrium).

        Returns:
            Initial fluidity f_0 = f_eq
        """
        f_eq = self.parameters.get_value("f_eq")
        return f_eq if f_eq is not None else 1e-6

    def get_parameter_dict(self) -> dict:
        """Get all parameters as a dictionary.

        Returns:
            Dictionary of parameter name -> value
        """
        return {k: self.parameters.get_value(k) for k in self.parameters.keys()}

    def _get_base_ode_args(self, params: dict | None = None) -> dict:
        """Build base args dictionary for ODE integration.

        Args:
            params: Optional parameter dictionary. If None, uses stored values.

        Returns:
            Dictionary with all parameters needed for ODE RHS.
        """
        if params is None:
            params = self.get_parameter_dict()

        return {
            "G": params["G"],
            "tau_y": params["tau_y"],
            "K": params["K"],
            "n_flow": params["n_flow"],
            "f_eq": params["f_eq"],
            "f_inf": params["f_inf"],
            "theta": params["theta"],
            "a": params["a"],
            "n_rejuv": params["n_rejuv"],
        }

    def _clip_to_bounds(self, name: str, value: float) -> float:
        """Clip a seed value to the named parameter's bounds.

        Shared by both flow-curve (Hershel-Bulkley) and SAOS seeding, which
        independently reimplemented this identical clamp before it was
        hoisted here (FluidityLocal and FluidityNonlocal both defined the
        same closure for G/f_eq seeding).
        """
        param = self.parameters[name]
        lo, hi = param.bounds if param.bounds else (None, None)
        lo_v = lo if lo is not None else -np.inf
        hi_v = hi if hi is not None else np.inf
        return float(np.clip(value, lo_v, hi_v))

    @staticmethod
    @jax.jit
    def _predict_saos_jit(
        omega: jnp.ndarray,
        G: float,
        f_eq: float,
        theta: float = 0.0,  # FL-005: dead parameter, kept for backward compatibility
    ) -> jnp.ndarray:
        """SAOS prediction using linear viscoelastic approximation.

        In the linear limit (small strain), the model behaves like a Maxwell
        model with effective relaxation time tau_eff = 1/(G*f_eq).

        G*(ω) = G * (iωτ) / (1 + iωτ)

        Shared by FluidityLocal and FluidityNonlocal (FL-010): both
        previously carried byte-identical copies of this function.

        FluidityLocal: exact linear response (f relaxes to f_eq at rest).
        FluidityNonlocal: f relaxes to f_loc(σ≈0) = 0 on the time scale θ,
        so this kernel is the response of the initial field f = f_eq and
        holds only while the test lasts much less than θ; at longer times
        the PDE gives an elastic solid, G' = G, G'' = 0. f_eq from a
        Nonlocal SAOS fit describes the initial field only.

        Note:
            theta parameter is unused (FL-005) but kept for backward
            compatibility with external callers.
        """
        del theta  # FL-005: explicitly unused
        # Effective relaxation time
        tau_eff = 1.0 / (G * f_eq + 1e-30)

        omega_tau = omega * tau_eff
        denom = 1.0 + omega_tau**2

        G_prime = G * omega_tau**2 / denom
        G_double_prime = G * omega_tau / denom

        return jnp.stack([G_prime, G_double_prime], axis=1)
