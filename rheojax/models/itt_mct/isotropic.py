"""ITT-MCT Isotropically Sheared Model (ISM).

The ISM is the full Mode-Coupling Theory with k-resolved correlators
and explicit structure factor S(k) dependence. It provides quantitative
predictions for dense colloidal suspensions.

Key differences from F₁₂ schematic:
- k-resolved correlator Φ(k,t) for each wave vector
- MCT vertex V(k,q) computed from S(k)
- More parameters but more quantitative predictions
- Requires structure factor input (Percus-Yevick or experimental)

Parameters
----------
phi : float
    Volume fraction (0.1 to 0.64 for hard spheres)
sigma_d : float
    Particle diameter (m)
D0 : float
    Bare diffusion coefficient (m²/s)
kBT : float
    Thermal energy (J)
n_k : int
    Number of k-grid points

References
----------
Fuchs M. & Cates M.E. (2009) J. Rheol. 53, 957
Brader J.M. et al. (2009) Proc. Natl. Acad. Sci. 106, 15186
"""

from __future__ import annotations

import warnings
from typing import Any, Literal

import numpy as np
import scipy.integrate
from scipy.optimize import nnls
from scipy.special import erf, erfcx

from rheojax.core.inventory import Protocol
from rheojax.core.jax_config import safe_import_jax
from rheojax.core.parameters import ParameterSet
from rheojax.core.registry import ModelRegistry
from rheojax.logging import get_logger
from rheojax.models.itt_mct._base import ITTMCTBase
from rheojax.models.itt_mct._kernels import extract_laos_harmonics
from rheojax.utils.structure_factor import (
    hard_sphere_properties,
    interpolate_sk,
    mct_vertex_isotropic,
    percus_yevick_sk,
)
from rheojax.utils.volterra_creep import creep_compliance_from_prony

jax, jnp = safe_import_jax()

logger = get_logger(__name__)


@ModelRegistry.register(
    "itt_mct_isotropic",
    protocols=[
        Protocol.FLOW_CURVE,
        Protocol.OSCILLATION,
        Protocol.STARTUP,
        Protocol.CREEP,
        Protocol.RELAXATION,
        Protocol.LAOS,
    ],
)
class ITTMCTIsotropic(ITTMCTBase):
    """ITT-MCT Isotropically Sheared Model with k-resolved correlators.

    The ISM computes density correlators Φ(k,t) for an array of wave vectors,
    using the static structure factor S(k) to compute the MCT memory kernel.

    The model can use:
    - Built-in Percus-Yevick S(k) for hard spheres (default)
    - User-provided S(k) data

    Parameters
    ----------
    phi : float, optional
        Volume fraction. If provided with Percus-Yevick, determines S(k).
    sk_source : {"percus_yevick", "user_provided"}, default "percus_yevick"
        Source of structure factor data
    k_data : np.ndarray, optional
        Wave vectors for user-provided S(k)
    sk_data : np.ndarray, optional
        Structure factor values for user-provided S(k)
    n_k : int, default 100
        Number of k-grid points
    integration_method : str, default "volterra"
        Integration method for memory kernel

    Attributes
    ----------
    k_grid : np.ndarray
        Wave vector array (1/m or dimensionless)
    S_k : np.ndarray
        Structure factor at k_grid points
    vertex : np.ndarray
        MCT vertex matrix V(k,q)

    Examples
    --------
    >>> # Using Percus-Yevick for hard spheres
    >>> model = ITTMCTIsotropic(phi=0.55)
    >>> model.get_glass_transition_info()
    {'is_glass': True, 'phi': 0.55, 'phi_mct': 0.516, ...}

    >>> # Using user-provided S(k)
    >>> model = ITTMCTIsotropic(
    ...     sk_source="user_provided",
    ...     k_data=k_experimental,
    ...     sk_data=sk_experimental
    ... )
    """

    # Constructor settings the forward reads; they key the fit reference.
    _fit_check_settings = (
        "n_prony_modes",
        "_sk_source",
        "_n_k",
        "_user_k_data",
        "_user_sk_data",
    )

    flow_quantity = "stress"

    def __init__(
        self,
        phi: float | None = None,
        sk_source: Literal["percus_yevick", "user_provided"] = "percus_yevick",
        k_data: np.ndarray | None = None,
        sk_data: np.ndarray | None = None,
        n_k: int = 100,
        integration_method: Literal["volterra", "history"] = "volterra",
        n_prony_modes: int = 10,
    ):
        """Initialize ISM model.

        Parameters
        ----------
        phi : float, optional
            Volume fraction for Percus-Yevick S(k)
        sk_source : str, default "percus_yevick"
            Source of structure factor
        k_data, sk_data : np.ndarray, optional
            User-provided structure factor data
        n_k : int, default 100
            Number of k-grid points
        integration_method : str, default "volterra"
            Integration method
        n_prony_modes : int, default 10
            Number of Prony modes
        """
        self._init_phi = phi
        self._sk_source = sk_source
        self._user_k_data = k_data
        self._user_sk_data = sk_data
        self._n_k = n_k

        super().__init__(
            integration_method=integration_method,
            n_prony_modes=n_prony_modes,
        )

        # Set phi if provided
        if phi is not None:
            self.parameters.set_value("phi", phi)

        # Initialize k-grid and S(k)
        self._initialize_structure_factor()

    def _setup_parameters(self) -> None:
        """Initialize ISM parameters."""
        self.parameters = ParameterSet()

        # Volume fraction / density
        self.parameters.add(
            name="phi",
            value=0.55,
            bounds=(0.1, 0.64),
            units="-",
            description="Volume fraction (glass at φ ≈ 0.516 for hard spheres)",
        )

        # Particle properties
        self.parameters.add(
            name="sigma_d",
            value=1e-6,
            bounds=(1e-9, 1e-3),
            units="m",
            description="Particle diameter",
        )

        # Dynamics
        self.parameters.add(
            name="D0",
            value=1e-12,
            bounds=(1e-18, 1e-6),
            units="m²/s",
            description="Bare short-time diffusion coefficient",
        )

        self.parameters.add(
            name="kBT",
            value=4.1e-21,  # 300K
            bounds=(1e-24, 1e-18),
            units="J",
            description="Thermal energy k_B T",
        )

        # Strain decorrelation
        self.parameters.add(
            name="gamma_c",
            value=0.1,
            bounds=(0.01, 0.5),
            units="-",
            description="Critical strain for cage breaking",
        )

    def _initialize_structure_factor(self) -> None:
        """Initialize k-grid and compute/interpolate S(k)."""
        phi = self.parameters.get_value("phi")
        sigma_d = self.parameters.get_value("sigma_d")

        assert phi is not None
        assert sigma_d is not None

        # Create k-grid (dimensionless, k*σ)
        # Cover range from 0.1 to 50 in k*σ (peak at ~7)
        self.k_grid = np.linspace(0.1, 50.0, self._n_k) / sigma_d

        if self._sk_source == "percus_yevick":
            self.S_k = percus_yevick_sk(self.k_grid, phi, sigma=sigma_d)
        elif self._sk_source == "user_provided":
            if self._user_k_data is None or self._user_sk_data is None:
                raise ValueError(
                    "Must provide k_data and sk_data for user_provided source"
                )
            self.S_k = interpolate_sk(
                self._user_k_data,
                self._user_sk_data,
                self.k_grid,
            )
        else:
            raise ValueError(f"Unknown sk_source: {self._sk_source}")

        # Compute MCT vertex
        self._compute_vertex()

        logger.debug(
            f"Initialized S(k) with {self._n_k} k-points, "
            f"S_max={self.S_k.max():.2f} at k={self.k_grid[self.S_k.argmax()]:.2f}"
        )

    def _compute_vertex(self) -> None:
        """Compute MCT vertex function V(k,q)."""
        phi = self.parameters.get_value("phi")
        sigma_d = self.parameters.get_value("sigma_d")

        assert phi is not None
        assert sigma_d is not None

        # R10-ISM-004: pass sigma=sigma_d so S(k) in the vertex uses the correct
        # physical particle diameter. Without this, percus_yevick_sk defaults to
        # sigma=1 (dimensionless) while k_grid is in physical units (1/m), causing
        # a dimensional mismatch that shifts the S(k) peak by orders of magnitude.
        #
        # Respect sk_source: for "user_provided", the vertex quadrature needs
        # S(k) at continuous p-values between |k-q| and k+q, so interpolate
        # from the user's own (k_data, sk_data) rather than silently falling
        # back to Percus-Yevick.
        if self._sk_source == "user_provided":
            assert self._user_k_data is not None
            assert self._user_sk_data is not None
            user_k_data, user_sk_data = self._user_k_data, self._user_sk_data

            def sk_func(k: np.ndarray) -> np.ndarray:
                return interpolate_sk(user_k_data, user_sk_data, k)
        else:

            def sk_func(k: np.ndarray) -> np.ndarray:
                return percus_yevick_sk(k, phi, sigma=sigma_d)

        self.vertex = mct_vertex_isotropic(
            self.k_grid,
            self.k_grid,
            phi,
            sk_func=sk_func,
        )

    def update_structure_factor(
        self,
        phi: float | None = None,
        k_data: np.ndarray | None = None,
        sk_data: np.ndarray | None = None,
    ) -> None:
        """Update structure factor (e.g., after parameter change).

        Parameters
        ----------
        phi : float, optional
            New volume fraction (for Percus-Yevick)
        k_data, sk_data : np.ndarray, optional
            New user-provided S(k) data
        """
        if phi is not None:
            self.parameters.set_value("phi", phi)

        if k_data is not None and sk_data is not None:
            self._user_k_data = k_data
            self._user_sk_data = sk_data
            self._sk_source = "user_provided"

        self._initialize_structure_factor()

    def _compute_equilibrium_correlator(
        self,
        t: jnp.ndarray,
        use_diffrax: bool | None = None,
    ) -> jnp.ndarray:
        """Compute equilibrium k-resolved correlator Φ(k,t) via Volterra ODE.

        use_diffrax is accepted for interface compatibility with
        ITTMCTBase; this model has no diffrax path and always uses scipy.

        Solves the MCT Volterra integral equation:

            dΦ(k,t)/dt + Γ(k)[Φ(k,t) + ∫₀ᵗ m(k,t-s) · dΦ(k,s)/ds ds] = 0

        with memory kernel m(k,t) = Σ_q V(k,q) · Φ(q,t)² using the
        precomputed vertex matrix self.vertex.

        The Volterra integral is converted to an ODE system via Prony
        decomposition with M auxiliary variables per k-mode:

            dΦ(k)/dt = -Γ(k) × [Φ(k) + Σᵢ Kᵢ(k)]
            m(k)     = Σ_q V(k,q) × Φ(q)²
            dKᵢ(k)/dt = -Kᵢ(k)/τᵢ + gᵢ × m(k) × dΦ(k)/dt

        State vector: [Φ(k₀),...,Φ(k_{N-1}), K₁(k₀),...,K₁(k_{N-1}),
                        ..., K_M(k₀),...,K_M(k_{N-1})]
        Total state size: N_k × (1 + N_prony)

        The ODE is solved in dimensionless units (σ=1, D₀=1, t̃=t·D₀/σ²)
        for numerical stability. The vertex is recomputed in dimensionless
        units to avoid the large magnitudes arising from physical k-units
        (1/m). Results are interpolated back to the requested physical time.

        Parameters
        ----------
        t : jnp.ndarray
            Time array in physical units (s)

        Returns
        -------
        jnp.ndarray
            Equilibrium correlator Φ(k,t) with shape (n_t, n_k)

        Notes
        -----
        The dimensionless vertex is computed from the dimensionless k-grid
        k̃ = k·σ_d, satisfying Ṽ(k̃,q̃) which avoids large physical-unit
        magnitudes. Bare dimensionless relaxation rates are Γ̃(k̃) = k̃²/S(k̃).

        Prony weights (g) are determined by NNLS fitting of a normalised
        exponential proxy for the memory kernel decay. The time constants
        (τ) are log-spaced from 0.1/Γ̃_max to max(2·t_max, 10/Γ̃_min).
        Fallback to equal weights gᵢ = 1/N if NNLS returns a zero solution.

        A fallback to bare-exponential correlators is used if solve_ivp
        fails, preserving backward-compatible qualitative behavior.

        References
        ----------
        Fuchs M. & Cates M.E. (2009) J. Rheol. 53, 957
        Götze W. (2009) "Complex Dynamics of Glass-Forming Liquids"
        """
        D0 = self.parameters.get_value("D0")
        sigma_d = self.parameters.get_value("sigma_d")
        phi = self.parameters.get_value("phi")

        assert D0 is not None
        assert sigma_d is not None
        assert phi is not None

        t_np = np.asarray(t, dtype=np.float64)
        n_k = len(self.k_grid)
        n_prony = self.n_prony_modes

        # ---------------------------------------------------------------
        # Dimensionless units: k̃ = k·σ_d, t̃ = t·D₀/σ_d²
        # Prevents the physical-unit vertex from causing overflow in the
        # ODE solver (physical V entries are O(10¹²) vs dimensionless O(1)).
        # ---------------------------------------------------------------
        k_dim = self.k_grid * sigma_d  # dimensionless wave vectors
        S_k_dim = self.S_k  # S(k) is dimensionless

        # Dimensionless bare relaxation rates Γ̃(k̃) = k̃² / S(k̃)
        Gamma_dim = k_dim**2 / np.maximum(S_k_dim, 1e-12)

        # Dimensionless vertex V̈(k̃,q̃): recomputed with σ=1 so entries are
        # O(1)–O(100), compatible with the ODE step-size constraints.
        # Respect sk_source: for "user_provided", interpolate the user's own
        # S(k) at the corresponding physical wave vector k = k̃/sigma_d
        # instead of silently falling back to Percus-Yevick.
        if self._sk_source == "user_provided":
            assert self._user_k_data is not None
            assert self._user_sk_data is not None
            user_k_data, user_sk_data = self._user_k_data, self._user_sk_data

            def sk_func_dim(k_arg):
                return interpolate_sk(user_k_data, user_sk_data, k_arg / sigma_d)
        else:

            def sk_func_dim(k_arg):
                return percus_yevick_sk(k_arg, phi, sigma=1.0)

        V_dim = mct_vertex_isotropic(k_dim, k_dim, phi, sk_func=sk_func_dim, sigma=1.0)

        # ---------------------------------------------------------------
        # Prony parameters: log-spaced τ covering requested time range
        # τ_min = 0.1/Γ̃_max  (shorter than fastest mode)
        # τ_max = max(2·t̃_req, 10/Γ̃_min)  (longer than slowest mode)
        # ---------------------------------------------------------------
        Gamma_min = max(float(Gamma_dim.min()), 1e-10)
        Gamma_max = max(float(Gamma_dim.max()), 1e-10)
        tau_min = max(0.1 / Gamma_max, 1e-10)

        # Physical t_max converted to dimensionless
        t_dim_max = float(np.max(t_np)) * D0 / sigma_d**2
        tau_max = max(t_dim_max * 2.0, 10.0 / Gamma_min)
        tau_max = max(tau_max, tau_min * 1e5)

        tau_arr = np.logspace(np.log10(tau_min), np.log10(tau_max), n_prony)

        # Prony weights via NNLS: fit normalised exponential proxy
        # Proxy: exp(-Γ_eff · t̃) where Γ_eff is the geometric-mean rate
        Gamma_eff = float(np.exp(0.5 * (np.log(Gamma_min) + np.log(Gamma_max))))
        n_fit_pts = max(50, 5 * n_prony)
        t_fit = np.logspace(np.log10(tau_min), np.log10(tau_max * 0.5), n_fit_pts)
        m_proxy = np.exp(-Gamma_eff * t_fit)
        A_fit = np.exp(-t_fit[:, None] / tau_arr[None, :])
        g_raw, _ = nnls(A_fit, m_proxy)
        g_sum = float(g_raw.sum())
        if g_sum < 1e-12:
            g_arr = np.ones(n_prony) / n_prony  # fallback: equal weights
        else:
            g_arr = g_raw / g_sum  # normalise: Σᵢ gᵢ = 1

        logger.debug(
            "ISM correlator: n_k=%d, n_prony=%d, tau=[%.2e, %.2e], g_nnz=%d/%d",
            n_k,
            n_prony,
            tau_arr[0],
            tau_arr[-1],
            int(np.count_nonzero(g_arr > 1e-14 * g_arr.max())),
            n_prony,
        )

        # ---------------------------------------------------------------
        # Volterra ODE system in dimensionless time
        # ---------------------------------------------------------------
        state_size = n_k * (1 + n_prony)

        def _volterra_rhs(t_var: float, y: np.ndarray) -> np.ndarray:
            """ODE right-hand side for k-resolved MCT Volterra equation."""
            phi_k = np.clip(y[:n_k], 0.0, 1.0)

            # Prony auxiliary variables: K[i, k], shape (n_prony, n_k)
            K_mat = y[n_k:].reshape(n_prony, n_k)
            K_sum = K_mat.sum(axis=0)  # (n_k,)

            # Memory kernel: m(k) = Σ_q V(k,q) · Φ(q)²
            m_k = V_dim @ (phi_k * phi_k)  # (n_k,)

            # Correlator evolution: dΦ/dt = -Γ̃(k) × [Φ(k) + Σᵢ Kᵢ(k)]
            dphi_dt = -Gamma_dim * (phi_k + K_sum)  # (n_k,)

            dy = np.empty(state_size)
            dy[:n_k] = dphi_dt

            # Prony mode evolution: dKᵢ/dt = -Kᵢ/τᵢ + gᵢ × m(k) × dΦ/dt
            for i in range(n_prony):
                offset = n_k * (1 + i)
                dy[offset : offset + n_k] = (
                    -K_mat[i] / tau_arr[i] + g_arr[i] * m_k * dphi_dt
                )

            return dy

        # Initial conditions: Φ(k, 0) = 1 (fully correlated), Kᵢ(k, 0) = 0
        y0 = np.zeros(state_size)
        y0[:n_k] = 1.0

        # Integration span in dimensionless time
        t_dim_end = max(t_dim_max * 1.001, tau_max * 1.01)

        # t_eval: convert physical time to dimensionless, restrict to (0, t_dim_end)
        t_eval_dim = t_np * (D0 / sigma_d**2)
        mask_positive = t_eval_dim > 0.0
        t_eval_valid = np.unique(
            np.clip(t_eval_dim[mask_positive], 0.0, t_dim_end * 0.9999)
        )
        if len(t_eval_valid) == 0:
            t_eval_valid = np.array([t_dim_end * 0.5])

        # Solve using Radau (L-stable implicit Runge-Kutta), appropriate for
        # stiff systems such as MCT near the glass transition.
        # Suppress overflow warnings from the numerical Jacobian estimation:
        # Radau uses finite differences to build the Jacobian matrix. For
        # large state values (e.g. the initial memory kernel at t≈0), the
        # finite-difference step can temporarily exceed the float64 range in
        # the "factor increase" heuristic. These overflows are benign —
        # the solver self-corrects on the next step.
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                sol = scipy.integrate.solve_ivp(
                    _volterra_rhs,
                    (0.0, t_dim_end),
                    y0,
                    method="Radau",
                    t_eval=t_eval_valid,
                    rtol=1e-5,
                    atol=1e-8,
                    dense_output=False,
                )
            solver_ok = sol.success
        except Exception as exc:
            logger.warning(
                "ISM Volterra ODE raised an exception (%s). "
                "Using bare-exponential fallback.",
                exc,
            )
            sol = None
            solver_ok = False

        if not solver_ok:
            msg = (
                getattr(sol, "message", "solver exception")
                if sol is not None
                else "solver exception"
            )
            logger.warning(
                "ISM Volterra solver did not converge (%s). "
                "Falling back to bare-exponential (Brownian) correlator. "
                "Increase n_prony_modes or check vertex for numerical issues.",
                msg,
            )
            # Fallback: bare Brownian dynamics (no MCT memory)
            Gamma_phys = self.k_grid**2 * D0 / np.maximum(S_k_dim, 1e-12)
            phi_fallback = np.exp(
                -t_np[:, None] * Gamma_phys[None, :]
            )  # shape (n_t, n_k)
            return jnp.array(phi_fallback)

        # ---------------------------------------------------------------
        # Reconstruct correlator on the full requested time grid
        # t=0 → Φ(k,0) = 1 by initial condition
        # t>0 → interpolate from ODE solution
        # ---------------------------------------------------------------
        phi_out = np.ones((len(t_np), n_k))

        if len(sol.t) > 0:
            for ik in range(n_k):
                phi_interp = np.interp(
                    t_eval_dim[mask_positive],
                    sol.t,
                    sol.y[ik],
                )
                phi_out[mask_positive, ik] = phi_interp

        phi_out = np.clip(phi_out, 0.0, 1.0)

        return jnp.array(phi_out)

    def _compute_nonergodicity_parameter(self, k: float) -> float:
        """Compute non-ergodicity parameter f(k) for glass state.

        Parameters
        ----------
        k : float
            Wave vector

        Returns
        -------
        float
            Non-ergodicity parameter f(k) ∈ [0, 1]
        """
        phi = self.parameters.get_value("phi")
        sigma_d = self.parameters.get_value("sigma_d")

        assert phi is not None
        assert sigma_d is not None

        # S(k) at this wave vector. Respect sk_source: reuse the
        # already-sourced self.S_k (Percus-Yevick or user-provided, set in
        # _initialize_structure_factor) rather than silently recomputing
        # Percus-Yevick regardless of sk_source. k is always an element of
        # self.k_grid here (see caller), so this is an exact lookup.
        S_k_val = float(interpolate_sk(self.k_grid, self.S_k, np.array([k]))[0])

        # Simplified f(k) estimate from MCT
        # f(k) ≈ 1 - 1/S(k)_max for k near peak
        phi_mct = 0.516
        if phi > phi_mct:
            # Glass: f(k) depends on distance from transition
            epsilon = (phi - phi_mct) / phi_mct
            f_k = 0.3 * S_k_val / self.S_k.max() * min(1.0, epsilon * 10)
        else:
            f_k = 0.0

        return float(f_k)

    def _compute_memory_kernel(
        self,
        phi_k: jnp.ndarray,
    ) -> jnp.ndarray:
        """Compute memory kernel from k-resolved correlator.

        Parameters
        ----------
        phi_k : jnp.ndarray
            Correlator values at each k

        Returns
        -------
        jnp.ndarray
            Memory kernel m(k) for each wave vector
        """
        # m(k) = Σ_q V(k,q) Φ(q) Φ(|k-q|)
        # Simplified: use precomputed vertex
        m_k = jnp.dot(self.vertex, phi_k * phi_k)
        return m_k

    def _memory_kernel_series(self, phi_t: jnp.ndarray) -> jnp.ndarray:
        """m(k*, t) at the representative k* = argmax S(k), from Φ of shape (n_t, n_k).

        Uses the stored physical-unit ``self.vertex``, not the dimensionless
        vertex of the correlator solve.
        """
        peak = int(np.argmax(self.S_k))
        return (phi_t**2) @ jnp.asarray(self.vertex)[peak]

    def initialize_prony_modes(
        self,
        t_max: float = 1000.0,
        n_points: int = 1000,
        use_diffrax: bool | None = None,
    ) -> None:
        """Fit a Prony series to the memory kernel at the S(k) peak.

        Warning
        -------
        The microscopic correlator behind these modes is **not quantitative**:
        the isotropic MCT vertex is misnormalised and the time solver cannot
        hold a non-zero (glass) plateau. Use the modes for diagnostics only.
        The model's predictions do not use them.

        Parameters
        ----------
        t_max : float, default 1000.0
            Maximum time for correlator computation
        n_points : int, default 1000
            Number of time points
        use_diffrax : bool, optional
            Accepted for interface compatibility; this model uses scipy.
        """
        warnings.warn(
            "ITTMCTIsotropic: the microscopic correlator is not quantitative "
            "(misnormalised MCT vertex; the solver cannot hold a glass). "
            "Do not use these Prony modes as physical results.",
            UserWarning,
            stacklevel=2,
        )
        super().initialize_prony_modes(t_max, n_points, use_diffrax)

    def get_prony_modes(self) -> tuple[np.ndarray, np.ndarray]:
        """Prony amplitudes and times of the memory kernel at the S(k) peak.

        Computes them on first use via :meth:`initialize_prony_modes`. The
        underlying microscopic correlator is **not quantitative** (see there).

        Returns
        -------
        g : np.ndarray
            Mode amplitudes
        tau : np.ndarray
            Mode relaxation times
        """
        return super().get_prony_modes()

    def get_glass_transition_info(self) -> dict[str, Any]:
        """Get information about the glass transition state.

        Returns
        -------
        dict
            Glass transition properties including:
            - is_glass: bool
            - phi: current volume fraction
            - phi_mct: MCT glass transition (≈0.516)
            - S_max: peak of S(k)
        """
        phi = self.parameters.get_value("phi")
        assert phi is not None
        properties = hard_sphere_properties(phi)
        return {
            "is_glass": properties["is_glassy"],
            "phi": phi,
            "phi_mct": 0.516,
            "phi_rcp": 0.64,
            "S_max": self.S_k.max(),
            "k_peak": self.k_grid[self.S_k.argmax()],
        }

    def get_sk_info(self) -> dict[str, Any]:
        """Get information about current S(k).

        Returns
        -------
        dict
            S(k) properties
        """
        return {
            "source": self._sk_source,
            "n_k": self._n_k,
            "k_range": (self.k_grid.min(), self.k_grid.max()),
            "S_max": self.S_k.max(),
            "S_max_position": self.k_grid[self.S_k.argmax()],
            "S_0": self.S_k[0],
        }

    # =========================================================================
    # Protocol Implementations
    # =========================================================================

    def _predict_flow_curve(
        self,
        gamma_dot: np.ndarray,
        **kwargs,
    ) -> np.ndarray:
        """Predict signed steady shear stress using Gaussian decorrelation.

        Each mode contributes the integral of its relaxation exponential
        multiplied by exp[-(gamma_dot*t/gamma_c)²]. The equilibrium mode
        produces symmetric one-sided yield limits. At exactly zero rate
        this function returns zero, the relaxed-state convention.
        """
        rates = np.asarray(gamma_dot, dtype=float)
        gamma_c = self.parameters.get_value("gamma_c")
        assert gamma_c is not None
        g, tau, plateau = self._relaxation_modulus_prony_modes()

        # Complete the square in each exponential's memory integral, using
        # erfcx to avoid overflow as the shear rate approaches zero.
        denominator = 2.0 * np.abs(rates[..., None]) * tau
        argument = np.divide(
            gamma_c,
            denominator,
            out=np.full_like(denominator, np.inf),
            where=denominator > 0.0,
        )
        transient = erfcx(argument) @ g
        return np.sign(rates) * (gamma_c * np.sqrt(np.pi) / 2.0) * (plateau + transient)

    def _predict_oscillation(
        self,
        omega: np.ndarray,
        return_components: bool = False,
        **kwargs,
    ) -> np.ndarray:
        """Predict linear viscoelastic moduli G*(ω) in closed form.

        The relaxation modulus G(t) is the exact Prony series
        ``G(t) = G_∞ + Σ gᵢ e^{-t/τᵢ}`` returned by
        ``_relaxation_modulus_prony_modes`` (the same modes the Volterra creep
        solver uses). For a Prony series the Fourier transform is closed-form:

            G*(ω) = G_∞ + Σ gᵢ · (iωτᵢ) / (1 + iωτᵢ),

        so ``G'(ω) = G_∞ + Σ gᵢ (ωτᵢ)²/(1+(ωτᵢ)²)`` and
        ``G''(ω) = Σ gᵢ ωτᵢ/(1+(ωτᵢ)²)``. This eliminates the truncation
        artefacts that plagued the earlier time-domain ``∫G(t)sin(ωt)dt`` (any
        finite t_max gave random low-frequency values for glasses with a
        plateau modulus) and guarantees Kramers-Kronig consistency with the
        creep compliance built from the same modes.

        Parameters
        ----------
        omega : np.ndarray
            Angular frequency (rad/s).
        return_components : bool, default False
            If True, return (G', G'') as shape (n, 2).

        Returns
        -------
        np.ndarray
            Complex modulus G* = G' + iG'' by default; (n, 2) array of
            (G', G'') if ``return_components=True``.
        """
        omega = np.asarray(omega, dtype=np.float64)
        g, tau, G_inf = self._relaxation_modulus_prony_modes()

        # G*(ω) = G_inf + Σ g_i · (iωτ_i) / (1 + iωτ_i),  shape (n_ω, n_modes).
        iwt = 1j * np.outer(omega, tau)
        G_star = G_inf + (g[None, :] * iwt / (1.0 + iwt)).sum(axis=-1)

        G_prime = np.real(G_star)
        G_double_prime = np.imag(G_star)
        if return_components:
            return np.column_stack([G_prime, G_double_prime])
        return G_prime + 1j * G_double_prime

    def _predict_startup(
        self,
        t: np.ndarray,
        gamma_dot: float = 1.0,
        **kwargs,
    ) -> np.ndarray:
        """Predict stress growth in startup flow.

        σ(t) = γ̇ ∫₀ᵗ G(s) h(γ̇s) ds with G(s) = G_∞ + Σ gᵢ e^{-s/τᵢ} the exact
        Prony modulus (``_relaxation_modulus_prony_modes``) and
        h(γ) = exp[-(γ/γ_c)²]. With a = |γ̇|/γ_c and bᵢ = 1/(2aτᵢ), completing
        the square integrates every mode in closed form:

            ∫₀ᵗ e^{-s/τ - a²s²} ds = √π/(2a) · [erfcx(b) - erfcx(at+b) e^{-(at)² - t/τ}],
            ∫₀ᵗ e^{-a²s²} ds = √π/(2a) · erf(at),

        so modes much faster than any time grid are resolved exactly, and
        σ(t→∞) reproduces ``_predict_flow_curve``.

        Parameters
        ----------
        t : np.ndarray
            Time array (s)
        gamma_dot : float, default 1.0
            Applied shear rate (1/s)

        Returns
        -------
        np.ndarray
            Stress response σ(t) (Pa)
        """
        # Startup begins at t = 0; earlier times carry the rest state σ = 0.
        t = np.clip(np.asarray(t, dtype=np.float64), 0.0, None)
        gamma_c = self.parameters.get_value("gamma_c")
        assert gamma_c is not None

        g, tau, G_inf = self._relaxation_modulus_prony_modes()
        a = abs(gamma_dot) / gamma_c
        if a == 0.0:
            return np.zeros_like(t)

        sqrt_pi = np.sqrt(np.pi)

        def phi(y: np.ndarray) -> np.ndarray:  # √π·y·erfcx(y) → 1 as y → ∞
            with np.errstate(invalid="ignore", over="ignore"):
                return np.where(y > 1e8, 1.0 - 0.5 / (y * y), sqrt_pi * y * erfcx(y))

        T = t[..., None]
        u = T / tau  # t/τ
        x = a * T  # γ̇t/γ_c
        w = x * x
        with np.errstate(divide="ignore", over="ignore"):
            b = 1.0 / (2.0 * a * tau)  # inf for subnormal rates; phi(inf) = 1
        # Closed form rewritten with τ·φ(·) so √π/(2a) never appears and a
        # subnormal rate cannot overflow; x/b = 2a²τt.
        closed = tau * (
            phi(b) - phi(x + b) / (1.0 + 2.0 * a * a * tau * T) * np.exp(-(w + u))
        )
        # For u, w ≤ 0.1 the bracket cancels to O(u); use the double Taylor series
        # ∫₀ᵗ e^{-s/τ - a²s²} ds = t Σ (-u)^m (-w)^n / (m! n! (m + 2n + 1)).
        k = np.arange(11)
        fact = np.cumprod(np.concatenate([[1.0], k[1:]]))
        coef = 1.0 / (np.outer(fact, fact) * (k[:, None] + 2 * k[None, :] + 1))
        series = T * np.einsum(
            "...i,ij,...j->...",
            (-u)[..., None] ** k,
            coef,
            (-w)[..., None] ** k,
        )
        small = (u <= 0.1) & (w <= 0.1)
        mode_int = np.where(small, series, closed)

        # Plateau: ∫₀ᵗ e^{-a²s²} ds = t·√π erf(x)/(2x), series below x = 1e-3.
        xt = a * t
        with np.errstate(divide="ignore", invalid="ignore"):
            plateau = np.where(
                xt > 1e-3,
                sqrt_pi * erf(xt) / (2.0 * xt),
                1.0 - xt * xt / 3.0 + xt**4 / 10.0,
            )
        return gamma_dot * (G_inf * t * plateau + mode_int @ g)

    def _relaxation_modulus_prony_modes(
        self,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Exact Prony decomposition of the linear relaxation modulus G(t).

        The shear modulus is the MCT k-integral of the squared correlator,

            G(t) = G_pref · ∫ dq q⁴ S(q)² Φ_q(t)²,

        using the same equilibrium correlator proxy as the oscillation, flow
        and startup methods: Φ_q(t) = e^{-t/τ_q} (fluid) or
        Φ_q(t) = f_q + (1-f_q) e^{-t/τ_q} (glass). Squaring expands into a
        finite sum of exponentials, so G(t) is *exactly* a Prony series

            G(t) = G_∞ + Σ_k a_k e^{-t/τ_q,k} + Σ_k b_k e^{-2t/τ_q,k},

        with the trapezoidal q-quadrature weights folded into the amplitudes.
        Returning these modes lets the creep solver invert the Volterra
        identity exactly (see ``creep_compliance_from_prony``) and guarantees
        J(t) is the convolution-inverse of the very G(t) whose Fourier
        transform gives G*(ω).

        Returns
        -------
        g : np.ndarray
            Prony amplitudes a_k, b_k (Pa).
        tau : np.ndarray
            Corresponding relaxation times τ_q,k and τ_q,k/2 (s).
        G_inf : float
            Equilibrium plateau modulus (Pa); 0 for a fluid.
        """
        D0 = self.parameters.get_value("D0")
        kBT = self.parameters.get_value("kBT")
        sigma_d = self.parameters.get_value("sigma_d")

        assert D0 is not None
        assert kBT is not None
        assert sigma_d is not None

        # Bare relaxation times τ_q = S(q) / (q² D₀) and the MCT prefactor.
        Gamma_k = self.k_grid**2 * D0 / self.S_k
        tau_k = 1.0 / np.maximum(Gamma_k, 1e-30)
        q_grid = self.k_grid * sigma_d
        G_prefactor = kBT / (60.0 * np.pi**2 * sigma_d**3)

        info = self.get_glass_transition_info()
        is_glass = info["is_glass"]
        if is_glass:
            f_k = np.array(
                [self._compute_nonergodicity_parameter(k) for k in self.k_grid]
            )
        else:
            f_k = np.zeros(len(self.k_grid))

        # Trapezoidal quadrature weights w_q so that ∫ f dq ≈ Σ_q w_q f_q.
        w_q = np.empty_like(q_grid)
        w_q[0] = 0.5 * (q_grid[1] - q_grid[0])
        w_q[-1] = 0.5 * (q_grid[-1] - q_grid[-2])
        w_q[1:-1] = 0.5 * (q_grid[2:] - q_grid[:-2])

        # Per-q modulus weight: G_pref · w_q · q⁴ S(q)².
        c_q = G_prefactor * w_q * q_grid**4 * self.S_k**2

        # Φ² = f² + 2f(1-f) e^{-t/τ} + (1-f)² e^{-2t/τ}.
        G_inf = float(np.sum(c_q * f_k**2))  # constant (plateau) term
        a_k = c_q * 2.0 * f_k * (1.0 - f_k)  # e^{-t/τ_q}
        b_k = c_q * (1.0 - f_k) ** 2  # e^{-2t/τ_q}

        g = np.concatenate([a_k, b_k])
        tau = np.concatenate([tau_k, 0.5 * tau_k])

        # Drop negligible / non-positive amplitudes for a leaner ODE system.
        keep = (
            g > (g.max() * 1e-12) if g.size and g.max() > 0 else np.zeros_like(g, bool)
        )
        return g[keep], tau[keep], G_inf

    def _predict_creep(
        self,
        t: np.ndarray,
        sigma_applied: float = 1.0,
        **kwargs,
    ) -> np.ndarray:
        """Predict creep compliance J(t) by inverting the LVE Volterra identity.

        Creep compliance and the relaxation modulus obey the linear-response
        convolution identity

            ∫₀ᵗ G(t - s) · J(s) ds = t,

        a Volterra integral equation of the first kind. The modulus G(t) is the
        exact Prony series of the MCT k-integral (see
        ``_relaxation_modulus_prony_modes``); the identity is then inverted
        exactly through the history-state ODE system in
        ``creep_compliance_from_prony``. The instantaneous compliance
        J(0⁺) = 1/G(0), the glass plateau J(∞) = 1/G_∞, and the fluid viscous
        branch J(t) → t/η all emerge directly from G(t) rather than being
        prescribed by separate heuristics.

        Parameters
        ----------
        t : np.ndarray
            Time array (s).
        sigma_applied : float, default 1.0
            Applied stress (Pa). Linear-regime compliance is
            stress-independent; this argument is accepted for API symmetry and
            does not scale J(t).

        Returns
        -------
        np.ndarray
            Creep compliance J(t) (1/Pa).
        """
        t = np.asarray(t, dtype=np.float64)

        g, tau, G_inf = self._relaxation_modulus_prony_modes()
        if g.size == 0:
            # Degenerate (no relaxation modes): purely elastic plateau.
            G0 = max(G_inf, 1e-30)
            return np.full_like(t, 1.0 / G0)

        # creep_compliance_from_prony requires a strictly increasing, non-negative
        # grid. Solve on the sorted unique times, then map back to the request.
        t_clamped = np.clip(t, 0.0, None)
        t_sorted, inverse = np.unique(t_clamped, return_inverse=True)
        J_sorted = creep_compliance_from_prony(t_sorted, g, tau, G_inf=G_inf)
        return J_sorted[inverse]

    def _predict_relaxation(
        self,
        t: np.ndarray,
        gamma_pre: float = 0.01,
        **kwargs,
    ) -> np.ndarray:
        """Predict stress relaxation after flow cessation.

        Parameters
        ----------
        t : np.ndarray
            Time array (s)
        gamma_pre : float
            Pre-shear strain

        Returns
        -------
        np.ndarray
            Relaxing stress σ(t) (Pa)
        """
        t = np.asarray(t)

        D0 = self.parameters.get_value("D0")
        kBT = self.parameters.get_value("kBT")
        sigma_d = self.parameters.get_value("sigma_d")
        gamma_c = self.parameters.get_value("gamma_c")

        assert D0 is not None
        assert kBT is not None
        assert sigma_d is not None
        assert gamma_c is not None

        Gamma_k = self.k_grid**2 * D0 / self.S_k

        # Dimensionless wavevector q = k·σ_d and MCT prefactor.
        q_grid = self.k_grid * sigma_d
        G_prefactor = kBT / (60.0 * np.pi**2 * sigma_d**3)

        h_pre = np.exp(-((gamma_pre / gamma_c) ** 2))

        sigma = np.zeros_like(t)

        # R11-ISM-001: TODO — Vectorize over (t, k) dimensions using jnp broadcasting
        # for better performance. Current double Python loop is O(n_t * n_k).
        for i, t_val in enumerate(t):
            stress_k = np.zeros(len(self.k_grid))

            for j, k in enumerate(self.k_grid):
                tau_k = 1.0 / Gamma_k[j]
                f_k = self._compute_nonergodicity_parameter(k)

                # Relaxing correlator
                phi_t = f_k + (1 - f_k) * np.exp(-t_val / tau_k)
                phi_t *= h_pre

                # Dimensionless integrand: q⁴ S(q)² Φ²
                G_k = q_grid[j] ** 4 * self.S_k[j] ** 2
                stress_k[j] = G_k * phi_t * phi_t

            # ∫ dq q⁴ S² Φ²  with q_grid as integration variable
            sigma[i] = G_prefactor * gamma_pre * np.trapezoid(stress_k, q_grid)

        return sigma

    def _predict_laos(
        self,
        t: np.ndarray,
        gamma_0: float = 0.1,
        omega: float = 1.0,
        **kwargs,
    ) -> np.ndarray:
        """Predict LAOS stress response (integral-through-transients form).

        σ(t) = ∫₀ᵗ γ̇(t') h(γ(t) - γ(t')) G(t - t') dt',   γ(t) = γ₀ sin(ωt)

        with G(s) the exact Prony relaxation modulus (same functional as
        startup/relaxation) and h(Δγ) = exp[-(Δγ/γ_c)²] the strain
        decorrelation accumulated since t'. The decorrelation depends on the
        strain accumulated since t', not on the instantaneous strain γ(t):
        the latter would damp the stress to ~0 at every strain-amplitude
        turning point for γ₀ >> γ_c and contradict the flow curve.
        Startup from rest (γ(0) = 0), so early cycles include the transient.

        Parameters
        ----------
        t : np.ndarray
            Time array (s)
        gamma_0 : float
            Strain amplitude
        omega : float
            Angular frequency (rad/s)

        Returns
        -------
        np.ndarray
            Stress response σ(t) (Pa)
        """
        t = np.asarray(t, dtype=float)
        if t.ndim == 2 and t.shape[0] == 2:
            t = t[0]  # stacked [time, strain]: the time row drives the model
        gamma_c = self.parameters.get_value("gamma_c")
        assert gamma_c is not None

        g, tau, G_inf = self._relaxation_modulus_prony_modes()

        t_max_val = float(np.max(t))
        if t_max_val <= 0.0:
            return np.zeros_like(t)

        # Resolve >= 64 points per forcing period (and the requested grid),
        # capped for the O(n^2) memory-kernel sum.
        n_periods = t_max_val * abs(omega) / (2.0 * np.pi)
        n_fine = int(min(max(2 * len(t), 64 * np.ceil(n_periods) + 1, 500), 4000))
        t_fine = np.linspace(0.0, t_max_val, n_fine)
        dt = t_fine[1] - t_fine[0]
        if abs(omega) * dt > 2.0 * np.pi / 16.0:
            warnings.warn(
                "ITT-MCT LAOS: fewer than 16 points per period on the internal "
                f"grid (n_fine capped at {n_fine}); stress is under-resolved.",
                RuntimeWarning,
                stacklevel=2,
            )

        # The strain decorrelation h = exp[-(dgamma/gamma_c)^2] varies on the
        # scale gamma_c; the per-step strain increment must resolve it.
        if abs(gamma_0) * abs(omega) * dt > gamma_c / 4.0:
            warnings.warn(
                "ITT-MCT LAOS: strain increment per internal grid step "
                f"(gamma_0*omega*dt = {abs(gamma_0) * abs(omega) * dt:.3g}) exceeds "
                f"gamma_c/4 = {gamma_c / 4.0:.3g}; the strain-decorrelation "
                f"kernel is under-resolved (n_fine capped at {n_fine}). Reduce "
                "gamma_0, the number of periods, or t_max.",
                RuntimeWarning,
                stacklevel=2,
            )

        # Cell-integrated memory kernel (product integration): the Prony times
        # can be << dt, so G must be integrated exactly over each lag cell
        # [(m-1/2)dt, (m+1/2)dt] rather than sampled at the lag nodes.
        def G_int(s: np.ndarray) -> np.ndarray:  # ∫₀ˢ G(s') ds'
            return G_inf * s + (g * tau * (1.0 - np.exp(-s[:, None] / tau))).sum(axis=1)

        m_idx = np.arange(n_fine)
        W = G_int((m_idx + 0.5) * dt) - G_int(np.maximum(m_idx - 0.5, 0.0) * dt)

        gamma_f = gamma_0 * np.sin(omega * t_fine)
        gdot_f = gamma_0 * omega * np.cos(omega * t_fine)

        sigma_f = np.zeros(n_fine)
        for i in range(1, n_fine):
            dgam = gamma_f[i] - gamma_f[: i + 1]
            F = gdot_f[: i + 1] * np.exp(-((dgam / gamma_c) ** 2))
            w = W[i::-1].copy()  # w[j] = W[i-j]
            # t' = 0 cell is only half a cell wide: lag [(i-1/2)dt, i dt]
            w[0] = G_int(np.array([i * dt]))[0] - G_int(np.array([(i - 0.5) * dt]))[0]
            sigma_f[i] = np.dot(w, F)

        return np.interp(t, t_fine, sigma_f)

    def get_laos_harmonics(
        self,
        t: np.ndarray,
        gamma_0: float = 0.1,
        omega: float = 1.0,
        n_harmonics: int = 5,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract Fourier harmonics from LAOS response.

        Parameters
        ----------
        t : np.ndarray
            Time array covering at least one full period
        gamma_0 : float
            Strain amplitude
        omega : float
            Angular frequency
        n_harmonics : int, default 5
            Number of odd harmonics to extract

        Returns
        -------
        sigma_prime_n : np.ndarray
            In-phase coefficients [sigma'_1, sigma'_3, sigma'_5, ...]
        sigma_double_prime_n : np.ndarray
            Out-of-phase coefficients [sigma''_1, sigma''_3, sigma''_5, ...]
        """
        # Compute LAOS response
        sigma = self._predict_laos(t, gamma_0=gamma_0, omega=omega)

        # Extract harmonics
        sigma_prime, sigma_double_prime = extract_laos_harmonics(
            jnp.array(t),
            jnp.array(sigma),
            omega,
            n_harmonics=n_harmonics,
        )

        return np.array(sigma_prime), np.array(sigma_double_prime)

    def model_function(
        self,
        X: np.ndarray,
        params: np.ndarray,
        test_mode: str | None = None,
        **kwargs,
    ) -> np.ndarray:
        """Static model function for Bayesian inference.

        NOTE: Bayesian inference is not yet supported for ITT-MCT Isotropic models.
        The ISM kernel requires full k-grid integration and Prony decomposition for
        each MCMC sample, making NUTS sampling computationally prohibitive.

        Use NLSQ fitting with bootstrap resampling for uncertainty quantification.

        Raises
        ------
        NotImplementedError
            Always raised - Bayesian inference not supported for ITT-MCT Isotropic models
        """
        raise NotImplementedError(
            "Bayesian inference is not yet supported for ITT-MCT Isotropic models. "
            "The ISM kernel requires k-grid integration per MCMC sample, making "
            "NUTS sampling computationally prohibitive. "
            "Use NLSQ fitting with bootstrap resampling for uncertainty quantification."
        )

    def __repr__(self) -> str:
        """Return string representation."""
        info = self.get_glass_transition_info()
        state = "glass" if info["is_glass"] else "fluid"
        return (
            f"ITTMCTIsotropic("
            f"φ={info['phi']:.3f} [{state}], "
            f"n_k={self._n_k}, "
            f"sk_source='{self._sk_source}')"
        )
