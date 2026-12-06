"""Initializer for FractionalBurgers model from oscillation data.

Model equation (in compliance):
    J*(ω) = J_g + (iω)^(-α) / (η_1 Γ(1-α)) + J_k / (1 + (iωτ_k)^α)
    G*(ω) = 1 / J*(ω)

The model is a liquid (1/(i omega eta_1) flow term), so the identifiable
regimes are read from the measured compliance J* = 1/G*:
    - eta1: terminal flow, -1 / (omega Im J*) at the lowest frequency
    - Jg: Re J* at the highest frequency
    - Jk: Re J* at the lowest frequency minus Jg (the flow term is imaginary)
    - tau_k: 1/omega where Re J* - Jg = Jk/2 (exact for any alpha)
    - alpha: from the log-slope of Re J* - Jg at that point
    - Jg, Jk refined for the part of the transition outside the sweep
When only |G*| is available, or a regime lies outside the sweep, the
plateau/slope heuristics are used for the affected parameters.
"""

from __future__ import annotations

import numpy as np

from rheojax.logging import get_logger
from rheojax.utils.initialization.base import BaseInitializer, log_crossing

logger = get_logger(__name__)


class FractionalBurgersInitializer(BaseInitializer):
    """Smart initialization for FractionalBurgers from oscillation data."""

    def _estimate_parameters(self, features: dict) -> dict:
        """Estimate FractionalBurgers parameters from frequency features.

        Parameters
        ----------
        features : dict
            Frequency features with low_plateau, high_plateau, omega_mid, alpha_estimate

        Returns
        -------
        dict
            Estimated parameters: Jg, eta1, Jk, alpha, tau_k
        """
        logger.debug(
            "Estimating FractionalBurgers parameters",
            model="FractionalBurgers",
            low_plateau=features["low_plateau"],
            high_plateau=features["high_plateau"],
            omega_mid=features["omega_mid"],
            alpha_estimate=features["alpha_estimate"],
        )

        epsilon = 1e-12

        # Jg: glassy compliance from 1/high_plateau
        Jg_init = 1.0 / max(features["high_plateau"], epsilon)
        logger.debug(
            "Estimated glassy compliance Jg",
            model="FractionalBurgers",
            Jg=Jg_init,
        )

        # Jk: Kelvin compliance from compliance difference
        Jk_init = (1.0 / max(features["low_plateau"], epsilon)) - Jg_init
        Jk_init = max(Jk_init, epsilon)
        logger.debug(
            "Estimated Kelvin compliance Jk",
            model="FractionalBurgers",
            Jk=Jk_init,
        )

        # eta1: viscosity from low-frequency behavior
        # Approximate omega_low as omega_mid / 10
        omega_low = features["omega_mid"] / 10.0
        eta1_init = max(features["low_plateau"] / (omega_low + epsilon), epsilon)
        logger.debug(
            "Estimated viscosity eta1",
            model="FractionalBurgers",
            eta1=eta1_init,
            omega_low=omega_low,
        )

        # tau_k: from transition frequency
        tau_k_init = 1.0 / (features["omega_mid"] + epsilon)
        logger.debug(
            "Estimated characteristic time tau_k",
            model="FractionalBurgers",
            tau_k=tau_k_init,
        )

        # alpha: from slope or default to 0.5
        if 0.01 <= features["alpha_estimate"] <= 0.99:
            alpha_init = features["alpha_estimate"]
            logger.debug(
                "Using estimated alpha from slope",
                model="FractionalBurgers",
                alpha=alpha_init,
            )
        else:
            alpha_init = 0.5
            logger.debug(
                "Alpha estimate out of range, using default",
                model="FractionalBurgers",
                alpha=alpha_init,
                original_estimate=features["alpha_estimate"],
            )

        estimated = {
            "Jg": Jg_init,
            "eta1": eta1_init,
            "Jk": Jk_init,
            "alpha": alpha_init,
            "tau_k": tau_k_init,
        }
        estimated.update(self._compliance_estimates(features))
        return estimated

    @staticmethod
    def _compliance_estimates(features: dict) -> dict:
        """Estimates from the complex compliance J* = 1/G* (empty if unavailable).

        Re J* = Jg + Jk Re f(omega tau_k), f(u) = 1/(1 + (iu)^alpha), carries no
        flow term.  Re f(1) = 1/2 and d ln Re f / d ln u at u = 1 is
        -alpha / (2 cos^2(alpha pi/4)), so tau_k and alpha follow from the
        half-height point; the end-of-sweep values of Re f then correct Jg and
        Jk for a transition that is not complete inside the sweep.
        """
        G = features.get("G_complex")
        if G is None:
            return {}
        omega = np.asarray(features["omega"], dtype=np.float64)
        order = np.argsort(omega)
        omega, J = omega[order], 1.0 / np.asarray(G)[order]
        if not np.all(np.isfinite(J)) or omega.size < 4:
            return {}
        out: dict = {}
        if J[0].imag < 0.0:
            out["eta1"] = -1.0 / (omega[0] * J[0].imag)
        Jr = J.real
        Jg, Jk = Jr[-1], Jr[0] - Jr[-1]
        if Jg <= 0.0 or Jk <= 0.0:
            return out
        log_w = np.log(omega)
        alpha_grid = np.linspace(0.05, 0.95, 181)
        slope_grid = -alpha_grid / (2.0 * np.cos(alpha_grid * np.pi / 4.0) ** 2)
        found = None
        for _ in range(30):
            # ~0 at the last point (where Jg starts); only the neighbourhood
            # of omega_c enters the slope.
            excess = Jr - Jg
            omega_c = log_crossing(omega, excess, 0.5 * Jk)
            if omega_c is None:
                break
            slope = np.interp(
                np.log(omega_c),
                log_w,
                np.gradient(np.log(np.maximum(excess, 1e-12 * Jk)), log_w),
            )
            alpha = float(alpha_grid[np.argmin(np.abs(slope_grid - slope))])
            tau = 1.0 / omega_c
            f = np.real(1.0 / (1.0 + (1j * omega[[0, -1]] * tau) ** alpha))
            Jk_new = (Jr[0] - Jr[-1]) / (f[0] - f[1])
            Jg_new = Jr[-1] - Jk_new * f[1]
            if not (Jk_new > 0.0 and Jg_new > 0.0):
                break
            found = (Jg_new, Jk_new, alpha, tau)
            converged = (
                abs(Jg_new - Jg) <= 1e-10 * Jg and abs(Jk_new - Jk) <= 1e-10 * Jk
            )
            Jg, Jk = Jg_new, Jk_new
            if converged:
                break
        if found is None:
            out.update(Jg=Jr[-1], Jk=Jr[0] - Jr[-1])
        else:
            out.update(Jg=found[0], Jk=found[1], alpha=found[2], tau_k=found[3])
        return out

    def _set_parameters(self, param_set, clipped_params: dict) -> None:
        """Set FractionalBurgers parameters in ParameterSet.

        Parameters
        ----------
        param_set : ParameterSet
            ParameterSet to update
        clipped_params : dict
            Clipped parameter values
        """
        self._safe_set_parameter(param_set, "Jg", clipped_params["Jg"])
        self._safe_set_parameter(param_set, "eta1", clipped_params["eta1"])
        self._safe_set_parameter(param_set, "Jk", clipped_params["Jk"])
        self._safe_set_parameter(param_set, "alpha", clipped_params["alpha"])
        self._safe_set_parameter(param_set, "tau_k", clipped_params["tau_k"])
