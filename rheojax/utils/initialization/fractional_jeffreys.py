"""Initializer for FractionalJeffreys model from oscillation data.

Model equation:
    G*(ω) = η_1(iω) · [1 + (iωτ_2)^α] / [1 + (iωτ_1)^α]
    where τ_2 = (η_2/η_1) · τ_1

The model is a liquid; with the complex viscosity eta* = G*/(i omega),
    eta*(omega) = eta_1 [1 + (i omega tau_2)^a] / [1 + (i omega tau_1)^a]:
    - eta1: |eta*| at the lowest frequency (terminal viscosity)
    - r = (tau_2/tau_1)^a: |eta*| at the highest frequency over eta1
    - omega_c = 1/sqrt(tau_1 tau_2): where |eta*| = eta1 sqrt(r) (exact)
    - alpha: from the phase of eta* at omega_c, which depends only on a and r
    - tau_1 = 1/(omega_c sqrt(tau_2/tau_1)), eta2 = eta1 tau_2/tau_1
    - eta1 and r refined for the part of the transition outside the sweep
When only |G*| is available, or the transition lies outside the sweep, the
plateau/slope heuristics are used for the affected parameters.
"""

from __future__ import annotations

import numpy as np

from rheojax.logging import get_logger
from rheojax.utils.initialization.base import BaseInitializer, log_crossing

logger = get_logger(__name__)


class FractionalJeffreysInitializer(BaseInitializer):
    """Smart initialization for FractionalJeffreys from oscillation data."""

    def _estimate_parameters(self, features: dict) -> dict:
        """Estimate FractionalJeffreys parameters from frequency features.

        Parameters
        ----------
        features : dict
            Frequency features with low_plateau, high_plateau, omega_mid, alpha_estimate

        Returns
        -------
        dict
            Estimated parameters: eta1, eta2, alpha, tau1
        """
        logger.debug(
            "Estimating FractionalJeffreys parameters",
            model="FractionalJeffreys",
            low_plateau=features["low_plateau"],
            high_plateau=features["high_plateau"],
            omega_mid=features["omega_mid"],
            alpha_estimate=features["alpha_estimate"],
        )

        epsilon = 1e-12

        # eta1: from high-frequency behavior (G* ~ eta1 * omega at high freq)
        # We need omega values, but we'll use a reasonable estimate
        omega_high = features["omega_mid"] * 10.0  # Approximate high frequency
        eta1_init = max(features["high_plateau"] / (omega_high + epsilon), epsilon)
        logger.debug(
            "Estimated eta1 from high-frequency behavior",
            omega_high=omega_high,
            eta1=eta1_init,
        )

        # eta2: assume ratio around 0.5
        eta2_init = eta1_init * 0.5
        logger.debug("Estimated eta2 from eta1 ratio", eta2=eta2_init, ratio=0.5)

        # tau1: from transition frequency
        tau1_init = 1.0 / (features["omega_mid"] + epsilon)
        logger.debug(
            "Estimated tau1 from transition frequency",
            tau1=tau1_init,
            omega_mid=features["omega_mid"],
        )

        # alpha: from slope or default to 0.5
        if 0.01 <= features["alpha_estimate"] <= 0.99:
            alpha_init = features["alpha_estimate"]
            logger.debug(
                "Using alpha from slope estimate",
                alpha=alpha_init,
                source="slope_estimate",
            )
        else:
            alpha_init = 0.5
            logger.debug(
                "Using default alpha (slope estimate out of range)",
                alpha=alpha_init,
                alpha_estimate=features["alpha_estimate"],
                source="default",
            )

        estimated = {
            "eta1": eta1_init,
            "eta2": eta2_init,
            "alpha": alpha_init,
            "tau1": tau1_init,
        }

        logger.info(
            "FractionalJeffreys initialization complete",
            model="FractionalJeffreys",
            eta1=eta1_init,
            eta2=eta2_init,
            alpha=alpha_init,
            tau1=tau1_init,
        )

        estimated.update(self._viscosity_estimates(features))
        return estimated

    @staticmethod
    def _viscosity_estimates(features: dict) -> dict:
        """Estimates from eta* = G*/(i omega) (empty if G* is unavailable).

        The end-of-sweep |eta*| values approximate eta1 and eta1 r; they are
        corrected iteratively by the model ratio at the sweep ends, so a
        transition that is not complete inside the sweep is still recovered.
        """
        G = features.get("G_complex")
        if G is None:
            return {}
        omega = np.asarray(features["omega"], dtype=np.float64)
        order = np.argsort(omega)
        omega = omega[order]
        eta = np.asarray(G)[order] / (1j * omega)
        if not np.all(np.isfinite(eta)) or np.any(eta == 0) or omega.size < 4:
            return {}
        mag = np.abs(eta)
        phase_all = np.unwrap(np.angle(eta))
        log_w = np.log(omega)
        eta1, r = float(mag[0]), float(mag[-1] / mag[0])
        out: dict = {"eta1": eta1, "eta2": 0.5 * eta1}
        phi = np.linspace(0.025, 0.475, 451) * np.pi
        for _ in range(30):
            if abs(np.log10(r)) < 0.05:
                break  # no resolved transition
            omega_c = log_crossing(omega, np.log(mag), np.log(eta1 * np.sqrt(r)))
            if omega_c is None:
                break
            # Phase of eta*/eta1 at omega_c: arg(a + e^{i phi}) - arg(1 + a e^{i phi})
            # with a = r^(-1/2), phi = alpha pi / 2 (eta1 itself is real).
            phase = np.interp(np.log(omega_c), log_w, phase_all)
            a = 1.0 / np.sqrt(r)
            model = np.angle(a + np.exp(1j * phi)) - np.angle(
                1.0 + a * np.exp(1j * phi)
            )
            alpha = float(2.0 * phi[np.argmin(np.abs(model - phase))] / np.pi)
            log_ratio = np.log(r) / alpha  # ln(tau_2 / tau_1)
            if abs(log_ratio) > 600.0:
                break  # not a Jeffreys transition (data outside the model family)
            ratio = float(np.exp(log_ratio))
            tau1 = 1.0 / (omega_c * np.sqrt(ratio))
            ends = 1j * omega[[0, -1]]
            shape = np.abs(
                (1.0 + (ends * tau1 * ratio) ** alpha) / (1.0 + (ends * tau1) ** alpha)
            )
            eta1_new = float(mag[0] / shape[0])
            r_new = float(r * mag[-1] / (eta1_new * shape[1]))
            if not (np.isfinite(eta1_new) and np.isfinite(r_new) and r_new > 0):
                break
            out.update(eta1=eta1, alpha=alpha, tau1=tau1, eta2=eta1 * ratio)
            converged = abs(eta1_new - eta1) <= 1e-10 * eta1 and abs(r_new - r) <= (
                1e-10 * r
            )
            eta1, r = eta1_new, r_new
            if converged:
                break
        return out

    def _set_parameters(self, param_set, clipped_params: dict) -> None:
        """Set FractionalJeffreys parameters in ParameterSet.

        Parameters
        ----------
        param_set : ParameterSet
            ParameterSet to update
        clipped_params : dict
            Clipped parameter values
        """
        logger.debug(
            "Setting FractionalJeffreys parameters in ParameterSet",
            eta1=clipped_params["eta1"],
            eta2=clipped_params["eta2"],
            alpha=clipped_params["alpha"],
            tau1=clipped_params["tau1"],
        )

        self._safe_set_parameter(param_set, "eta1", clipped_params["eta1"])
        self._safe_set_parameter(param_set, "eta2", clipped_params["eta2"])
        self._safe_set_parameter(param_set, "alpha", clipped_params["alpha"])
        self._safe_set_parameter(param_set, "tau1", clipped_params["tau1"])
