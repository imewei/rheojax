"""Protocol validation tests for all registered models.

This module validates that all registered models can execute predict() for ALL
their declared protocols. It serves as a regression test to catch protocol
implementation mismatches.

Test Design:
    - ProtocolDataFactory generates minimal valid test data for each protocol
    - get_model_protocol_pairs() collects all (model_name, protocol) from registry
    - Parametrized test validates each pair executes without error

Markers:
    - @pytest.mark.smoke: Fast enough for CI (~2s per model with minimal data)

Usage:
    pytest tests/validation/test_protocol_validation.py -v
    pytest -m smoke tests/validation/test_protocol_validation.py
"""

from typing import Any

import numpy as np
import pytest

# Force registration of all models (lazy imports require explicit access)
import rheojax.models  # noqa: F401

for _attr in list(rheojax.models._LAZY_IMPORTS):
    getattr(rheojax.models, _attr)

from rheojax.core.inventory import Protocol
from rheojax.core.jax_config import safe_import_jax
from rheojax.core.registry import ModelRegistry

jax, jnp = safe_import_jax()

# Declared protocols whose public API is a dedicated simulator instead of
# predict(): VLBNonlocal.predict() raises NotImplementedError and exposes
# simulate_steady_shear/simulate_startup/simulate_creep. These pairs are
# validated in TestSimulationProtocols against analytic oracles.
_KNOWN_SIMULATION_ONLY = {
    ("vlb_nonlocal", "flow_curve"),
    ("vlb_nonlocal", "startup"),
    ("vlb_nonlocal", "creep"),
}

# Pairs that timeout in smoke tests (>120s due to heavy JIT/Prony initialization).
# Excluded from both TestProtocolValidation and TestSimulationProtocols smoke runs.
_KNOWN_SLOW_PREDICT = {
    ("itt_mct_schematic", "flow_curve"),
    ("itt_mct_schematic", "oscillation"),
    ("itt_mct_schematic", "startup"),
    ("itt_mct_schematic", "creep"),
    ("itt_mct_schematic", "relaxation"),
    ("itt_mct_schematic", "laos"),
    ("sgr_conventional", "startup"),
    # ML-IKH relaxation requires heavy Prony/Volterra ODE initialization (>120s)
    ("ml_ikh", "relaxation"),
    # HL flow_curve uses population-balance PDE solver that exceeds 120s in smoke
    ("hebraud_lequeux", "flow_curve"),
    # HL oscillation: same population-balance PDE solver, same >120s cost
    ("hebraud_lequeux", "oscillation"),
    # STZ conventional exceeds 120s on these 3 of 6 protocols specifically
    # (confirmed via full smoke-suite run; flow_curve/creep/oscillation use
    # the same diffrax ODE machinery but stayed within budget — asymmetry
    # not re-verified per protocol, e.g. may depend on saveat density/steps)
    ("stz_conventional", "laos"),
    ("stz_conventional", "relaxation"),
    ("stz_conventional", "startup"),
    # Multi-mode/ODE-heavy models on a GPU-enabled jaxlib install: confirmed
    # via `-n0` isolated timing to take 20-98s each (vs ~1-2s on CPU-only
    # jaxlib) — already close to the 120s budget serially, and reliably
    # pushed over it when 4 xdist workers each open a CUDA context on the
    # same physical GPU (contention, not host desktop load — reproduced
    # identically across separate full `make verify` runs).
    ("giesekus", "creep"),
    ("giesekus_single", "creep"),
    ("ml_ikh", "creep"),
    ("tnt", "creep"),
    ("tnt_single_mode", "creep"),
    ("tnt_cates", "creep"),
    ("fluidity_nonlocal", "laos"),
}


class ProtocolDataFactory:
    """Factory for generating minimal valid test data for each protocol type.

    Each protocol has specific input requirements:
        - FLOW_CURVE: Array of shear rates
        - RELAXATION: Array of times
        - CREEP: Array of times + sigma_applied kwarg
        - STARTUP: (2, N) array of [time, strain]
        - OSCILLATION: Array of angular frequencies
        - LAOS: (2, N) array of [time, strain] + gamma_0, omega kwargs
    """

    @staticmethod
    def generate(protocol: Protocol) -> tuple[np.ndarray, dict[str, Any]]:
        """Generate minimal test data for a given protocol.

        Args:
            protocol: The Protocol enum value

        Returns:
            Tuple of (X_data, kwargs_dict) for model.predict(X, **kwargs)
        """
        n_points = 10  # Minimal for speed

        if protocol == Protocol.FLOW_CURVE:
            # Shear rates from 0.01 to 100 s^-1
            X = np.logspace(-2, 2, n_points)
            kwargs = {"test_mode": "flow_curve"}

        elif protocol == Protocol.RELAXATION:
            # Times from 0.01 to 100 s
            X = np.logspace(-2, 2, n_points)
            # gamma_dot needed by ODE models (Giesekus) as pre-shear rate
            # sigma_0 needed by FIKH/FMLIKH (no silent default stress)
            kwargs = {"test_mode": "relaxation", "gamma_dot": 1.0, "sigma_0": 100.0}

        elif protocol == Protocol.CREEP:
            # Times from 0.01 to 100 s with applied stress
            X = np.logspace(-2, 2, n_points)
            # sigma_applied for most models, sigma for some (e.g. Saramito nonlocal)
            kwargs = {"test_mode": "creep", "sigma_applied": 100.0, "sigma": 100.0}

        elif protocol == Protocol.STARTUP:
            # Time and strain arrays (constant shear rate = 1.0)
            t = np.linspace(0.01, 10.0, n_points)
            gamma = 1.0 * t  # gamma_dot = 1.0
            X = np.stack([t, gamma])
            # gamma_dot needed by ODE models (Giesekus) for shear rate
            kwargs = {"test_mode": "startup", "gamma_dot": 1.0}

        elif protocol == Protocol.OSCILLATION:
            # Angular frequencies from 0.1 to 100 rad/s
            X = np.logspace(-1, 2, n_points)
            kwargs = {"test_mode": "oscillation"}

        elif protocol == Protocol.LAOS:
            # Time with sinusoidal strain
            omega = 1.0  # rad/s
            gamma_0 = 1.0  # strain amplitude
            t = np.linspace(0, 2 * np.pi / omega, n_points)
            gamma = gamma_0 * np.sin(omega * t)
            X = np.stack([t, gamma])
            kwargs = {"test_mode": "laos", "gamma_0": gamma_0, "omega": omega}

        else:
            raise ValueError(f"Unknown protocol: {protocol}")

        return X, kwargs


def get_model_protocol_pairs() -> list[tuple[str, Protocol]]:
    """Collect all (model_name, protocol) pairs from the registry.

    Returns:
        List of (model_name, protocol) tuples for all registered models
        and their declared protocols.
    """
    pairs = []
    for model_name in ModelRegistry.list_models():
        info = ModelRegistry.get_info(model_name)
        if info and info.protocols:
            for protocol in info.protocols:
                # Exclude simulation-only and slow-predict pairs
                if (model_name, protocol.value) not in _KNOWN_SIMULATION_ONLY and (
                    model_name,
                    protocol.value,
                ) not in _KNOWN_SLOW_PREDICT:
                    pairs.append((model_name, protocol))
    return pairs


def get_model_protocol_ids() -> list[str]:
    """Generate test IDs for parametrization.

    Returns:
        List of descriptive IDs like "maxwell-relaxation"
    """
    return [f"{name}-{protocol.value}" for name, protocol in get_model_protocol_pairs()]


# Collect pairs at module load time (after models are registered)
_MODEL_PROTOCOL_PAIRS = get_model_protocol_pairs()
_MODEL_PROTOCOL_IDS = get_model_protocol_ids()


# Models whose public startup/LAOS input is the stacked (2, N) [time, strain]
# array; every other model takes the 1-D time array for those protocols.
_TIME_STRAIN_INPUT = {"fikh", "fmlikh"}

# Models whose "oscillation" protocol is not G*(omega). Their documented
# output is a real (N,) array:
#   lattice_epm / tensorial_epm: stress time series sigma(t) under
#       gamma0*sin(omega*t); X is the time grid.
#   spp_yield_stress: static yield stress sigma_sy(gamma_0); X holds the
#       strain amplitudes.
_REAL_OSCILLATION_OUTPUT = {"lattice_epm", "tensorial_epm", "spp_yield_stress"}


def _predict_public(model, model_name: str, protocol: Protocol):
    """Call ``model.predict`` once through its public layout.

    No kwargs are dropped, no fit state is forced and no alternative input is
    tried after an exception: a model that rejects the protocol's inputs fails.

    Returns:
        (n_points, y): the number of input points and the prediction as an
        ndarray (``RheoData`` results are unwrapped to ``.y``).
    """
    from rheojax.core.data import RheoData

    X, kwargs = ProtocolDataFactory.generate(protocol)
    test_mode = kwargs.pop("test_mode")
    if X.ndim == 2 and model_name not in _TIME_STRAIN_INPUT:
        X = X[0]
    result = model.predict(X, test_mode=test_mode, **kwargs)
    y = np.asarray(result.y if isinstance(result, RheoData) else result)
    return X.shape[-1], y


def _assert_public_layout(model_name: str, protocol: Protocol, n: int, y):
    """Assert the documented output layout and finiteness."""
    label = f"{model_name}-{protocol.value}"
    if protocol == Protocol.OSCILLATION and model_name not in _REAL_OSCILLATION_OUTPUT:
        # G* as complex (N,) or as real (N, 2) [G', G'']
        ok = (y.shape == (n,) and np.iscomplexobj(y)) or (
            y.shape == (n, 2) and not np.iscomplexobj(y)
        )
    else:
        ok = y.shape == (n,) and not np.iscomplexobj(y)
    assert ok, f"{label}: output shape {y.shape} dtype {y.dtype} for {n} inputs"
    assert np.all(np.isfinite(y)), f"{label}: non-finite output {y}"


@pytest.mark.smoke
class TestProtocolValidation:
    """Validate that all models can execute predict() for their declared protocols."""

    @pytest.mark.parametrize(
        "model_name,protocol",
        _MODEL_PROTOCOL_PAIRS,
        ids=_MODEL_PROTOCOL_IDS,
    )
    def test_protocol_prediction_works(self, model_name: str, protocol: Protocol):
        """Test that model.predict() executes successfully for the given protocol.

        This test validates:
            1. Model can be instantiated from registry
            2. Model accepts the protocol's test data (via kwargs or _test_mode)
            3. Result has the public layout for the protocol (N,) or, for
               oscillation, complex (N,) / real (N, 2)
            4. Every value is finite

        Args:
            model_name: Registered model name
            protocol: Protocol enum value to test
        """
        model = ModelRegistry.create(model_name)
        n, y = _predict_public(model, model_name, protocol)
        _assert_public_layout(model_name, protocol, n, y)

    def test_exception_lists_name_declared_protocols(self):
        """Every excluded pair must be a protocol the registry declares, so an
        exclusion cannot outlive the protocol it excuses."""
        declared = {
            (name, p.value)
            for name in ModelRegistry.list_models()
            for p in (ModelRegistry.get_info(name).protocols or [])
        }
        stale = (_KNOWN_SIMULATION_ONLY | _KNOWN_SLOW_PREDICT) - declared
        assert not stale, f"Exclusions for undeclared protocols: {sorted(stale)}"

    def test_all_models_have_protocols(self):
        """Verify that every registered model declares at least one protocol."""
        # Exclude test fixture models that may leak from other test modules
        test_models = {
            "simple_test_model",
            "export_test_model",
            "viz_test_model",
            "batch_test_model",
            "builder_test_model",
            "mock_model",
            "mock_maxwell",
            "mock_zener",
        }
        models_without_protocols = []

        for model_name in ModelRegistry.list_models():
            if model_name in test_models:
                continue
            info = ModelRegistry.get_info(model_name)
            if not info or not info.protocols:
                models_without_protocols.append(model_name)

        assert not models_without_protocols, (
            f"Models without declared protocols: {models_without_protocols}"
        )

    def test_protocol_pairs_not_empty(self):
        """Verify test parametrization found model/protocol pairs."""
        assert len(_MODEL_PROTOCOL_PAIRS) > 0, (
            "No model/protocol pairs found - check model registration"
        )
        # Expect at least 30+ pairs given the model inventory
        assert len(_MODEL_PROTOCOL_PAIRS) >= 30, (
            f"Expected 30+ pairs, found {len(_MODEL_PROTOCOL_PAIRS)}"
        )


@pytest.mark.smoke
class TestProtocolDataFactory:
    """Validate the test data factory itself."""

    @pytest.mark.parametrize("protocol", list(Protocol))
    def test_factory_generates_valid_data(self, protocol: Protocol):
        """Test that factory generates data for all protocol types."""
        X, kwargs = ProtocolDataFactory.generate(protocol)

        # X should be numpy array
        assert isinstance(X, np.ndarray), f"X should be ndarray for {protocol}"

        # kwargs should contain test_mode
        assert "test_mode" in kwargs, f"Missing test_mode for {protocol}"
        assert kwargs["test_mode"] == protocol.value, (
            f"test_mode mismatch: {kwargs['test_mode']} != {protocol.value}"
        )

    def test_factory_startup_shape(self):
        """Test STARTUP protocol generates (2, N) shaped data."""
        X, _ = ProtocolDataFactory.generate(Protocol.STARTUP)
        assert X.shape[0] == 2, "STARTUP should have shape (2, N)"

    def test_factory_laos_shape(self):
        """Test LAOS protocol generates (2, N) shaped data."""
        X, kwargs = ProtocolDataFactory.generate(Protocol.LAOS)
        assert X.shape[0] == 2, "LAOS should have shape (2, N)"
        assert "gamma_0" in kwargs, "LAOS should include gamma_0"
        assert "omega" in kwargs, "LAOS should include omega"


# =============================================================================
# Simulation Protocol Tests
# =============================================================================


def _get_simulation_pairs() -> list[tuple[str, str]]:
    """Get sorted (model_name, protocol_value) pairs for simulation-only tests."""
    return sorted(_KNOWN_SIMULATION_ONLY - _KNOWN_SLOW_PREDICT)


@pytest.mark.smoke
class TestSimulationProtocols:
    """VLBNonlocal simulators checked against the homogeneous analytic solution.

    Default parameters (constant breakage, linear stress, uniform initial
    state) keep the 1-D profile homogeneous, so each simulator must reproduce
    the 0-D Maxwell-type VLB solution with eta_eff = max(eta_s, 1e-2 G0/k_d_0).
    """

    def test_pairs_cover_exactly_the_simulation_only_set(self):
        assert _get_simulation_pairs() == sorted(_KNOWN_SIMULATION_ONLY)

    @staticmethod
    def _model():
        model = ModelRegistry.create("vlb_nonlocal")
        p = model.get_parameter_dict()
        G0, k = p["G0"], p["k_d_0"]
        return model, G0, k, max(p["eta_s"], 1e-2 * G0 / k)

    def test_flow_curve_steady_shear_reaches_maxwell_stress(self):
        model, G0, k, eta_eff = self._model()
        gdot = 1.0
        r = model.simulate_steady_shear(gamma_dot_avg=gdot, t_end=20.0, dt=1.0)
        assert r["stress"].shape == (21,)
        assert np.all(np.isfinite(r["stress"]))
        np.testing.assert_allclose(
            r["stress"][-1], (eta_eff + G0 / k) * gdot, rtol=1e-6
        )

    def test_startup_stress_growth(self):
        model, G0, k, eta_eff = self._model()
        gdot = 1.0
        r = model.simulate_startup(gamma_dot_avg=gdot, t_end=5.0, dt=0.5)
        t = r["t"]
        exact = eta_eff * gdot + G0 * gdot / k * (1.0 - np.exp(-k * t))
        assert r["stress"].shape == t.shape == (11,)
        np.testing.assert_allclose(r["stress"], exact, rtol=1e-3)

    def test_creep_shear_rate(self):
        model, G0, k, eta_eff = self._model()
        sigma = 100.0
        r = model.simulate_creep(sigma_0=sigma, t_end=5.0, dt=0.5)
        t = r["t"]
        rate = k + G0 / eta_eff
        mu_xy = sigma / eta_eff / rate * (1.0 - np.exp(-rate * t))
        exact = (sigma - G0 * mu_xy) / eta_eff
        assert r["gamma_dot"].shape == (11, model.n_points)
        np.testing.assert_allclose(r["gamma_dot"].mean(axis=1), exact, rtol=1e-4)
