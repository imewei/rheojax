"""Tests for post-fit physics validation."""

import numpy as np
import pytest

from rheojax.utils.physics_checks import PhysicsViolation, check_fit_physics


@pytest.mark.smoke
class TestPhysicsChecks:
    """Tests for check_fit_physics function."""

    def test_clean_maxwell_no_violations(self):
        """A well-fitted Maxwell model should have no physics violations."""
        from rheojax.models.classical import Maxwell

        model = Maxwell()
        t = np.logspace(-2, 2, 100)
        G_t = 1000.0 * np.exp(-t / 1.0)
        model.fit(t, G_t, test_mode="relaxation")

        violations = check_fit_physics(model)
        assert isinstance(violations, list)
        # All violations should be PhysicsViolation instances
        for v in violations:
            assert isinstance(v, PhysicsViolation)
        # A clean fit should have few/no error-severity violations
        errors = [v for v in violations if v.severity == "error"]
        assert len(errors) == 0

    def test_returns_list(self):
        """Should always return a list, even for unfitted models."""
        from rheojax.models.classical import Maxwell

        model = Maxwell()
        violations = check_fit_physics(model)
        assert isinstance(violations, list)

    def test_violation_structure(self):
        """PhysicsViolation should have required fields."""
        v = PhysicsViolation(
            parameter="G0",
            value=-100.0,
            check="positive_moduli",
            message="Negative modulus",
            severity="error",
        )
        assert v.parameter == "G0"
        assert v.value == -100.0
        assert v.check == "positive_moduli"
        assert v.severity == "error"


@pytest.mark.parametrize(
    "name", ["hvnm", "hvnm_local", "giesekus", "tnt", "vlb_variant"]
)
def test_default_parameters_have_no_error_violations(name):
    """Valid model defaults (beta_I=3, beta_cc=1, eta_s=0) must not be errors."""
    from rheojax.core.registry import ModelRegistry
    from rheojax.models import _ensure_all_registered

    _ensure_all_registered()
    model = ModelRegistry.create(name)
    errors = [v for v in check_fit_physics(model) if v.severity == "error"]
    assert errors == []  # nosec B101


def test_negative_eta_s_still_flagged_and_fractional_out_of_range_flagged():
    from rheojax.utils.physics_checks import (
        _check_fractional_orders,
        _check_positive_viscosity,
    )

    assert _check_positive_viscosity({"eta_s": (-1.0, None)})
    assert not _check_positive_viscosity({"eta_s": (0.0, None)})
    assert _check_positive_viscosity({"eta_0": (0.0, None)})
    assert _check_fractional_orders({"alpha": (1.5, None)})
    assert not _check_fractional_orders({"beta_I": (3.0, None)})
