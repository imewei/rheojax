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


class TestAtBoundProximity:
    """at_bound uses log distance on log-wide positive bounds, linear otherwise."""

    @staticmethod
    def _at_bound(value, bounds):
        from rheojax.utils.physics_checks import _check_plausibility

        return [v.check for v in _check_plausibility({"p": (value, bounds)})]

    @pytest.mark.parametrize(
        "value,bounds",
        [
            (1e5, (1e-3, 1e9)),  # Maxwell G0 default bounds, exact fit
            (1e4, (1e-6, 1e12)),  # Maxwell eta
            (0.1, (1e-6, 1e6)),
            (3000.0, (0.0, 1e9)),  # zero-anchored modulus bounds
            (1e4, (0.0, 1e9)),
            (-3000.0, (-1e9, 0.0)),
            (0.0005, (0.0, 1.0)),
        ],
    )
    def test_interior_values_on_log_wide_bounds_do_not_warn(self, value, bounds):
        assert self._at_bound(value, bounds) == []

    @pytest.mark.parametrize(
        "value,bounds",
        [
            (1e-3, (1e-3, 1e9)),
            (1.0001e-3, (1e-3, 1e9)),
            (1e9, (1e-3, 1e9)),
            (0.9999e9, (1e-3, 1e9)),
            (-1.0, (-1.0, 1.0)),  # signed interval: linear check
            (0.9995, (-1.0, 1.0)),
            (0.0, (0.0, 1.0)),  # exactly on a zero bound
            (1e-13, (0.0, 1.0)),  # zero bound counts as 1e-12 x the other end
            (3.6e-6, (0.0, 1e9)),  # GeneralizedMaxwell G_inf collapsed to 0
            (0.0, (0.0, 1e9)),
            (0.9999e9, (0.0, 1e9)),
            (-1e-6, (-1e9, 0.0)),  # mirrored zero upper bound
            (-1e9, (-1e9, 0.0)),
            (1.0005, (1.0, 2.0)),  # narrow positive interval: linear check
        ],
    )
    def test_true_endpoints_still_warn(self, value, bounds):
        assert self._at_bound(value, bounds) == ["at_bound"]

    def test_exact_maxwell_fit_reports_no_at_bound(self):
        from rheojax.models import Maxwell

        t = np.logspace(-3, 1, 50)
        m = Maxwell()
        m.fit(t, 1e5 * np.exp(-t / 0.1), test_mode="relaxation")
        assert [v for v in check_fit_physics(m) if v.check == "at_bound"] == []

    def test_exact_generalized_maxwell_fit_does_not_flag_recovered_moduli(self):
        from rheojax.models import GeneralizedMaxwell

        t = np.logspace(-2, 2, 60)
        y = 1e4 * np.exp(-t / 0.5) + 3e3 * np.exp(-t / 5.0)
        m = GeneralizedMaxwell(n_modes=2)
        m.fit(t, y, test_mode="relaxation")
        values = {k: m.parameters.get_value(k) for k in m.parameters.keys()}
        flagged = {v.parameter for v in check_fit_physics(m) if v.check == "at_bound"}
        moduli = {k for k, v in values.items() if k.startswith("G") and v > 1.0}
        assert moduli and not (flagged & moduli), (values, flagged)
