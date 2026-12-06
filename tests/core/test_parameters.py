"""Tests for parameter management system.

This test suite ensures proper parameter handling, validation,
and optimization support for models and transforms.
"""

from unittest.mock import Mock, patch

import numpy as np
import pytest

from rheojax.core.jax_config import safe_import_jax
from rheojax.core.parameters import (
    Parameter,
    ParameterConstraint,
    ParameterOptimizer,
    ParameterSet,
    SharedParameterSet,
)

# Safe JAX import (enforces float64)
jax, jnp = safe_import_jax()


class TestParameterConstraints:
    """Test parameter constraint system."""

    @pytest.mark.smoke
    def test_bounds_constraint(self):
        """Test bounds constraints on parameters."""
        constraint = ParameterConstraint(type="bounds", min_value=0.0, max_value=100.0)

        # Valid values
        assert constraint.validate(50.0) == True
        assert constraint.validate(0.0) == True
        assert constraint.validate(100.0) == True

        # Invalid values
        assert constraint.validate(-1.0) == False
        assert constraint.validate(101.0) == False

    @pytest.mark.smoke
    def test_positive_constraint(self):
        """Test positive value constraint."""
        constraint = ParameterConstraint(type="positive")

        assert constraint.validate(1.0) == True
        assert constraint.validate(0.1) == True
        assert constraint.validate(0.0) == False
        assert constraint.validate(-1.0) == False

    @pytest.mark.smoke
    def test_integer_constraint(self):
        """Test integer value constraint."""
        constraint = ParameterConstraint(type="integer")

        assert constraint.validate(5) == True
        assert constraint.validate(5.0) == True  # Whole number float
        assert constraint.validate(5.5) == False
        assert constraint.validate(5.1) == False

    @pytest.mark.smoke
    def test_fixed_constraint(self):
        """Test fixed parameter constraint."""
        constraint = ParameterConstraint(type="fixed", value=10.0)

        assert constraint.validate(10.0) == True
        assert constraint.validate(9.99) == False
        assert constraint.validate(10.01) == False

    @pytest.mark.smoke
    def test_relative_constraint(self):
        """Test relative constraints between parameters."""
        # Parameter A must be less than parameter B
        constraint = ParameterConstraint(
            type="relative", relation="less_than", other_param="param_b"
        )

        # Need context with both parameters
        context: dict = {"param_a": 5.0, "param_b": 10.0}
        assert constraint.validate(5.0, context=context) == True

        context = {"param_a": 15.0, "param_b": 10.0}
        assert constraint.validate(15.0, context=context) == False

    @pytest.mark.smoke
    def test_custom_constraint(self):
        """Test custom constraint function."""

        def custom_validator(value):
            # Value must be even
            return value % 2 == 0

        constraint = ParameterConstraint(type="custom", validator=custom_validator)

        assert constraint.validate(4) == True
        assert constraint.validate(5) == False

    @pytest.mark.smoke
    def test_multiple_constraints(self):
        """Test applying multiple constraints."""
        param = Parameter(
            name="test",
            value=5.0,
            constraints=[
                ParameterConstraint(type="positive"),
                ParameterConstraint(type="bounds", min_value=0, max_value=10),
                ParameterConstraint(type="integer"),
            ],
        )

        # Valid value
        assert param.validate(5.0) == True

        # Invalid values
        assert param.validate(-1.0) == False  # Not positive
        assert param.validate(11.0) == False  # Out of bounds
        assert param.validate(5.5) == False  # Not integer

    @pytest.mark.smoke
    def test_bounds_setter_none_to_tuple_creates_constraint(self):
        """bounds setter must insert a bounds constraint when none exists yet.

        Regression test: a Parameter created with bounds=None has no bounds
        constraint. Assigning `.bounds =` afterward must create one so that
        `.validate()` actually enforces the newly-set range (previously it
        silently accepted any value because the constraint list stayed empty).
        """
        param = Parameter("x", value=5.0)
        assert param.constraints == []

        param.bounds = (0.0, 10.0)

        assert any(c.type == "bounds" for c in param.constraints)
        assert param.validate(50.0) is False
        assert param.validate(5.0) is True

    @pytest.mark.smoke
    def test_bounds_setter_does_not_duplicate_constraint(self):
        """Repeated `.bounds =` assignment must sync, not append, constraints."""
        param = Parameter("x", value=5.0, bounds=(0.0, 10.0))
        assert sum(1 for c in param.constraints if c.type == "bounds") == 1

        param.bounds = (0.0, 20.0)

        assert sum(1 for c in param.constraints if c.type == "bounds") == 1
        assert param.validate(15.0) is True

    @pytest.mark.smoke
    def test_bounds_setter_clamps_out_of_range_value(self):
        """Narrowing bounds past the current value must clamp it, with a warning,
        instead of leaving `.value` silently outside the new `.bounds`.
        """
        param = Parameter("x", value=5.0, bounds=(0.0, 10.0))

        with pytest.warns(RuntimeWarning):
            param.bounds = (6.0, 20.0)

        assert param.value == 6.0
        assert param.bounds == (6.0, 20.0)
        assert param.was_clamped is True

    @pytest.mark.smoke
    def test_bounds_setter_rejects_inverted_bounds(self):
        """The bounds setter must reject lower > upper, matching the
        validation already performed at construction time (_initialize)
        and by ParameterSet.set_bounds(). Without this check, a direct
        `.bounds =` assignment can install unsatisfiable bounds that make
        every subsequent value rejected with an opaque error.
        """
        param = Parameter("x", value=5.0, bounds=(0.0, 10.0))

        with pytest.raises(ValueError, match="Invalid bounds"):
            param.bounds = (10.0, 0.0)

        # Original bounds must be left untouched after the rejected assignment.
        assert param.bounds == (0.0, 10.0)

    @pytest.mark.smoke
    def test_custom_constraint_to_dict_raises(self):
        """Serializing a 'custom' constraint must fail loudly, not silently
        drop the validator callable (which cannot round-trip through JSON/HDF5).
        """
        constraint = ParameterConstraint(
            type="custom", validator=lambda value: value % 2 == 0
        )
        with pytest.raises(ValueError):
            constraint.to_dict()

    @pytest.mark.smoke
    def test_custom_constraint_without_validator_fails_closed(self):
        """A 'custom' constraint with no validator (e.g. a hand-built dict that
        bypassed to_dict()'s guard) must raise on validate(), not silently
        return True for every value.
        """
        constraint = ParameterConstraint(type="custom", validator=None)
        with pytest.raises(ValueError):
            constraint.validate(4.0)


class TestSharedParameters:
    """Test shared parameter management across models."""

    @pytest.mark.smoke
    def test_create_shared_parameter_set(self):
        """Test creating shared parameters."""
        shared = SharedParameterSet()

        # Add shared parameters
        shared.add_shared("temperature", value=25.0, units="C")
        shared.add_shared("pressure", value=101.3, units="kPa")

        assert "temperature" in shared
        assert "pressure" in shared

    def test_link_models_to_shared_parameters(self):
        """Test linking models to shared parameters."""
        shared = SharedParameterSet()
        shared.add_shared("G", value=100.0, units="Pa")

        # Create mock models
        model1 = Mock()
        model1.name = "model1"
        model1.parameters = ParameterSet()

        model2 = Mock()
        model2.name = "model2"
        model2.parameters = ParameterSet()

        # Link models to shared parameter
        shared.link_model(model1, "G")
        shared.link_model(model2, "G")

        # Both models should reference the same parameter
        assert shared.get_linked_models("G") == [model1, model2]

    def test_update_shared_parameter(self):
        """Test updating shared parameters propagates to all models."""
        shared = SharedParameterSet()
        shared.add_shared("alpha", value=1.0)

        # Create and link models
        model1_params = ParameterSet()
        model2_params = ParameterSet()

        shared.link_parameter_set(model1_params, "alpha")
        shared.link_parameter_set(model2_params, "alpha")

        # Update shared parameter
        shared.set_value("alpha", 2.0)

        # Check propagation
        assert shared.get_value("alpha") == 2.0
        # In real implementation, linked models would also update

    def test_shared_parameter_constraints(self):
        """Test constraints on shared parameters."""
        shared = SharedParameterSet()

        # Add shared parameter with constraints
        shared.add_shared(
            "ratio",
            value=0.5,
            constraints=[ParameterConstraint(type="bounds", min_value=0, max_value=1)],
        )

        # Valid update
        shared.set_value("ratio", 0.7)
        assert shared.get_value("ratio") == 0.7

        # Invalid update should raise
        with pytest.raises(ValueError, match="violates constraints"):
            shared.set_value("ratio", 1.5)

    def test_shared_parameter_relative_constraint_enforced(self):
        """SharedParameterSet.set_value must build a validation context so
        'relative' constraints between shared parameters are actually
        enforced, instead of silently no-op'ing (ParameterConstraint.validate
        only evaluates the 'relative' branch when a context dict is passed).
        """
        shared = SharedParameterSet()
        shared.add_shared("param_a", value=5.0)
        shared.add_shared(
            "param_b",
            value=10.0,
            constraints=[
                ParameterConstraint(
                    type="relative", relation="less_than", other_param="param_a"
                )
            ],
        )

        # Valid: 8.0 < param_a (5.0)? No -- pick values that satisfy first.
        shared.set_value("param_a", 20.0)
        shared.set_value("param_b", 8.0)
        assert shared.get_value("param_b") == 8.0

        # Invalid update should raise: param_b must stay less_than param_a.
        with pytest.raises(ValueError, match="violates constraints"):
            shared.set_value("param_b", 100.0)

    def test_shared_parameter_groups(self):
        """Test grouping related shared parameters."""
        shared = SharedParameterSet()

        # Create parameter groups
        shared.create_group("viscoelastic", ["G", "eta", "tau"])
        shared.create_group("thermal", ["T", "alpha_T"])

        # Add parameters to groups
        shared.add_shared("G", value=100.0, group="viscoelastic")
        shared.add_shared("eta", value=1000.0, group="viscoelastic")
        shared.add_shared("T", value=25.0, group="thermal")

        # Get parameters by group
        ve_params: dict = shared.get_group("viscoelastic")
        assert "G" in ve_params
        assert "eta" in ve_params
        assert "T" not in ve_params


class TestParameterOptimizer:
    """Test parameter optimization utilities."""

    def test_optimizer_setup(self):
        """Test setting up parameter optimizer."""
        params = ParameterSet()
        params.add("a", value=1.0, bounds=(0, 10))
        params.add("b", value=2.0, bounds=(0, 20))

        optimizer = ParameterOptimizer(params)

        # Check initial state
        assert optimizer.n_parameters == 2
        assert np.array_equal(optimizer.get_values(), [1.0, 2.0])
        assert optimizer.get_bounds() == [(0, 10), (0, 20)]

    def test_optimizer_objective_function(self):
        """Test defining objective function for optimization."""
        params = ParameterSet()
        params.add("x", value=0.0)
        params.add("y", value=0.0)

        optimizer = ParameterOptimizer(params)

        # Define objective (minimize x^2 + y^2)
        def objective(values):
            x, y = values
            return x**2 + y**2

        optimizer.set_objective(objective)

        # Evaluate objective
        result = optimizer.evaluate([3.0, 4.0])
        assert result == 25.0

    def test_optimizer_with_jax(self):
        """Test optimizer with JAX arrays."""
        params = ParameterSet()
        params.add("theta", value=0.0, bounds=(-np.pi, np.pi))

        optimizer = ParameterOptimizer(params, use_jax=True)

        # Define JAX objective
        def objective(values):
            theta = values[0]
            return jnp.sin(theta) ** 2

        optimizer.set_objective(objective)

        # Test with JAX array
        result = optimizer.evaluate(jnp.array([jnp.pi / 2]))
        assert float(result) == 1.0

    def test_optimizer_gradient(self):
        """Test gradient computation for optimization."""
        params = ParameterSet()
        params.add("x", value=1.0)

        optimizer = ParameterOptimizer(params, use_jax=True)

        # Define differentiable objective
        def objective(values):
            x = values[0]
            return x**3 - 2 * x + 1

        optimizer.set_objective(objective)

        # Compute gradient at x=2
        # f'(x) = 3x^2 - 2, so f'(2) = 10
        gradient = optimizer.compute_gradient([2.0])
        assert float(gradient[0]) == 10.0

    def test_optimizer_constraints(self):
        """Test optimization with constraints."""
        params = ParameterSet()
        params.add("x", value=1.0, bounds=(0, 5))
        params.add("y", value=1.0, bounds=(0, 5))

        optimizer = ParameterOptimizer(params)

        # Add constraint: x + y <= 6
        def constraint_fn(values):
            x, y = values
            return 6 - (x + y)  # >= 0 for valid

        optimizer.add_constraint(constraint_fn)

        # Check constraint validation
        assert optimizer.validate_constraints([2.0, 3.0]) == True
        assert optimizer.validate_constraints([4.0, 3.0]) == False

    def test_optimizer_history(self):
        """Test optimization history tracking."""
        params = ParameterSet()
        params.add("x", value=5.0)

        optimizer = ParameterOptimizer(params, track_history=True)

        def objective(values):
            return (values[0] - 2) ** 2

        optimizer.set_objective(objective)

        # Simulate optimization steps
        optimizer.step([5.0])
        optimizer.step([4.0])
        optimizer.step([3.0])
        optimizer.step([2.0])

        history = optimizer.get_history()

        assert len(history) == 4
        assert history[-1]["values"] == [2.0]
        assert history[-1]["objective"] == 0.0

    def test_optimizer_callback(self):
        """Test optimization callbacks."""
        params = ParameterSet()
        params.add("x", value=0.0)

        optimizer = ParameterOptimizer(params)

        # Track callback calls
        callback_data = []

        def callback(iteration, values, objective_value):
            callback_data.append(
                {
                    "iteration": iteration,
                    "values": values.copy(),
                    "objective": objective_value,
                }
            )

        optimizer.set_callback(callback)

        # Simulate optimization
        def objective(values):
            return values[0] ** 2

        optimizer.set_objective(objective)

        for i, x in enumerate([5.0, 3.0, 1.0]):
            optimizer.step([x], iteration=i)

        assert len(callback_data) == 3
        assert callback_data[0]["values"] == [5.0]
        assert callback_data[-1]["values"] == [1.0]


class TestParameterSensitivity:
    """Test parameter sensitivity analysis."""

    def test_local_sensitivity(self):
        """Test local sensitivity analysis."""
        params = ParameterSet()
        params.add("k", value=1.0)
        params.add("b", value=0.0)

        # Model: y = k*x + b
        def model(param_values, x):
            k, b = param_values
            return k * x + b

        # Compute sensitivity at x=2
        x_test = 2.0
        base_values = [1.0, 0.0]

        # Sensitivity to k: dy/dk = x = 2
        # Sensitivity to b: dy/db = 1

        sensitivities = []
        delta = 1e-6

        for i in range(2):
            values_plus = base_values.copy()
            values_plus[i] += delta

            y_base = model(base_values, x_test)
            y_plus = model(values_plus, x_test)

            sensitivity = (y_plus - y_base) / delta
            sensitivities.append(sensitivity)

        assert np.allclose(sensitivities[0], 2.0, rtol=1e-5)  # dk
        assert np.allclose(sensitivities[1], 1.0, rtol=1e-5)  # db

    def test_global_sensitivity(self):
        """Test global sensitivity analysis (variance-based)."""
        params = ParameterSet()
        params.add("a", value=1.0, bounds=(0.5, 1.5))
        params.add("b", value=2.0, bounds=(1.5, 2.5))

        # Model with interaction: y = a*b + a^2
        def model(param_values):
            a, b = param_values
            return a * b + a**2

        # Monte Carlo sensitivity analysis
        n_samples = 1000
        np.random.seed(42)

        # Generate samples
        a_samples = np.random.uniform(0.5, 1.5, n_samples)
        b_samples = np.random.uniform(1.5, 2.5, n_samples)

        # Compute outputs
        outputs = []
        for a, b in zip(a_samples, b_samples):
            outputs.append(model([a, b]))

        outputs = np.array(outputs)

        # Compute variance
        total_variance = np.var(outputs)

        # First-order sensitivity for 'a'
        # Fix b, vary a
        b_fixed = 2.0
        outputs_a = []
        for a in a_samples:
            outputs_a.append(model([a, b_fixed]))

        variance_a = np.var(outputs_a)
        sensitivity_a = variance_a / total_variance

        assert 0 <= sensitivity_a <= 1

    def test_parameter_identifiability(self):
        """Test parameter identifiability analysis."""
        params = ParameterSet()
        params.add("k1", value=1.0)
        params.add("k2", value=2.0)

        # Model where k1 and k2 are not independently identifiable
        # y = (k1 * k2) * x, only the product matters
        def model(param_values, x):
            k1, k2 = param_values
            return (k1 * k2) * x

        # Generate synthetic data
        x_data = np.linspace(0, 10, 20)
        true_product = 2.0
        y_data = true_product * x_data

        # Fisher Information Matrix approximation
        n_params = 2
        fim = np.zeros((n_params, n_params))

        delta = 1e-6
        base_values = [1.0, 2.0]

        for i in range(n_params):
            for j in range(n_params):
                # Compute derivatives
                values_i = base_values.copy()
                values_i[i] += delta

                values_j = base_values.copy()
                values_j[j] += delta

                dy_di = (model(values_i, x_data) - model(base_values, x_data)) / delta
                dy_dj = (model(values_j, x_data) - model(base_values, x_data)) / delta

                fim[i, j] = np.sum(dy_di * dy_dj)

        # Check condition number (high = poor identifiability)
        condition_number = np.linalg.cond(fim)
        assert condition_number > 100  # Indicates poor identifiability


class TestParameterSetItem:
    """Test ParameterSet.__setitem__ Parameter-replacement identity guard."""

    @pytest.mark.smoke
    def test_setitem_rejects_name_mismatch(self):
        """Replacing a stored Parameter via subscript assignment must reject
        a Parameter whose .name differs from the assignment key. Otherwise
        the ParameterSet key and Parameter.name silently diverge, which is
        masked (rather than fixed) by from_dict() forcibly overwriting the
        name on every serialization round-trip.
        """
        params = ParameterSet()
        params.add("alpha", value=0.5, bounds=(0, 1))

        with pytest.raises(ValueError, match="does not match"):
            params["alpha"] = Parameter("beta", value=0.8, bounds=(0, 1))

        # Original parameter must be untouched after the rejected assignment.
        assert params["alpha"].name == "alpha"
        assert params["alpha"].value == 0.5

    @pytest.mark.smoke
    def test_setitem_accepts_matching_name(self):
        """Sanity check: replacement with a matching name still works."""
        params = ParameterSet()
        params.add("alpha", value=0.5, bounds=(0, 1))

        params["alpha"] = Parameter("alpha", value=0.8, bounds=(0, 1))

        assert params["alpha"].value == 0.8


class TestParameterSetUnpack:
    """Test ParameterSet.unpack() method for multi-value extraction.

    This test class verifies the unpack() helper that extracts multiple
    parameter values in a single call, reducing boilerplate in model
    implementations.
    """

    @pytest.fixture
    def params(self):
        """Create a ParameterSet with test parameters."""
        ps = ParameterSet()
        ps.add("x", value=1.5)
        ps.add("G0", value=100.0)
        ps.add("tau0", value=0.01)
        ps.add("alpha", value=0.5)
        return ps

    @pytest.mark.smoke
    def test_unpack_returns_values_in_order(self, params):
        """T003: unpack() returns values in the same order as requested names."""
        x, G0, tau0 = params.unpack("x", "G0", "tau0")

        assert x == 1.5
        assert G0 == 100.0
        assert tau0 == 0.01

    @pytest.mark.smoke
    def test_unpack_with_single_parameter(self, params):
        """T004: unpack() works with a single parameter name."""
        (x,) = params.unpack("x")

        assert x == 1.5

    @pytest.mark.smoke
    def test_unpack_with_empty_args_returns_empty_tuple(self, params):
        """T005: unpack() with no arguments returns empty tuple."""
        result = params.unpack()

        assert result == ()
        assert isinstance(result, tuple)

    @pytest.mark.smoke
    def test_unpack_raises_keyerror_for_missing_parameter(self, params):
        """T006: unpack() raises KeyError for non-existent parameter names."""
        with pytest.raises(KeyError) as exc_info:
            params.unpack("x", "nonexistent", "tau0")

        assert "nonexistent" in str(exc_info.value)

    @pytest.mark.smoke
    def test_unpack_error_message_includes_available_names(self, params):
        """T007: KeyError message lists available parameter names."""
        with pytest.raises(KeyError) as exc_info:
            params.unpack("missing_param")

        error_msg = str(exc_info.value)
        # Error message should mention available parameters for debugging
        assert "x" in error_msg or "Available" in error_msg or "available" in error_msg

    def test_unpack_with_duplicate_names_returns_duplicates(self, params):
        """T007a: unpack() with duplicate names returns the same value multiple times."""
        x1, x2, G0 = params.unpack("x", "x", "G0")

        assert x1 == 1.5
        assert x2 == 1.5
        assert G0 == 100.0
        assert x1 == x2

    def test_unpack_with_none_value_returns_none(self):
        """T007b: unpack() returns None as-is for parameters with None values."""
        ps = ParameterSet()
        ps.add("nullable", value=None)
        ps.add("normal", value=5.0)

        nullable, normal = ps.unpack("nullable", "normal")

        assert nullable is None
        assert normal == 5.0

    def test_unpack_with_all_param_types(self):
        """T007c: unpack() works with all parameter types (float, int, bounded)."""
        ps = ParameterSet()
        ps.add("float_param", value=3.14)
        ps.add("int_param", value=42)
        ps.add("bounded_param", value=0.5, bounds=(0.0, 1.0))

        float_val, int_val, bounded_val = ps.unpack(
            "float_param", "int_param", "bounded_param"
        )

        assert float_val == 3.14
        assert int_val == 42
        assert bounded_val == 0.5


class TestSetValuesJointRelativeConstraint:
    """set_values must validate against the post-update set, atomically."""

    @staticmethod
    def _make():
        ps = ParameterSet()
        ps.add("tau1", value=1.0, bounds=(0.0, 100.0))
        ps.add(
            "tau2",
            value=2.0,
            bounds=(0.0, 100.0),
            constraints=[
                ParameterConstraint(
                    type="relative", relation="greater_than", other_param="tau1"
                )
            ],
        )
        return ps

    def test_valid_joint_update_accepted(self):
        ps = self._make()
        ps.set_values([5.0, 10.0])
        assert ps.get_value("tau1") == 5.0  # nosec B101
        assert ps.get_value("tau2") == 10.0  # nosec B101
        ps.set_values({"tau1": 20.0, "tau2": 30.0})
        assert ps.get_value("tau2") == 30.0  # nosec B101

    def test_invalid_joint_update_rejected_atomically(self):
        ps = self._make()
        with pytest.raises(ValueError):
            ps.set_values([10.0, 5.0])
        assert ps.get_value("tau1") == 1.0  # nosec B101
        assert ps.get_value("tau2") == 2.0  # nosec B101


class TestNoneBoundsAsUnbounded:
    """bounds=(lo, None) / (None, hi) mean unbounded on that side."""

    def test_none_side_normalized_to_inf(self):
        from rheojax.core.parameters import Parameter

        assert Parameter("a", bounds=(1e3, None)).bounds == (1e3, float("inf"))
        assert Parameter("b", bounds=(None, 5.0)).bounds == (float("-inf"), 5.0)
        p = Parameter("c", value=1.0)
        p.bounds = (None, 10.0)
        assert p.bounds == (float("-inf"), 10.0)
        assert p.validate(-1e30) and not p.validate(11.0)

    def test_set_bounds_and_default_value(self):
        ps = ParameterSet()
        ps.add("x", bounds=(2.0, None))
        ps.add("y", bounds=(None, -2.0))
        ps.add("z", bounds=(None, None))
        ps.set_bounds("z", (None, 3.0))
        vals = ps.get_values()
        assert np.all(np.isfinite(vals))  # nosec B101
        assert vals[0] > 2.0 and vals[1] < -2.0  # nosec B101

    def test_round_trip_none_and_inf(self):
        import json

        from rheojax.core.parameters import Parameter

        p = Parameter("G0", value=1e5, bounds=(1e3, float("inf")))
        d = p.to_dict()
        assert d["bounds"] == (1e3, None)  # nosec B101
        json.dumps(d, allow_nan=False)  # strict-JSON safe
        q = Parameter.from_dict(d)
        assert q.bounds == (1e3, float("inf"))  # nosec B101
        assert q.to_dict() == d  # nosec B101

    def test_invalid_bounds_still_rejected(self):
        from rheojax.core.parameters import Parameter

        with pytest.raises(ValueError):
            Parameter("a", bounds=(5.0, None)).bounds = (5.0, 1.0)
        with pytest.raises(ValueError):
            Parameter("b", bounds=(float("nan"), 1.0))
