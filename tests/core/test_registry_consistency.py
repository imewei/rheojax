"""Registry consistency tests using static analysis.

This module uses introspection to verify that models declaring protocols have
corresponding implementation evidence, without actually running the models.

Test Design:
    - Uses inspect.getsource() to analyze _predict method implementations
    - Searches for test_mode dispatch patterns (if/elif chains, match statements)
    - Checks for dedicated predict_* methods (predict_flow_curve, etc.)
    - Falls back to an AST scan of the model's class hierarchy (code only:
      docstrings and the registration decorator are excluded) for methods
      named after the protocol or literals/attributes naming it
    - Fails on any declared protocol without evidence

Markers:
    - @pytest.mark.smoke: Fast introspection-only tests

Usage:
    pytest tests/core/test_registry_consistency.py -v
"""

import ast
import inspect
import re
import textwrap

import pytest

# Force registration of all models
import rheojax.models  # noqa: F401
from rheojax.core.inventory import Protocol
from rheojax.core.registry import ModelRegistry


def get_predict_source(model_class: type) -> str | None:
    """Get the source code of a model's _predict method.

    Args:
        model_class: The model class to inspect

    Returns:
        Source code string or None if not available
    """
    # Try to get _predict method
    method = getattr(model_class, "_predict", None)
    if method is None:
        return None

    try:
        return inspect.getsource(method)
    except (OSError, TypeError):
        # Source not available (e.g., built-in, C extension)
        return None


def find_test_mode_patterns(source: str) -> set[str]:
    """Find test_mode values referenced in source code.

    Searches for patterns like:
        - test_mode == "relaxation"
        - test_mode == 'creep'
        - test_mode in ["relaxation", "creep"]
        - test_mode in ("relaxation", "creep")
        - match test_mode: case "relaxation":

    Args:
        source: Source code string

    Returns:
        Set of test_mode values found
    """
    modes = set()

    # Pattern: test_mode == "value" or test_mode == 'value'
    pattern_eq = r'test_mode\s*==\s*["\'](\w+)["\']'
    modes.update(re.findall(pattern_eq, source))

    # Pattern: test_mode in ["val1", "val2"] or test_mode in ("val1", "val2")
    pattern_in = r"test_mode\s+in\s*[\[\(]([^\]\)]+)[\]\)]"
    for match in re.findall(pattern_in, source):
        # Extract quoted strings from the list
        modes.update(re.findall(r'["\'](\w+)["\']', match))

    # Pattern: case "value": (for match statements)
    pattern_case = r'case\s+["\'](\w+)["\']:'
    modes.update(re.findall(pattern_case, source))

    # Pattern: elif mode == "value" (common shorthand)
    pattern_mode = r'mode\s*==\s*["\'](\w+)["\']'
    modes.update(re.findall(pattern_mode, source))

    # Pattern: if "value" in test_mode (reverse check)
    pattern_reverse = r'["\'](\w+)["\']\s+in\s+test_mode'
    modes.update(re.findall(pattern_reverse, source))

    return modes


def has_predict_method(model_class: type, protocol: Protocol) -> bool:
    """Check if model has a dedicated predict_* method for the protocol.

    Args:
        model_class: The model class to check
        protocol: The protocol to look for

    Returns:
        True if a predict_<protocol_value> method exists
    """
    method_name = f"predict_{protocol.value}"
    return hasattr(model_class, method_name) and callable(
        getattr(model_class, method_name)
    )


def get_implementation_evidence(
    model_class: type, protocol: Protocol
) -> tuple[bool, str]:
    """Check for evidence that a protocol is implemented.

    Args:
        model_class: The model class to analyze
        protocol: The protocol to check

    Returns:
        Tuple of (has_evidence, evidence_type)
        evidence_type is one of: "dedicated_method", "test_mode_dispatch",
                                 "inherited", "none"
    """
    # Check 1: Dedicated predict_* method
    if has_predict_method(model_class, protocol):
        return True, "dedicated_method"

    # Check 2: test_mode dispatch in _predict source
    source = get_predict_source(model_class)
    if source:
        modes_found = find_test_mode_patterns(source)
        if protocol.value in modes_found:
            return True, "test_mode_dispatch"

    # Check 3: Inherited implementation (check MRO)
    for base_class in model_class.__mro__[1:]:
        if base_class.__name__ in ("object", "BaseModel", "BayesianMixin"):
            continue

        # Check if base class has dedicated method
        if has_predict_method(base_class, protocol):
            return True, "inherited"

        # Check if base class has test_mode dispatch
        base_source = get_predict_source(base_class)
        if base_source:
            modes_found = find_test_mode_patterns(base_source)
            if protocol.value in modes_found:
                return True, "inherited"

    # Check 4: code (not docs, not the registration decorator) anywhere in the
    # model's own class hierarchy that names the protocol
    if has_code_reference(model_class, protocol):
        return True, "code_reference"

    return False, "none"


# Spellings accepted for each protocol by rheojax.core.test_modes aliases
_PROTOCOL_SPELLINGS: dict[str, set[str]] = {
    "flow_curve": {"flow_curve", "rotation", "steady_shear", "flow"},
    "oscillation": {"oscillation", "saos"},
    "laos": {"laos", "oscillation_laos"},
}


def has_code_reference(model_class: type, protocol: Protocol) -> bool:
    """True if a class in the model's rheojax.models MRO references the protocol.

    A reference is a method whose name contains the protocol spelling (e.g.
    ``_predict_relaxation``, ``simulate_startup``), a string literal equal to
    it, or an attribute named after it (``TestModeEnum.CREEP``). Docstrings
    and class decorators are removed first, so the ``protocols=[...]``
    declaration itself never counts as evidence.
    """
    names = _PROTOCOL_SPELLINGS.get(protocol.value, {protocol.value})
    for base in model_class.__mro__:
        if not base.__module__.startswith("rheojax.models"):
            continue
        try:
            tree = ast.parse(textwrap.dedent(inspect.getsource(base)))
        except (OSError, TypeError, SyntaxError):
            continue
        cdef = tree.body[0]
        if isinstance(cdef, ast.ClassDef):
            cdef.decorator_list = []
        scopes = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        for node in list(ast.walk(cdef)):
            if isinstance(node, scopes) and ast.get_docstring(node) is not None:
                node.body = node.body[1:] or [ast.Pass()]
        for node in ast.walk(cdef):
            if isinstance(node, scopes):
                if any(n in node.name for n in names):
                    return True
            elif isinstance(node, ast.Constant) and node.value in names:
                return True
            elif isinstance(node, ast.Attribute) and node.attr.lower() in names:
                return True
    return False


@pytest.mark.smoke
class TestRegistryConsistency:
    """Verify registry declarations match implementation evidence."""

    def test_all_models_have_protocols_declared(self):
        """Every registered model should declare at least one protocol."""
        # Exclude test fixture models registered in test files
        test_models = {"simple_test_model"}
        models_without_protocols = []

        for model_name in ModelRegistry.list_models():
            if model_name in test_models:
                continue
            info = ModelRegistry.get_info(model_name)
            if not info or not info.protocols:
                models_without_protocols.append(model_name)

        # This is a hard requirement - all models must declare protocols
        assert not models_without_protocols, (
            f"Models without declared protocols: {models_without_protocols}\n"
            "All models must declare supported protocols in @ModelRegistry.register()"
        )

    @pytest.mark.parametrize("model_name", ModelRegistry.list_models())
    def test_protocol_implementation_evidence(self, model_name: str):
        """Every declared protocol must have implementation evidence.

        Evidence is a dedicated predict_* method, a test_mode dispatch in a
        _predict, or a code reference in the model's class hierarchy (see
        has_code_reference). Models without declared protocols are covered by
        test_all_models_have_protocols_declared.
        """
        info = ModelRegistry.get_info(model_name)
        if not info or not info.protocols:
            pytest.skip(f"No protocols declared for {model_name}")

        missing_evidence = [
            protocol.value
            for protocol in info.protocols
            if not get_implementation_evidence(info.plugin_class, protocol)[0]
        ]
        assert not missing_evidence, (
            f"{model_name}: no implementation evidence for declared protocols "
            f"{missing_evidence}"
        )

    def test_evidence_check_rejects_unimplemented_protocols(self):
        """Negative control: protocols a model neither declares nor implements
        yield no evidence, so the check above can fail."""
        maxwell = ModelRegistry.get_info("maxwell").plugin_class
        power_law = ModelRegistry.get_info("power_law").plugin_class
        assert not get_implementation_evidence(maxwell, Protocol.STARTUP)[0]
        assert not get_implementation_evidence(maxwell, Protocol.LAOS)[0]
        assert not get_implementation_evidence(power_law, Protocol.CREEP)[0]

    def test_registered_models_count(self):
        """Verify expected number of models are registered."""
        models = ModelRegistry.list_models()

        # Based on models/__init__.py, expect 27+ models
        assert len(models) >= 27, (
            f"Expected at least 27 registered models, found {len(models)}.\n"
            f"Registered: {sorted(models)}"
        )

    def test_protocol_coverage(self):
        """Check that all Protocol enum values have at least one model."""
        protocol_models: dict[Protocol, list[str]] = {p: [] for p in Protocol}

        for model_name in ModelRegistry.list_models():
            info = ModelRegistry.get_info(model_name)
            if info and info.protocols:
                for protocol in info.protocols:
                    protocol_models[protocol].append(model_name)

        # All protocols should have at least one model
        empty_protocols = [
            p.value for p, models in protocol_models.items() if not models
        ]

        assert not empty_protocols, (
            f"Protocols with no registered models: {empty_protocols}"
        )


@pytest.mark.smoke
class TestIntrospectionHelpers:
    """Test the introspection helper functions themselves."""

    def test_find_test_mode_patterns_equality(self):
        """Test detection of == patterns."""
        source = """
        if test_mode == "relaxation":
            return self._predict_relaxation(X)
        elif test_mode == 'creep':
            return self._predict_creep(X)
        """
        modes = find_test_mode_patterns(source)
        assert "relaxation" in modes
        assert "creep" in modes

    def test_find_test_mode_patterns_in_list(self):
        """Test detection of 'in [...]' patterns."""
        source = """
        if test_mode in ["relaxation", "creep"]:
            return self._predict_transient(X)
        elif test_mode in ("oscillation", "laos"):
            return self._predict_oscillatory(X)
        """
        modes = find_test_mode_patterns(source)
        assert "relaxation" in modes
        assert "creep" in modes
        assert "oscillation" in modes
        assert "laos" in modes

    def test_find_test_mode_patterns_mode_shorthand(self):
        """Test detection of 'mode ==' shorthand patterns."""
        source = """
        mode = test_mode or "relaxation"
        if mode == "flow_curve":
            return self._flow_curve(X)
        """
        modes = find_test_mode_patterns(source)
        assert "flow_curve" in modes

    def test_get_predict_source_real_model(self):
        """Test getting source from a real model."""
        from rheojax.models import Maxwell

        source = get_predict_source(Maxwell)
        # Maxwell should have _predict method with source
        assert source is not None
        assert "def _predict" in source or "test_mode" in source

    def test_has_predict_method(self):
        """Test detection of dedicated predict_* methods."""
        from rheojax.models.ikh import MLIKH

        # MLIKH has predict_flow_curve, predict_startup, etc.
        assert has_predict_method(MLIKH, Protocol.FLOW_CURVE)
        assert has_predict_method(MLIKH, Protocol.STARTUP)
        assert has_predict_method(MLIKH, Protocol.RELAXATION)
