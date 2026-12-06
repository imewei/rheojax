"""Tests for TransformService parameter spec completeness."""

import numpy as np

from rheojax.core.data import RheoData
from rheojax.gui.services.transform_service import TransformService


def test_srfs_service_passes_the_requested_shift_parameters():
    omega = np.array([1.0, 10.0])
    sweeps = [
        RheoData(
            x=omega,
            y=np.array([1.0 + 1.0j, 2.0 + 0.5j]),
            x_units="rad/s",
            domain="frequency",
            metadata={"reference_gamma_dot": rate},
        )
        for rate in (1.0, 10.0)
    ]
    master, info = TransformService().apply_transform(
        "srfs", sweeps, {"reference_gamma_dot": 1.0, "x": 1.5, "tau0": 0.01}
    )
    np.testing.assert_allclose(info["shift_factors"][10.0], np.sqrt(10))
    np.testing.assert_allclose(master.x, np.sort(np.r_[omega, omega * np.sqrt(10)]))


def test_all_params_have_label_and_type():
    """Every param spec must have 'label' and 'type' keys."""
    service = TransformService()
    for transform_key in service.get_available_transforms():
        params = service.get_transform_params(transform_key)
        for param_name, spec in params.items():
            assert "type" in spec, f"{transform_key}.{param_name} missing 'type'"
            assert "label" in spec, f"{transform_key}.{param_name} missing 'label'"
            assert "default" in spec, f"{transform_key}.{param_name} missing 'default'"


def test_numeric_params_have_range():
    """Float and int params must have a 'range' tuple."""
    service = TransformService()
    for transform_key in service.get_available_transforms():
        params = service.get_transform_params(transform_key)
        for param_name, spec in params.items():
            if spec["type"] in ("float", "int"):
                assert "range" in spec, (
                    f"{transform_key}.{param_name} (type={spec['type']}) missing 'range'"
                )
                assert len(spec["range"]) == 2, (
                    f"{transform_key}.{param_name} 'range' must be (min, max) tuple"
                )


def test_choice_params_have_choices():
    """Choice params must have a 'choices' list."""
    service = TransformService()
    for transform_key in service.get_available_transforms():
        params = service.get_transform_params(transform_key)
        for param_name, spec in params.items():
            if spec["type"] == "choice":
                assert "choices" in spec, (
                    f"{transform_key}.{param_name} missing 'choices'"
                )
                assert len(spec["choices"]) >= 2, (
                    f"{transform_key}.{param_name} must have at least 2 choices"
                )


def test_mastercurve_has_shift_method():
    """Mastercurve must include shift_method param (was in UI but missing from service)."""
    service = TransformService()
    params = service.get_transform_params("mastercurve")
    assert "shift_method" in params
    assert params["shift_method"]["type"] == "choice"


def test_derivative_params_match_smooth_derivative_signature():
    """No no-op controls: SmoothDerivative accepts neither mode nor validate_window."""
    params = TransformService().get_transform_params("derivative")
    assert "mode" not in params
    assert "validate_window" not in params


def test_get_transform_metadata_returns_all_transforms():
    """get_transform_metadata() returns metadata for all registered transforms."""
    service = TransformService()
    metadata = service.get_transform_metadata()
    keys = service.get_available_transforms()
    # Aliases in _transforms may not have display metadata;
    # every metadata entry must correspond to a known key.
    assert len(metadata) <= len(keys)
    assert all(m["key"] in keys for m in metadata)
    for entry in metadata:
        assert "key" in entry
        assert "name" in entry
        assert "description" in entry
        assert "requires_multiple" in entry
        assert isinstance(entry["requires_multiple"], bool)


def test_multi_dataset_transforms_flagged():
    """Mastercurve and SRFS must be flagged as requires_multiple."""
    service = TransformService()
    metadata = service.get_transform_metadata()
    multi = {m["key"] for m in metadata if m["requires_multiple"]}
    assert "mastercurve" in multi
    assert "srfs" in multi


import numpy as np

from rheojax.core.data import RheoData


def test_preview_returns_plot_data():
    """preview_transform returns x/y arrays for Before and After."""
    service = TransformService()
    x = np.linspace(0, 10, 200)
    y = np.sin(2 * np.pi * x) + 0.5 * np.sin(4 * np.pi * x)
    data = RheoData(x=x, y=y)

    result = service.preview_transform(
        "derivative",
        data,
        {
            "order": 1,
            "window_length": 11,
            "poly_order": 3,
            "method": "savgol",
            "smooth_before": False,
            "smooth_after": False,
        },
    )
    assert "x_before" in result
    assert "y_before" in result
    assert "x_after" in result
    assert "y_after" in result
    assert len(result["x_after"]) > 0
    assert "error" not in result


def test_preview_returns_error_on_failure():
    """preview_transform returns error dict on failure, not exception."""
    service = TransformService()
    # Use a non-existent transform name to guarantee apply_transform raises
    data = RheoData(x=np.array([1.0, 2.0]), y=np.array([1.0, 2.0]))
    result = service.preview_transform("nonexistent_transform", data, {})
    assert "error" in result
    assert isinstance(result["error"], str)


def _tts_sets(temps):
    x = np.geomspace(1, 10, 8)
    return [
        RheoData(
            x=x, y=x, domain="frequency", metadata={"temperature": T}, validate=False
        )
        for T in temps
    ]


def test_mastercurve_service_rejects_incomplete_wlf_pair():
    import pytest

    for params in ({"C1": 4.0}, {"C2": 90.0}):
        with pytest.raises(ValueError, match="both WLF constants"):
            TransformService().apply_transform(
                "mastercurve",
                _tts_sets([290.0, 300.0, 310.0]),
                {"reference_temp": 300.0, **params},
            )


def test_mastercurve_service_preserves_explicit_pair():
    _, info = TransformService().apply_transform(
        "mastercurve",
        _tts_sets([290.0, 300.0, 310.0]),
        {"reference_temp": 300.0, "C1": 8.0, "C2": 90.0},
    )
    np.testing.assert_allclose(
        np.log10(info["shift_factors"][310.0]), -8.0 * 10 / 100.0, atol=1e-12
    )


def test_mastercurve_service_fit_preconditions_match_pipeline():
    import pytest

    for temps in ([310.0], [310.0, 310.0, 310.0], [300.0, 310.0]):
        with pytest.raises(ValueError, match="not identifiable"):
            TransformService().apply_transform(
                "mastercurve", _tts_sets(temps), {"reference_temp": 300.0}
            )


def test_mastercurve_service_fits_constants_from_data_when_unset():
    import pytest

    c1, c2, t_ref = 8.0, 90.0, 300.0
    temps = [280.0, 290.0, 300.0, 310.0, 320.0, 340.0]
    w = np.logspace(-1, 2, 25)

    def log_a(t, k1=c1, k2=c2):
        return -k1 * (t - t_ref) / (k2 + t - t_ref)

    sets = []
    for t in temps:
        wr = w * 10 ** log_a(t)
        sets.append(
            RheoData(
                x=w,
                y=1e5 * wr**2 / (1 + wr**2),
                domain="frequency",
                metadata={"temperature": t},
                validate=False,
            )
        )
    _, info = TransformService().apply_transform(
        "mastercurve", sets, {"reference_temp": t_ref}
    )
    for t, a_t in info["shift_factors"].items():
        assert np.log10(a_t) == pytest.approx(log_a(t), abs=0.02)
        if t != t_ref:  # clearly not the textbook 17.44 / 51.6 K result
            assert abs(np.log10(a_t) - log_a(t, 17.44, 51.6)) > 0.5


def test_mastercurve_exposes_optional_wlf_pair():
    # Two-curve WLF users are told to "Supply C1 and C2 explicitly"; the GUI
    # form is built only from this schema, so the pair must be in it.
    params = TransformService().get_transform_params("mastercurve")
    for key in ("C1", "C2"):
        assert params[key]["type"] == "float"
        assert params[key]["optional"] is True
        assert params[key]["default"] is None  # None => fit from data


def test_mastercurve_two_curves_with_form_supplied_pair():
    params = TransformService().get_transform_params("mastercurve")
    config = {k: spec["default"] for k, spec in params.items()}
    config.update(reference_temp=300.0, C1=8.0, C2=90.0)
    _, info = TransformService().apply_transform(
        "mastercurve", _tts_sets([300.0, 310.0]), config
    )
    np.testing.assert_allclose(np.log10(info["shift_factors"][310.0]), -0.8, atol=1e-12)
