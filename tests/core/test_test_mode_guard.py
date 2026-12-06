"""BaseModel.predict/fit must reject a test_mode the model never declared."""

from __future__ import annotations

import numpy as np
import pytest

from rheojax.core.base import BaseModel
from rheojax.core.inventory import Protocol
from rheojax.core.registry import ModelRegistry
from rheojax.core.test_modes import TestModeEnum, check_test_mode_supported

_FAST_FAMILIES = (
    "rheojax.models.classical.",
    "rheojax.models.fractional.",
    "rheojax.models.flow.",
    "rheojax.models.multimode.",
)
_X = np.logspace(-1, 1, 5)


def _all_models() -> list[str]:
    return sorted(ModelRegistry.list_models())


@pytest.mark.smoke
@pytest.mark.parametrize(
    "name,bad_mode",
    [
        ("fractional_maxwell_model", "bogus"),
        ("fractional_maxwell_model", "laos"),
        ("fractional_burgers", "bogus"),
        ("fractional_burgers", "flow_curve"),
        ("carreau", "oscillation"),
        ("carreau", "bogus"),
        ("bingham", "relaxation"),
        ("bingham", "startup"),
    ],
)
def test_unsupported_mode_raises(name, bad_mode):
    model = ModelRegistry.create(name)
    with pytest.raises(ValueError, match=bad_mode) as exc:
        model.predict(_X, test_mode=bad_mode)
    assert type(model).__name__ in str(exc.value)
    assert "supported protocols" in str(exc.value)
    with pytest.raises(ValueError, match="supported protocols"):
        model.fit(_X, np.ones_like(_X), test_mode=bad_mode)
    with pytest.raises(ValueError, match="supported protocols"):
        model.fit_bayesian(
            _X, np.ones_like(_X), test_mode=bad_mode, num_warmup=1, num_samples=1
        )


@pytest.mark.smoke
def test_rheodata_declared_mode_is_checked():
    from rheojax.core.data import RheoData

    model = ModelRegistry.create("carreau")
    data = RheoData(
        x=_X,
        y=np.ones_like(_X),
        metadata={"test_mode": "relaxation"},
        validate=False,
    )
    with pytest.raises(ValueError, match="supported protocols"):
        model.predict(data)


@pytest.mark.smoke
@pytest.mark.parametrize("alias", ["rotation", "steady_shear", "flow", "FLOW_CURVE"])
def test_flow_aliases_accepted(alias):
    y = np.asarray(ModelRegistry.create("carreau").predict(_X, test_mode=alias))
    assert y.shape == _X.shape


@pytest.mark.smoke
def test_saos_alias_maps_to_oscillation():
    model = ModelRegistry.create("maxwell")
    check_test_mode_supported(type(model), "saos")


@pytest.mark.smoke
def test_undeclared_models_are_not_restricted():
    class _Anon(BaseModel):
        def _fit(self, X, y, **kwargs):
            return self

        def _predict(self, X, **kwargs):
            return np.asarray(X)

    out = _Anon().predict(_X, test_mode="anything_goes")
    np.testing.assert_allclose(out, _X)


@pytest.mark.smoke
def test_every_registered_model_declared_vs_undeclared_modes():
    """The guard agrees with the registry for every model and every protocol."""
    checked = 0
    for name in _all_models():
        cls = ModelRegistry.get_info(name).plugin_class
        declared = ModelRegistry.declared_protocols(cls)
        if not declared:
            continue
        for mode in TestModeEnum:
            if mode == TestModeEnum.UNKNOWN:
                continue
            proto = mode.to_protocol()
            if proto in declared:
                check_test_mode_supported(cls, mode)
                check_test_mode_supported(cls, mode.value)
            else:
                with pytest.raises(ValueError, match=cls.__name__):
                    check_test_mode_supported(cls, mode)
            checked += 1
    assert checked > 100


@pytest.mark.parametrize("name", _all_models())
def test_declared_protocols_predict_smoke(name):
    """Fast model families still predict in every protocol they declare."""
    info = ModelRegistry.get_info(name)
    if not info.plugin_class.__module__.startswith(_FAST_FAMILIES):
        pytest.skip("slow family: covered by check_test_mode_supported loop")
    model = ModelRegistry.create(name)
    for proto in info.protocols:
        if proto in (Protocol.STARTUP, Protocol.LAOS):
            continue  # need protocol-specific inputs
        y = np.asarray(model.predict(_X, test_mode=proto.value))
        assert y.shape[0] == _X.shape[0]
        assert np.all(np.isfinite(y)), (name, proto)


@pytest.mark.smoke
@pytest.mark.parametrize("spelling", ["stress_relaxation", "oscillation_amplitude"])
def test_unknown_metadata_spelling_falls_through_to_autodetect(spelling):
    from rheojax.core.data import RheoData

    t = np.logspace(-2, 1, 30)
    data = RheoData(
        x=t,
        y=1e3 * np.exp(-t / 0.5),
        domain="time",
        metadata={"test_mode": spelling},
    )
    ModelRegistry.create("maxwell").fit(data)  # must not raise
    with pytest.raises(ValueError, match="supported protocols"):
        ModelRegistry.create("maxwell").fit(t, data.y, test_mode=spelling)


@pytest.mark.smoke
def test_known_but_undeclared_metadata_mode_still_rejected():
    from rheojax.core.data import RheoData

    data = RheoData(
        x=_X, y=np.ones_like(_X), metadata={"test_mode": "oscillation"}, validate=False
    )
    with pytest.raises(ValueError, match="supported protocols"):
        ModelRegistry.create("carreau").predict(data)


@pytest.mark.smoke
def test_oscillation_laos_alias_resolves_to_laos():
    from rheojax.core.inventory import Protocol

    for name in _all_models():
        cls = ModelRegistry.get_info(name).plugin_class
        if Protocol.LAOS in ModelRegistry.declared_protocols(cls):
            check_test_mode_supported(cls, "oscillation_laos")
    with pytest.raises(ValueError, match="supported protocols"):
        check_test_mode_supported(
            type(ModelRegistry.create("carreau")), "oscillation_laos"
        )
