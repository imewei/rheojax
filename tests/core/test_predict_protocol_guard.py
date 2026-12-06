"""predict() rejects an explicit protocol the model does not declare.

Before this guard several models answered an unsupported ``test_mode`` with
another protocol's response (a flow model returned a viscosity for
``'oscillation'``). The F-S Local LAOS branch also ignored ``gamma_0``/``omega``
passed to ``predict``.
"""

import numpy as np
import pytest

from rheojax.core.base import BaseModel
from rheojax.core.registry import ModelRegistry
from rheojax.models import Carreau

X = np.logspace(-1, 1, 5)


@pytest.mark.smoke
class TestDeclaredProtocolGuard:
    @pytest.mark.parametrize(
        ("name", "mode"),
        [
            ("carreau", "oscillation"),
            ("carreau", "creep"),
            ("power_law", "relaxation"),
            ("fractional_maxwell_model", "flow_curve"),
            ("fractional_maxwell_model", "laos"),
            ("maxwell", "startup"),
            ("fluidity_saramito_nonlocal", "oscillation"),
        ],
    )
    def test_unsupported_mode_raises(self, name, mode):
        model = ModelRegistry.create(name)
        with pytest.raises(ValueError, match="does not support test_mode"):
            model.predict(X, test_mode=mode)

    @pytest.mark.parametrize("mode", ["flow_curve", "rotation", "flow", "steady_shear"])
    def test_flow_aliases_are_accepted(self, mode):
        y = np.asarray(ModelRegistry.create("carreau").predict(X, test_mode=mode))
        assert y.shape == X.shape
        assert np.all(np.isfinite(y))

    def test_no_explicit_mode_is_not_checked(self):
        y = np.asarray(ModelRegistry.create("carreau").predict(X))
        assert y.shape == X.shape

    def test_declared_mode_still_works(self):
        y = ModelRegistry.create("fractional_maxwell_model").predict(
            X, test_mode="oscillation"
        )
        assert np.asarray(y).shape == X.shape

    def test_unregistered_subclass_is_checked_against_its_registered_base(self):
        class CarreauVariant(Carreau):
            """Not registered itself; inherits Carreau's declaration."""

        with pytest.raises(ValueError, match="does not support test_mode"):
            CarreauVariant().predict(X, test_mode="oscillation")
        y = np.asarray(CarreauVariant().predict(X, test_mode="flow_curve"))
        assert y.shape == X.shape


@pytest.mark.smoke
class TestFluiditySaramitoLocalLaosKwargs:
    t = np.linspace(0.0, 12.0, 60)

    def test_predict_honours_gamma_0_and_omega(self):
        model = ModelRegistry.create("fluidity_saramito_local")
        big = np.asarray(
            model.predict(self.t, test_mode="laos", gamma_0=0.5, omega=1.0)
        )
        small = np.asarray(
            model.predict(self.t, test_mode="laos", gamma_0=0.1, omega=1.0)
        )
        assert np.all(np.isfinite(big))
        assert np.max(np.abs(big)) > 1.5 * np.max(np.abs(small))

    def test_missing_amplitude_still_raises(self):
        model = ModelRegistry.create("fluidity_saramito_local")
        with pytest.raises(ValueError, match="requires gamma_0 and omega"):
            model.predict(self.t, test_mode="laos")


@pytest.mark.smoke
class TestSPPOscillationAlias:
    """SPP Yield Stress keeps 'oscillation' as the LAOS amplitude-sweep spelling."""

    gamma_0 = np.logspace(-2, 0, 4)

    def test_explicit_oscillation_equals_laos(self):
        model = ModelRegistry.create("spp_yield_stress")
        osc = np.asarray(model.predict(self.gamma_0, test_mode="oscillation"))
        laos = np.asarray(model.predict(self.gamma_0, test_mode="laos"))
        assert np.all(np.isfinite(osc))
        np.testing.assert_allclose(osc, laos)

    def test_rheodata_declaring_oscillation_is_accepted(self):
        from rheojax.core.data import RheoData

        model = ModelRegistry.create("spp_yield_stress")
        data = RheoData(
            x=self.gamma_0,
            y=np.ones_like(self.gamma_0),
            metadata={"test_mode": "oscillation"},
        )
        osc = np.asarray(model.predict(data))
        laos = np.asarray(model.predict(self.gamma_0, test_mode="laos"))
        np.testing.assert_allclose(osc, laos)

    def test_other_models_still_reject_oscillation(self):
        with pytest.raises(ValueError, match="does not support test_mode"):
            ModelRegistry.create("carreau").predict(X, test_mode="oscillation")


@pytest.mark.smoke
class TestLiveRegistryDeclarations:
    """The guard reads the registry at call time: no stale cache, all aliases."""

    @staticmethod
    def _variant():
        class Variant(BaseModel):
            """Unregistered model; registered below under test."""

            def _fit(self, X, y, **kwargs):
                return self

            def _predict(self, X, **kwargs):
                return np.ones_like(np.asarray(X, dtype=float))

        return Variant

    def test_late_registration_and_unregistering_take_effect(self):
        cls = self._variant()
        assert np.asarray(cls().predict(X, test_mode="oscillation")).shape == X.shape
        ModelRegistry.register("guard_test_late", protocols=["flow_curve"])(cls)
        try:
            with pytest.raises(ValueError, match="does not support test_mode"):
                cls().predict(X, test_mode="oscillation")
        finally:
            ModelRegistry.unregister("guard_test_late")
        assert np.asarray(cls().predict(X, test_mode="oscillation")).shape == X.shape

    def test_all_registered_names_contribute(self):
        cls = self._variant()
        ModelRegistry.register("guard_test_a", protocols=["flow_curve"])(cls)
        ModelRegistry.register("guard_test_b", protocols=["oscillation"])(cls)
        try:
            assert ModelRegistry.declared_protocols(cls) == {
                "flow_curve",
                "oscillation",
            }
            y = np.asarray(cls().predict(X, test_mode="oscillation"))
            assert y.shape == X.shape
            with pytest.raises(ValueError, match="does not support test_mode"):
                cls().predict(X, test_mode="creep")
        finally:
            ModelRegistry.unregister("guard_test_a")
            ModelRegistry.unregister("guard_test_b")

    def test_unregistered_class_declares_nothing(self):
        assert ModelRegistry.declared_protocols(self._variant()) == frozenset()

    def test_unregistered_subclass_inherits_its_registered_base(self):
        """A subclass cannot bypass the guard by not being registered itself."""

        class CarreauChild(Carreau):
            pass

        assert ModelRegistry.declared_protocols(CarreauChild) == (
            ModelRegistry.declared_protocols(Carreau)
        )
        with pytest.raises(ValueError, match="does not support test_mode"):
            CarreauChild().predict(X, test_mode="oscillation")

    def test_empty_registration_still_inherits_the_base_declaration(self):
        class CarreauChild(Carreau):
            pass

        ModelRegistry.register("guard_test_empty", protocols=[])(CarreauChild)
        try:
            assert ModelRegistry.declared_protocols(CarreauChild) == (
                ModelRegistry.declared_protocols(Carreau)
            )
        finally:
            ModelRegistry.unregister("guard_test_empty")

    def test_registering_a_subclass_with_protocols_overrides_its_base(self):
        class CarreauChild(Carreau):
            pass

        ModelRegistry.register("guard_test_child", protocols=["oscillation"])(
            CarreauChild
        )
        try:
            assert {str(p) for p in ModelRegistry.declared_protocols(CarreauChild)} == {
                "oscillation"
            }
            # the parent's declaration is unchanged
            with pytest.raises(ValueError, match="does not support test_mode"):
                Carreau().predict(X, test_mode="oscillation")
        finally:
            ModelRegistry.unregister("guard_test_child")


@pytest.mark.smoke
class TestHzTagIsConverted:
    """A RheoData tagged Hz is read as 2*pi*f rad/s, not as rad/s."""

    f = np.logspace(-1, 1, 6)

    def _data(self, x, units):
        from rheojax.core.data import RheoData

        return RheoData(
            x=x,
            y=np.ones_like(x),
            x_units=units,
            domain="frequency",
            metadata={"test_mode": "oscillation"},
        )

    def test_predict_matches_equivalent_rad_s(self):
        model = ModelRegistry.create("maxwell")
        hz = np.asarray(model.predict(self._data(self.f, "Hz")))
        rad = np.asarray(model.predict(self._data(2 * np.pi * self.f, "rad/s")))
        np.testing.assert_allclose(hz, rad)

    def test_untagged_and_rad_s_are_not_rescaled(self):
        model = ModelRegistry.create("maxwell")
        raw = np.asarray(model.predict(self.f, test_mode="oscillation"))
        tagged = np.asarray(model.predict(self._data(self.f, "rad/s")))
        np.testing.assert_allclose(raw, tagged)
