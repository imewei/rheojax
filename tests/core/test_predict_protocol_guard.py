"""predict() rejects an explicit protocol the model does not declare.

Before this guard several models answered an unsupported ``test_mode`` with
another protocol's response (a flow model returned a viscosity for
``'oscillation'``). The F-S Local LAOS branch also ignored ``gamma_0``/``omega``
passed to ``predict``.
"""

import numpy as np
import pytest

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
        with pytest.raises(ValueError, match="test mode .* is not supported"):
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

    def test_unregistered_subclass_is_not_checked(self):
        class CarreauVariant(Carreau):
            """Not registered, so the registry declares nothing for it."""

        y = np.asarray(CarreauVariant().predict(X, test_mode="oscillation"))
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
