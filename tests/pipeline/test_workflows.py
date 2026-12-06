"""Tests for specialized workflow pipelines.

This module tests the pre-configured workflow pipelines including
MastercurvePipeline, ModelComparisonPipeline, and conversion pipelines.
"""

import os
import tempfile

import numpy as np
import pytest

from rheojax.core.base import BaseModel
from rheojax.core.data import RheoData
from rheojax.core.registry import ModelRegistry
from rheojax.pipeline.workflows import (
    CreepToRelaxationPipeline,
    FrequencyToTimePipeline,
    MastercurvePipeline,
    ModelComparisonPipeline,
)


# Mock models for testing
class MockMaxwell(BaseModel):
    """Mock Maxwell model."""

    def __init__(self):
        super().__init__()
        self.parameters.add(name="G", value=1000.0, bounds=(0, 1e6))
        self.parameters.add(name="tau", value=1.0, bounds=(0, 100))

    def _fit(self, X, y, **kwargs):
        self.parameters.set_value("G", float(np.max(y)))
        self.parameters.set_value("tau", float(np.mean(X)))
        return self

    def _predict(self, X):
        G = self.parameters.get_value("G")
        tau = self.parameters.get_value("tau")
        return G * np.exp(-X / tau)


class MockZener(BaseModel):
    """Mock Zener model."""

    def __init__(self):
        super().__init__()
        self.parameters.add(name="G1", value=1000.0, bounds=(0, 1e6))
        self.parameters.add(name="G2", value=500.0, bounds=(0, 1e6))
        self.parameters.add(name="tau", value=1.0, bounds=(0, 100))

    def _fit(self, X, y, **kwargs):
        self.parameters.set_value("G1", float(np.max(y) * 0.6))
        self.parameters.set_value("G2", float(np.max(y) * 0.4))
        self.parameters.set_value("tau", float(np.mean(X)))
        return self

    def _predict(self, X):
        G1 = self.parameters.get_value("G1")
        G2 = self.parameters.get_value("G2")
        tau = self.parameters.get_value("tau")
        return G1 + G2 * np.exp(-X / tau)


@pytest.fixture(scope="module", autouse=True)
def register_mock_models():
    """Register mock models."""
    ModelRegistry.register("mock_maxwell")(MockMaxwell)
    ModelRegistry.register("mock_zener")(MockZener)
    yield
    ModelRegistry.unregister("mock_maxwell")
    ModelRegistry.unregister("mock_zener")


@pytest.fixture
def relaxation_data():
    """Create sample relaxation data."""
    t = np.logspace(-2, 2, 50)
    G_t = 1000 * np.exp(-t / 1.0)
    return RheoData(
        x=t,
        y=G_t,
        x_units="s",
        y_units="Pa",
        domain="time",
        metadata={"test_mode": "relaxation"},
        validate=False,
    )


@pytest.fixture
def creep_data():
    """Create sample creep compliance data."""
    t = np.logspace(-2, 2, 50)
    J_t = 1e-3 * (1 + t / 1.0)
    return RheoData(
        x=t,
        y=J_t,
        x_units="s",
        y_units="1/Pa",
        domain="time",
        metadata={"test_mode": "creep"},
        validate=False,
    )


@pytest.fixture
def frequency_data():
    """Create sample frequency domain data."""
    omega = np.logspace(-2, 2, 50)
    G_prime = 1000 * omega**2 / (1 + omega**2)
    G_double_prime = 1000 * omega / (1 + omega**2)
    G_star = G_prime + 1j * G_double_prime
    return RheoData(
        x=omega,
        y=G_star,
        x_units="rad/s",
        y_units="Pa",
        domain="frequency",
        validate=False,
    )


@pytest.fixture
def multi_temp_csv_files():
    """Create temporary CSV files for different temperatures."""
    temps = [273.15, 298.15, 323.15]
    files = []

    for temp in temps:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("time,modulus\n")
            t = np.logspace(-2, 2, 20)
            # Temperature-dependent data with WLF shifts (C1=4, C2=90 K): the
            # pipeline fits (C1, C2), which shifts linear in T cannot identify.
            shift = 10 ** (4.0 * (temp - 298.15) / (90.0 + temp - 298.15))
            G = 1000 * np.exp(-t * shift)
            for x, y in zip(t, G):
                f.write(f"{x},{y}\n")
            files.append(f.name)

    yield files, temps

    # Cleanup
    for f in files:
        if os.path.exists(f):
            os.unlink(f)


class TestMastercurvePipeline:
    """Test mastercurve pipeline."""

    @pytest.mark.smoke
    def test_initialization(self):
        """Test mastercurve pipeline initialization."""
        pipeline = MastercurvePipeline(reference_temp=298.15)
        assert pipeline.reference_temp == 298.15
        assert len(pipeline.shift_factors) == 0

    @pytest.mark.smoke
    def test_run_with_files(self, multi_temp_csv_files):
        """Test running mastercurve with multiple files."""
        files, temps = multi_temp_csv_files

        pipeline = MastercurvePipeline(reference_temp=298.15)
        pipeline.run(
            file_paths=files,
            temperatures=temps,
            format="csv",
            x_col="time",
            y_col="modulus",
        )

        assert pipeline.data is not None
        assert "mastercurve" in pipeline.data.metadata.get("type", "")

    @pytest.mark.smoke
    def test_run_mismatched_lengths(self):
        """Test that mismatched file/temperature lengths raise error."""
        pipeline = MastercurvePipeline()
        with pytest.raises(ValueError, match="Number of files"):
            pipeline.run(["file1.csv"], [273.15, 298.15])

    @pytest.mark.smoke
    def test_shift_factors(self, multi_temp_csv_files):
        """Test shift factor computation."""
        files, temps = multi_temp_csv_files

        pipeline = MastercurvePipeline(reference_temp=298.15)
        pipeline.run(files, temps, format="csv", x_col="time", y_col="modulus")

        shift_factors = pipeline.get_shift_factors()
        assert len(shift_factors) > 0
        # Reference temperature should have shift factor of 1.0
        assert 298.15 in shift_factors
        assert np.isclose(shift_factors[298.15], 1.0)


class TestModelComparisonPipeline:
    """Test model comparison pipeline."""

    def test_initialization(self):
        """Test model comparison pipeline initialization."""
        models = ["mock_maxwell", "mock_zener"]
        pipeline = ModelComparisonPipeline(models)

        assert pipeline.models == models
        assert len(pipeline.results) == 0

    def test_run_comparison(self, relaxation_data):
        """Test running model comparison."""
        pipeline = ModelComparisonPipeline(["mock_maxwell", "mock_zener"])
        pipeline.run(relaxation_data)

        assert len(pipeline.results) == 2
        assert "mock_maxwell" in pipeline.results
        assert "mock_zener" in pipeline.results

    @pytest.mark.smoke
    def test_comparison_metrics(self, relaxation_data):
        """Test that comparison computes metrics."""
        pipeline = ModelComparisonPipeline(["mock_maxwell"])
        pipeline.run(relaxation_data)

        result = pipeline.results["mock_maxwell"]
        assert "rmse" in result
        assert "r_squared" in result
        assert "parameters" in result
        assert "aic" in result

    def test_get_best_model_rmse(self, relaxation_data):
        """Test getting best model by RMSE."""
        pipeline = ModelComparisonPipeline(["mock_maxwell", "mock_zener"])
        pipeline.run(relaxation_data)

        best = pipeline.get_best_model(metric="rmse", minimize=True)
        assert best in ["mock_maxwell", "mock_zener"]

    def test_get_best_model_r_squared(self, relaxation_data):
        """Test getting best model by R²."""
        pipeline = ModelComparisonPipeline(["mock_maxwell", "mock_zener"])
        pipeline.run(relaxation_data)

        best = pipeline.get_best_model(metric="r_squared", minimize=False)
        assert best in ["mock_maxwell", "mock_zener"]

    def test_get_comparison_table(self, relaxation_data):
        """Test getting comparison table."""
        pipeline = ModelComparisonPipeline(["mock_maxwell", "mock_zener"])
        pipeline.run(relaxation_data)

        table = pipeline.get_comparison_table()
        assert len(table) == 2
        assert "mock_maxwell" in table
        assert "rmse" in table["mock_maxwell"]
        assert "r_squared" in table["mock_maxwell"]

    def test_get_model_result(self, relaxation_data):
        """Test getting individual model result."""
        pipeline = ModelComparisonPipeline(["mock_maxwell"])
        pipeline.run(relaxation_data)

        result = pipeline.get_model_result("mock_maxwell")
        assert "model" in result
        assert "parameters" in result
        assert "predictions" in result

    def test_get_model_result_not_found(self, relaxation_data):
        """Test getting non-existent model raises error."""
        pipeline = ModelComparisonPipeline(["mock_maxwell"])
        pipeline.run(relaxation_data)

        with pytest.raises(KeyError):
            pipeline.get_model_result("nonexistent")


class TestCreepToRelaxationPipeline:
    """Test creep to relaxation conversion pipeline."""

    def test_initialization(self):
        """Test pipeline initialization."""
        pipeline = CreepToRelaxationPipeline()
        assert pipeline.data is None

    def test_approximate_conversion(self, creep_data):
        """Test approximate conversion method."""
        pipeline = CreepToRelaxationPipeline()
        pipeline.run(creep_data, method="approximate")

        assert pipeline.data is not None
        assert pipeline.data.metadata.get("test_mode") == "relaxation"
        assert pipeline.data.metadata.get("conversion_method") == "approximate"

    def test_conversion_result_positive(self, creep_data):
        """Test that conversion produces positive modulus."""
        pipeline = CreepToRelaxationPipeline()
        pipeline.run(creep_data, method="approximate")

        assert np.all(pipeline.data.y > 0)

    def test_converted_modulus_has_pressure_units(self, creep_data):
        """G ~ 1/J is a modulus: the 1/Pa compliance unit must not be kept."""
        pipeline = CreepToRelaxationPipeline()
        pipeline.run(creep_data, method="approximate")

        assert pipeline.data.y_units == "Pa"

    def test_exact_conversion_not_implemented(self, creep_data):
        """The unimplemented exact method raises instead of faking a result."""
        with pytest.raises(NotImplementedError, match="exact"):
            CreepToRelaxationPipeline().run(creep_data, method="exact")

    @pytest.mark.parametrize(
        "unit, J, expected_G",
        [
            ("1/Pa", 1e-5, 1e5),
            ("1/kPa", 1e-2, 1e5),
            ("1/MPa", 10.0, 1e5),
            (None, 1e-5, 1e5),
        ],
    )
    def test_compliance_units_normalized_to_pa(self, unit, J, expected_G):
        """Equivalent elastic compliances in any reciprocal-pressure unit agree."""
        t = np.logspace(-2, 2, 5)
        data = RheoData(
            x=t,
            y=np.full_like(t, J),
            x_units="s",
            y_units=unit,
            domain="time",
            validate=False,
        )
        pipeline = CreepToRelaxationPipeline().run(data)
        np.testing.assert_allclose(pipeline.data.y, expected_G)
        assert pipeline.data.y_units == "Pa"

    @pytest.mark.parametrize("unit", ["Pa", "s", "1/s"])
    def test_non_compliance_unit_rejected(self, unit):
        t = np.logspace(-2, 2, 5)
        data = RheoData(
            x=t,
            y=np.full_like(t, 1e-5),
            x_units="s",
            y_units=unit,
            domain="time",
            validate=False,
        )
        with pytest.raises(ValueError, match="compliance unit"):
            CreepToRelaxationPipeline().run(data)

    @pytest.mark.parametrize("bad", [0.0, -1e-5, np.nan, np.inf])
    def test_nonpositive_or_nonfinite_compliance_rejected(self, bad):
        t = np.logspace(-2, 2, 5)
        y = np.full_like(t, 1e-5)
        y[2] = bad
        data = RheoData(
            x=t, y=y, x_units="s", y_units="1/Pa", domain="time", validate=False
        )
        with pytest.raises(ValueError, match="finite and positive"):
            CreepToRelaxationPipeline().run(data)

    def test_invalid_method(self, creep_data):
        """Test invalid conversion method raises error."""
        pipeline = CreepToRelaxationPipeline()

        with pytest.raises(ValueError, match="Unknown method"):
            pipeline.run(creep_data, method="invalid")


class TestFrequencyToTimePipeline:
    """Test frequency to time conversion pipeline."""

    def test_initialization(self):
        """Test pipeline initialization."""
        pipeline = FrequencyToTimePipeline()
        assert pipeline.data is None

    def test_conversion(self, frequency_data):
        """Test frequency to time conversion."""
        pipeline = FrequencyToTimePipeline()
        pipeline.run(frequency_data, n_points=50)

        assert pipeline.data is not None
        assert pipeline.data.domain == "time"
        assert len(pipeline.data.x) == 50
        assert pipeline.data.metadata.get("conversion") == "frequency_to_time"

    def test_custom_time_range(self, frequency_data):
        """Test conversion with custom time range."""
        pipeline = FrequencyToTimePipeline()
        pipeline.run(frequency_data, time_range=(0.1, 10.0), n_points=30)

        assert len(pipeline.data.x) == 30
        assert np.min(pipeline.data.x) >= 0.1
        assert np.max(pipeline.data.x) <= 10.0

    def test_maxwell_relaxation_modulus_recovered(self):
        """G(t) = G0 exp(-t/tau) is recovered from the Maxwell G* (Prony fit, ~3% of G0)."""
        omega = np.logspace(-4, 4, 2000)
        G0, tau = 1e5, 1.0
        G_star = G0 * 1j * omega * tau / (1 + 1j * omega * tau)
        data = RheoData(
            x=omega,
            y=G_star,
            x_units="rad/s",
            y_units="Pa",
            domain="frequency",
            validate=False,
        )
        pipeline = FrequencyToTimePipeline()
        pipeline.run(data, time_range=(1e-2, 5.0), n_points=12)

        expected = G0 * np.exp(-np.asarray(pipeline.data.x) / tau)
        np.testing.assert_allclose(
            np.asarray(pipeline.data.y), expected, rtol=0, atol=3e-2 * G0
        )

    @staticmethod
    def _maxwell_sweep(omega, x_units, x):
        G_star = 1e5 * 1j * omega / (1 + 1j * omega)
        return RheoData(
            x=x,
            y=G_star,
            x_units=x_units,
            y_units="Pa",
            domain="frequency",
            metadata={"test_mode": "oscillation"},
            validate=False,
        )

    def test_hz_tag_equals_rad_per_s(self):
        """A sweep tagged Hz gives the same G(t) as the equivalent rad/s sweep."""
        omega = np.logspace(-4, 4, 2000)
        kwargs = {"time_range": (1e-2, 5.0), "n_points": 8}
        rad = FrequencyToTimePipeline().run(
            self._maxwell_sweep(omega, "rad/s", omega), **kwargs
        )
        hz = FrequencyToTimePipeline().run(
            self._maxwell_sweep(omega, "Hz", omega / (2 * np.pi)), **kwargs
        )
        np.testing.assert_allclose(hz.data.y, rad.data.y, rtol=1e-9)

    def test_unknown_frequency_unit_rejected(self):
        omega = np.logspace(-2, 2, 20)
        with pytest.raises(ValueError, match="frequency unit"):
            FrequencyToTimePipeline().run(self._maxwell_sweep(omega, "rpm", omega))

    @pytest.mark.parametrize("bad", [np.nan, np.inf])
    def test_nonfinite_axis_or_modulus_rejected(self, bad):
        omega = np.logspace(-2, 2, 20)
        data = self._maxwell_sweep(omega, "rad/s", omega)
        x = omega.copy()
        x[3] = bad
        with pytest.raises(ValueError, match="finite"):
            FrequencyToTimePipeline().run(self._maxwell_sweep(omega, "rad/s", x))
        y = np.asarray(data.y).copy()
        y[3] = bad
        data.y = y
        with pytest.raises(ValueError, match="finite"):
            FrequencyToTimePipeline().run(data)

    def test_output_is_tagged_relaxation_modulus(self):
        omega = np.logspace(-3, 3, 400)
        out = (
            FrequencyToTimePipeline()
            .run(self._maxwell_sweep(omega, "rad/s", omega), n_points=10)
            .data
        )
        assert out.domain == "time"
        assert out.metadata["test_mode"] == "relaxation"
        assert out.metadata["source_test_mode"] == "oscillation"
        assert "equilibrium_modulus_omitted" not in out.metadata
        assert out.metadata["quantity"] == "G(t)"

    def test_stale_equilibrium_omission_flag_is_dropped(self):
        """The Prony fit includes G_e, so an earlier 'omitted' flag must not leak."""
        omega = np.logspace(-3, 3, 200)
        data = self._maxwell_sweep(omega, "rad/s", omega)
        data.metadata = {**(data.metadata or {}), "equilibrium_modulus_omitted": True}
        out = FrequencyToTimePipeline().run(data, n_points=8).data
        assert "equilibrium_modulus_omitted" not in out.metadata
        assert out.metadata["quantity"] == "G(t)"

    def test_real_valued_input_rejected(self):
        """Without G'' the relaxation modulus is not determined."""
        omega = np.logspace(-2, 2, 20)
        data = RheoData(
            x=omega,
            y=omega**2 / (1 + omega**2),
            x_units="rad/s",
            y_units="Pa",
            domain="frequency",
            validate=False,
        )
        with pytest.raises(ValueError, match="G'.*G''"):
            FrequencyToTimePipeline().run(data, n_points=5)

    def test_auto_time_range(self, frequency_data):
        """Test automatic time range generation."""
        pipeline = FrequencyToTimePipeline()
        pipeline.run(frequency_data, n_points=50)

        # Time range should be inversely related to frequency range
        assert pipeline.data is not None
        assert len(pipeline.data.x) == 50


class TestMastercurveMerge:
    """The merged master-curve input keeps the frequency domain and protocol."""

    def test_merge_preserves_frequency_domain_and_protocol(self):
        omega = np.logspace(-1, 1, 6)
        sweeps = [
            RheoData(
                x=omega,
                y=1e3 * omega / (1 + omega) * (1 + 1j),
                x_units="rad/s",
                y_units="Pa",
                domain="frequency",
                metadata={"test_mode": "oscillation"},
                validate=False,
            )
            for _ in range(2)
        ]
        merged = MastercurvePipeline(reference_temp=300.0)._merge_datasets(
            sweeps, [290.0, 300.0]
        )
        assert merged.domain == "frequency"
        assert merged.x_units == "rad/s"
        assert merged.metadata["test_mode"] == "oscillation"


def _f2t(G_star, omega, **kw):
    data = RheoData(
        x=omega,
        y=G_star,
        x_units=kw.pop("x_units", "rad/s"),
        y_units="Pa",
        domain="frequency",
        validate=False,
    )
    res = FrequencyToTimePipeline().run(data, **kw).get_result()
    return np.asarray(res.x), np.asarray(res.y), res


class TestFrequencyToTimeOracles:
    """G*(w) -> G(t) against analytic Maxwell/Zener (regression: the old
    (2/pi) int G' cos(wt) dw kernel diverged, giving errors ~200*G0)."""

    G0, eta = 1e3, 500.0
    omega = np.logspace(-2, 3, 60)

    def test_maxwell_oracle(self):
        tau = self.eta / self.G0
        x = 1j * self.omega * tau
        t, G_t, res = _f2t(self.G0 * x / (1 + x), self.omega)
        assert t.min() == pytest.approx(1 / self.omega.max())
        assert t.max() == pytest.approx(1 / self.omega.min())
        err = np.abs(G_t - self.G0 * np.exp(-t / tau))
        assert err.max() / self.G0 < 0.02
        assert res.y_units == "Pa"
        assert res.domain == "time"

    def test_zener_oracle(self):
        Ge, G1, tau = 200.0, 800.0, 0.5
        x = 1j * self.omega * tau
        t, G_t, _ = _f2t(Ge + G1 * x / (1 + x), self.omega)
        ex = Ge + G1 * np.exp(-t / tau)
        assert np.max(np.abs(G_t - ex) / ex) < 0.03

    def test_non_negative_and_noise_robust(self):
        tau = self.eta / self.G0
        x = 1j * self.omega * tau
        rng = np.random.default_rng(0)
        Gs = self.G0 * x / (1 + x) * (1 + 0.02 * rng.standard_normal(x.size))
        t, G_t, _ = _f2t(Gs, self.omega, time_range=(0.01, 5.0), n_points=40)
        assert np.all(G_t >= 0)
        err = np.abs(G_t - self.G0 * np.exp(-t / tau))
        assert err.max() / self.G0 < 0.05

    def test_two_column_input_matches_complex(self):
        tau = self.eta / self.G0
        x = 1j * self.omega * tau
        Gs = self.G0 * x / (1 + x)
        _, y1, _ = _f2t(Gs, self.omega)
        _, y2, _ = _f2t(np.c_[Gs.real, Gs.imag], self.omega)
        np.testing.assert_allclose(y1, y2)

    def test_hz_units_converted(self):
        """x_units='Hz' must be converted to rad/s (time axis and values)."""
        tau = self.eta / self.G0
        x = 1j * self.omega * tau
        Gs = self.G0 * x / (1 + x)
        t, G_t, _ = _f2t(Gs, self.omega / (2 * np.pi), x_units="Hz")
        assert t.min() == pytest.approx(1 / self.omega.max())
        assert np.max(np.abs(G_t - self.G0 * np.exp(-t / tau))) / self.G0 < 0.02

    def test_storage_only_input_rejected(self):
        with pytest.raises(ValueError, match="G'.*G''"):
            _f2t(self.G0 * np.ones_like(self.omega), self.omega)


class TestWorkflowIntegration:
    """Test integration between workflow pipelines."""

    def test_model_comparison_then_predict(self, relaxation_data):
        """Test using best model from comparison for prediction."""
        pipeline = ModelComparisonPipeline(["mock_maxwell", "mock_zener"])
        pipeline.run(relaxation_data)

        best_name = pipeline.get_best_model()
        best_result = pipeline.get_model_result(best_name)

        # Verify model can make predictions
        model = best_result["model"]
        predictions = model.predict(np.array(relaxation_data.x))
        assert len(predictions) == len(relaxation_data.x)

    def test_creep_conversion_then_fit(self, creep_data):
        """Test fitting model after creep conversion."""
        # Convert creep to relaxation
        conversion = CreepToRelaxationPipeline()
        conversion.run(creep_data)

        relaxation = conversion.get_result()

        # Fit model to converted data
        pipeline = ModelComparisonPipeline(["mock_maxwell"])
        pipeline.run(relaxation)

        assert len(pipeline.results) == 1
        assert pipeline.results["mock_maxwell"]["r_squared"] is not None


class TestMastercurveShiftDomain:
    """Maxwell curves with tau(T)=a_T*tau_ref must collapse in both domains."""

    @pytest.mark.parametrize("domain", ["frequency", "time"])
    def test_shift_collapses_curves(self, domain):
        tref, t2, tau_ref, g0 = 300.0, 305.0, 1.0, 1e3
        a_t = 10 ** (-17.44 * (t2 - tref) / (51.6 + t2 - tref))
        x = np.logspace(-2, 2, 9)
        if domain == "frequency":

            def f(x, tau):
                return np.abs(g0 * 1j * x * tau / (1 + 1j * x * tau))

        else:

            def f(x, tau):
                return g0 * np.exp(-x / tau)

        datasets = [
            RheoData(x=x, y=f(x, tau), domain=domain, validate=False)
            for tau in (tau_ref, a_t * tau_ref)
        ]
        p = MastercurvePipeline(reference_temp=tref, C1=17.44, C2=51.6)
        p.data = p._merge_datasets(datasets, [tref, t2])
        assert p.data.domain == domain
        p._apply_mastercurve_shift()
        xs = np.asarray(p.data.x)[9:]
        ys = np.asarray(p.data.y)[9:]
        np.testing.assert_allclose(ys, f(xs, tau_ref), rtol=1e-10)
