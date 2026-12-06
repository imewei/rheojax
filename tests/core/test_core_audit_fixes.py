"""Regression tests for the rheojax.core audit (CORE-1 .. CORE-7)."""

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from rheojax.core.base import BaseTransform, TransformPipeline
from rheojax.core.data import RheoData
from rheojax.core.fit_result import FitResult
from rheojax.core.parameters import ParameterSet, SharedParameterSet
from rheojax.core.test_modes import declared_test_mode
from rheojax.models import Maxwell
from rheojax.utils.optimization import OptimizationResult

# ---------------------------------------------------------------------------
# CORE-1: fit() resolves the same test mode as predict()/fit_bayesian()
# ---------------------------------------------------------------------------


def _creep_data():
    t = np.linspace(0.1, 10, 30)
    m0 = Maxwell()
    m0.parameters.set_value("G0", 1e3)
    m0.parameters.set_value("eta", 1e3)
    J = np.asarray(m0.predict(t, test_mode="creep"))
    return t, J


@pytest.mark.smoke
class TestFitUsesDetectedTestMode:
    def test_autodetected_creep_is_used_by_fit(self):
        t, J = _creep_data()
        rd = RheoData(x=t, y=J, domain="time")
        assert rd.test_mode == "creep"
        m = Maxwell().fit(rd)
        assert m._test_mode == "creep"
        assert (
            m.score(
                t,
                J,
            )
            > 0.99
        )

    def test_explicit_kwarg_wins_over_metadata_and_detection(self):
        t, J = _creep_data()
        rd = RheoData(x=t, y=J, domain="time", metadata={"test_mode": "creep"})
        m = Maxwell().fit(rd, test_mode="relaxation")
        assert m._test_mode == "relaxation"

    def test_unknown_mode_falls_back_to_default(self):
        t = np.linspace(0.1, 10, 30)
        rd = RheoData(
            x=t,
            y=1e3 * np.exp(-t),
            domain="time",
            metadata={"test_mode": "unknown"},
        )
        assert declared_test_mode(rd) is None
        m = Maxwell().fit(rd)
        assert m._test_mode == "relaxation"

    def test_declared_test_mode_ignores_non_rheodata(self):
        assert declared_test_mode(np.arange(3.0)) is None


# ---------------------------------------------------------------------------
# CORE-2: exported log-likelihood is usable by az.loo
# ---------------------------------------------------------------------------


@pytest.mark.slow
class TestLogLikelihoodExport:
    def _sample(self, X, y, mode):
        m = Maxwell()
        m.fit(X, y, test_mode=mode)
        return m.fit_bayesian(
            X,
            y,
            test_mode=mode,
            num_warmup=40,
            num_samples=40,
            num_chains=1,
            progress_bar=False,
        )

    def test_relaxation_log_likelihood_has_only_obs(self):
        from rheojax.core.arviz_utils import import_arviz

        t = np.logspace(-2, 1, 25)
        rng = np.random.default_rng(0)
        y = 1e3 * np.exp(-t) * (1 + 0.02 * rng.standard_normal(25))
        idata = self._sample(t, y, "relaxation").to_inference_data(log_likelihood=True)
        assert list(idata.log_likelihood.data_vars) == ["obs"]
        az = import_arviz()
        assert az.loo(idata) is not None  # documented default call

    def test_complex_log_likelihood_is_summed_into_obs(self):
        w = np.logspace(-1, 2, 20)
        ref = Maxwell()
        ref.parameters.set_value("G0", 1e3)
        ref.parameters.set_value("eta", 1e3)
        G = np.asarray(ref.predict(w, test_mode="oscillation"))
        rng = np.random.default_rng(1)
        G = G * (1 + 0.02 * rng.standard_normal(20))
        idata = self._sample(w, G, "oscillation").to_inference_data(log_likelihood=True)
        ll = idata.log_likelihood
        assert list(ll.data_vars) == ["obs"]
        assert ll["obs"].shape == (1, 40, 20)


# ---------------------------------------------------------------------------
# CORE-3: fit_predict()/score() accept data fit() accepts
# ---------------------------------------------------------------------------


def _oscillation_data():
    w = np.logspace(-2, 2, 30)
    ref = Maxwell()
    ref.parameters.set_value("G0", 1e3)
    ref.parameters.set_value("eta", 1e3)
    return w, np.asarray(ref.predict(w, test_mode="oscillation"))


@pytest.mark.smoke
class TestUnsortedPredictOrder:
    @pytest.mark.parametrize("kind", ["descending", "shuffled"])
    def test_fit_predict_and_score_follow_caller_order(self, kind):
        w, G = _oscillation_data()
        if kind == "descending":
            idx = np.arange(len(w))[::-1]
        else:
            idx = np.random.default_rng(0).permutation(len(w))
        w_u, G_u = w[idx], G[idx]

        m = Maxwell()
        pred = np.asarray(m.fit_predict(w_u, G_u, test_mode="oscillation"))
        assert pred.shape == G_u.shape
        np.testing.assert_allclose(pred, G_u, rtol=1e-3)
        assert m.score(w_u, G_u) > 0.999

    def test_rheodata_input_keeps_mode_and_order(self):
        w, G = _oscillation_data()
        rd = RheoData(
            x=w[::-1],
            y=G[::-1],
            domain="frequency",
            metadata={"test_mode": "oscillation"},
        )
        m = Maxwell()
        pred = np.asarray(m.fit_predict(rd, None))
        np.testing.assert_allclose(pred, G[::-1], rtol=1e-3)
        assert m.score(rd, G[::-1]) > 0.999


# ---------------------------------------------------------------------------
# CORE-4: TransformPipeline unwraps intermediate (data, extras) tuples
# ---------------------------------------------------------------------------


class _TupleStep(BaseTransform):
    def _transform(self, data):
        return data, {"extra": 1}

    def _inverse_transform(self, data):
        return data, {"extra": 1}


class _PlainStep(BaseTransform):
    def __init__(self):
        super().__init__()
        self.seen = None

    def _transform(self, data):
        self.seen = data
        return data

    def _inverse_transform(self, data):
        self.seen = data
        return data


@pytest.mark.smoke
class TestPipelineTupleUnwrapping:
    def test_fit_unwraps_intermediate_tuple(self):
        rd = RheoData(x=np.linspace(1, 2, 5), y=np.arange(5.0), domain="time")
        plain = _PlainStep()
        TransformPipeline([_TupleStep(), plain]).fit(rd)
        assert isinstance(plain.seen, RheoData)

    def test_inverse_unwraps_intermediate_tuple_keeps_last_extras(self):
        rd = RheoData(x=np.linspace(1, 2, 5), y=np.arange(5.0), domain="time")
        plain = _PlainStep()
        # inverse runs reversed: tuple step first, plain step second
        out = TransformPipeline([plain, _TupleStep()]).inverse_transform(rd)
        assert isinstance(plain.seen, RheoData)
        assert out is not None


# ---------------------------------------------------------------------------
# CORE-5: covariance, parameter order and success survive save/load
# ---------------------------------------------------------------------------


def _ordered_fit_result(success=True):
    # Non-alphabetical declaration order: HDF5 attrs iterate alphabetically.
    x = np.linspace(0.1, 1.0, 12)
    y = 2.0 * x + 1.0
    fitted = y + 0.01
    resid = y - fitted
    pcov = np.array([[4.0, 1.0], [1.0, 9.0]])
    opt = OptimizationResult(
        x=np.array([1.0, 2.0]),
        fun=float(np.sum(resid**2)),
        pcov=pcov,
        success=success,
        y_data=y,
        residuals=resid,
        n_data=len(y),
    )
    return FitResult(
        model_name="m",
        model_class_name="M",
        protocol="relaxation",
        params={"b": 1.0, "a": 2.0},
        params_units={},
        n_params=2,
        optimization_result=opt,
        fitted_curve=fitted,
        X=x,
        y=y,
    ), pcov


@pytest.mark.smoke
class TestFitResultPersistence:
    @pytest.mark.parametrize("ext", ["json", "npz", "h5"])
    def test_covariance_and_order_round_trip(self, tmp_path, ext):
        pytest.importorskip("h5py")
        res, pcov = _ordered_fit_result()
        path = str(tmp_path / f"r.{ext}")
        res.save(path)
        loaded = FitResult.load(path)
        assert list(loaded.params) == ["b", "a"]
        np.testing.assert_allclose(loaded.covariance, pcov)
        np.testing.assert_allclose(
            loaded.confidence_intervals(), res.confidence_intervals()
        )

    @pytest.mark.parametrize("ext", ["json", "npz", "h5"])
    def test_maxwell_confidence_intervals_survive(self, tmp_path, ext):
        pytest.importorskip("h5py")
        t = np.logspace(-2, 1, 30)
        rng = np.random.default_rng(0)
        y = 1e3 * np.exp(-t) * (1 + 0.02 * rng.standard_normal(30))
        res = Maxwell().fit(t, y, test_mode="relaxation", return_result=True)
        assert res.params_ci is not None
        path = str(tmp_path / f"r.{ext}")
        res.save(path)
        np.testing.assert_allclose(
            FitResult.load(path).confidence_intervals(), res.confidence_intervals()
        )

    @pytest.mark.parametrize("ext", ["json", "npz", "h5"])
    def test_unsuccessful_fit_stays_unsuccessful(self, tmp_path, ext):
        pytest.importorskip("h5py")
        res, _ = _ordered_fit_result(success=False)
        path = str(tmp_path / f"r.{ext}")
        res.save(path)
        assert FitResult.load(path).success is False

    def test_json_without_covariance_still_loads(self, tmp_path):
        res, _ = _ordered_fit_result()
        path = tmp_path / "r.json"
        res.save(str(path))
        d = json.loads(path.read_text())
        d.pop("covariance")
        d.pop("covariance_param_names")
        path.write_text(json.dumps(d))
        loaded = FitResult.load(str(path))
        assert loaded.covariance is None
        assert loaded.params_ci is None

    def test_npz_without_covariance_still_loads(self, tmp_path):
        res, _ = _ordered_fit_result()
        path = tmp_path / "r.npz"
        res.save(str(path))
        with np.load(path) as z:
            kept = {k: z[k] for k in z.files if k != "covariance"}
        np.savez(path, **kept)
        assert FitResult.load(str(path)).covariance is None

    def test_h5_legacy_archive_loads_as_successful(self, tmp_path):
        h5py = pytest.importorskip("h5py")
        res, _ = _ordered_fit_result(success=False)
        path = tmp_path / "r.h5"
        res.save(str(path))
        with h5py.File(path, "r+") as f:
            for key in ("success", "param_names"):
                del f.attrs[key]
            del f["covariance"]
        loaded = FitResult.load(str(path))
        assert loaded.success is True
        assert loaded.covariance is None
        assert set(loaded.params) == {"a", "b"}

    def test_covariance_is_reordered_to_param_order(self, tmp_path):
        res, pcov = _ordered_fit_result()
        path = tmp_path / "r.json"
        res.save(str(path))
        d = json.loads(path.read_text())
        # Same matrix saved against the swapped parameter order
        d["covariance"] = pcov[::-1, ::-1].tolist()
        d["covariance_param_names"] = ["a", "b"]
        path.write_text(json.dumps(d))
        np.testing.assert_allclose(FitResult.load(str(path)).covariance, pcov)


# ---------------------------------------------------------------------------
# CORE-6: SharedParameterSet.set_value is all-or-nothing
# ---------------------------------------------------------------------------


@pytest.mark.smoke
class TestSharedParameterAtomicity:
    def test_rejected_linked_value_leaves_everything_unchanged(self):
        shared = SharedParameterSet()
        shared.add_shared("G", value=1.0, bounds=(0, 100))
        ok = ParameterSet()
        ok.add("G", value=1.0, bounds=(0, 100))
        narrow = ParameterSet()
        narrow.add("G", value=1.0, bounds=(0, 10))
        for ps in (ok, narrow):
            shared.link_parameter_set(ps, "G")

        with pytest.raises(ValueError):
            shared.set_value("G", 50.0)

        assert shared.get_value("G") == 1.0
        assert ok.get_value("G") == 1.0
        assert narrow.get_value("G") == 1.0

    def test_accepted_value_reaches_all_links(self):
        shared = SharedParameterSet()
        shared.add_shared("G", value=1.0, bounds=(0, 100))
        a, b = ParameterSet(), ParameterSet()
        for ps in (a, b):
            ps.add("G", value=1.0, bounds=(0, 100))
            shared.link_parameter_set(ps, "G")
        shared.set_value("G", 7.0)
        assert (shared.get_value("G"), a.get_value("G"), b.get_value("G")) == (
            7.0,
            7.0,
            7.0,
        )


# ---------------------------------------------------------------------------
# CORE-7: FitResult.plot(ax=...) draws into the caller's axes
# ---------------------------------------------------------------------------


@pytest.mark.smoke
class TestFitResultPlotAxes:
    def test_single_axes_is_used(self):
        res, _ = _ordered_fit_result()
        fig, ax = plt.subplots()
        n_before = len(plt.get_fignums())
        out = res.plot(ax=ax)
        assert out is fig
        assert len(plt.get_fignums()) == n_before
        assert len(ax.lines) >= 2
        plt.close("all")

    def test_axes_pair_receives_residuals(self):
        res, _ = _ordered_fit_result()
        fig, (ax_fit, ax_res) = plt.subplots(2, 1)
        res.plot(ax=(ax_fit, ax_res))
        assert len(ax_fit.lines) >= 2
        assert len(ax_res.lines) >= 1
        plt.close("all")


# ---------------------------------------------------------------------------
# Registry: simulation_only models are excluded from protocol lookup
# ---------------------------------------------------------------------------


@pytest.mark.smoke
class TestSimulationOnlyLookup:
    def test_protocol_lookup_skips_simulation_only_models(self):
        from rheojax.core.registry import Registry

        reg = Registry.get_instance()
        reg.register(
            "_sim_only_probe",
            Maxwell,
            "model",
            metadata={"simulation_only": True},
            protocols=["relaxation"],
        )
        reg.register(
            "_fit_probe", Maxwell, "model", metadata={}, protocols=["relaxation"]
        )
        try:
            found = reg.find_compatible(protocol="relaxation")
            assert "_fit_probe" in found
            assert "_sim_only_probe" not in found
            # Still discoverable without a protocol filter and keeps protocols.
            assert "_sim_only_probe" in reg.find_compatible(plugin_type=None)
            assert reg.get_info("_sim_only_probe", "model").protocols
        finally:
            reg.unregister("_sim_only_probe", "model")
            reg.unregister("_fit_probe", "model")
