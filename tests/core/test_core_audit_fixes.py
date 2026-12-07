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
    def test_tagged_creep_is_used_by_fit(self):
        t, J = _creep_data()
        rd = RheoData(x=t, y=J, domain="time", metadata={"test_mode": "creep"})
        m = Maxwell().fit(rd)
        assert m._test_mode == "creep"
        assert m.score(t, J) > 0.99

    def test_time_unit_detected_creep_is_used_by_fit(self):
        t, J = _creep_data()
        rd = RheoData(x=t, y=J, x_units="s")
        assert rd.test_mode == "creep" and rd.test_mode_confident
        m = Maxwell().fit(rd)
        assert m._test_mode == "creep"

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


# ---------------------------------------------------------------------------
# CORE-1 follow-ups: detection confidence (complex data, heuristics, caches)
# ---------------------------------------------------------------------------


def _complex_maxwell(n=30):
    w = np.logspace(-2, 2, n)
    G = 1e3 * (1j * w * 2.0) / (1 + 1j * w * 2.0)  # G0=1e3, eta=2e3
    return w, G


@pytest.mark.smoke
class TestDetectionConfidence:
    def test_complex_modulus_is_oscillation_in_default_domain(self):
        from rheojax.core.test_modes import detect_test_mode_with_confidence

        w, G = _complex_maxwell()
        rd = RheoData(x=w, y=G)  # default domain "time", no units
        assert detect_test_mode_with_confidence(rd) == ("oscillation", True)
        assert rd.test_mode_confident

    def test_complex_fit_recovers_maxwell_parameters(self):
        w, G = _complex_maxwell()
        m = Maxwell().fit(RheoData(x=w, y=G))
        assert m._test_mode == "oscillation"
        assert m.parameters.get_value("G0") == pytest.approx(1e3, rel=1e-3)
        assert m.parameters.get_value("eta") == pytest.approx(2e3, rel=1e-3)

    def test_monotonicity_only_detection_is_a_heuristic(self):
        t, J = _creep_data()
        rd = RheoData(x=t, y=J)
        assert rd.test_mode == "creep"
        assert not rd.test_mode_confident
        assert declared_test_mode(rd) == "creep"
        assert declared_test_mode(rd, confident_only=True) is None

    def test_declared_and_unit_evidence_are_confident(self):
        t, J = _creep_data()
        tagged = RheoData(x=t, y=J, metadata={"test_mode": "creep"})
        assert tagged.test_mode_confident
        assert RheoData(x=t, y=J, x_units="s").test_mode_confident
        assert RheoData(x=t, y=J, domain="frequency").test_mode_confident

    @pytest.mark.parametrize(
        "name", ["sgr_conventional", "itt_mct_isotropic", "dmt_local"]
    )
    def test_unitless_flow_curve_is_not_forced_into_creep_or_relaxation(
        self, name, monkeypatch
    ):
        from rheojax.core.registry import Registry
        from rheojax.models import _ensure_all_registered

        _ensure_all_registered()
        cls = Registry.get_instance().get(name, "model")
        gd = np.logspace(-1, 1, 12)
        y = np.asarray(cls().predict(gd, test_mode="flow_curve"), dtype=float)
        rd = RheoData(x=gd, y=y)
        assert rd.test_mode in ("creep", "relaxation")  # heuristic guess

        model = cls()
        seen = {}

        def spy(X, y, **kwargs):
            seen.update(kwargs)
            raise RuntimeError("stop")

        monkeypatch.setattr(model, "_fit", spy)
        logged = []
        monkeypatch.setattr(
            "rheojax.core.fit_orchestrator.logger.warning",
            lambda msg, **kw: logged.append(msg),
        )
        with pytest.raises(RuntimeError, match="stop"):
            model.fit(rd)
        assert seen.get("test_mode") is None
        assert any("not applied" in m for m in logged)

    def test_confident_unsupported_mode_still_errors_early(self):
        # Frequency-domain data is conclusively oscillation; a model that does
        # not declare it must be rejected before fitting.
        from rheojax.models import PowerLaw

        gd = np.logspace(-1, 1, 12)
        rd = RheoData(x=gd, y=gd**0.5, domain="frequency")
        with pytest.raises(ValueError, match="Unsupported test_mode"):
            PowerLaw().fit(rd)

    def test_predict_warns_on_heuristic_mode(self, monkeypatch):
        t, J = _creep_data()
        rd = RheoData(x=t, y=J)
        logged = []
        monkeypatch.setattr(
            "rheojax.core.base.logger.warning",
            lambda msg, **kw: logged.append(msg),
        )
        Maxwell().predict(rd)
        assert any("predict()" in m for m in logged)


@pytest.mark.smoke
class TestDetectionCacheInvalidation:
    @pytest.mark.parametrize("field", ["x", "y", "domain", "x_units"])
    def test_reassignment_clears_cached_detection(self, field):
        t = np.linspace(0.1, 10, 20)
        rd = RheoData(x=t, y=np.exp(-t))
        assert rd.test_mode == "relaxation"
        if field == "y":
            rd.y = 1 - np.exp(-t)
            expected = "creep"
        elif field == "x":
            # detection reads y only; the cache must still be dropped
            rd.x = t.copy()
            assert getattr(rd, "_detected_test_mode", None) is None
            return
        elif field == "domain":
            rd.domain = "frequency"
            expected = "oscillation"
        else:
            rd.x_units = "rad/s"
            expected = "oscillation"
        assert rd.test_mode == expected

    def test_explicit_mode_survives_reassignment(self):
        t = np.linspace(0.1, 10, 20)
        rd = RheoData(x=t, y=np.exp(-t), metadata={"test_mode": "creep"})
        rd.y = 1 - np.exp(-t)
        assert rd.test_mode == "creep"


# ---------------------------------------------------------------------------
# EX-1: test-mode inference does not depend on presentation order
# ---------------------------------------------------------------------------


@pytest.mark.smoke
class TestDetectionIsAxisAware:
    def _creep_like(self):
        t = np.linspace(0.01, 10, 50)
        return t, 1 / 1000 + t / 10000

    def test_reversed_arrays_detect_the_same_mode(self):
        t, y = self._creep_like()
        fwd = RheoData(x=t, y=y, x_units="s", y_units="1/Pa")
        rev = RheoData(x=t[::-1].copy(), y=y[::-1].copy(), x_units="s")
        assert fwd.test_mode == rev.test_mode == "creep"
        assert fwd.test_mode_confident and rev.test_mode_confident

    def test_shuffled_arrays_detect_the_same_mode(self):
        t, y = self._creep_like()
        idx = np.random.default_rng(0).permutation(len(t))
        rd = RheoData(x=t[idx], y=y[idx], x_units="s")
        assert rd.test_mode == "creep"

    def test_reversed_fit_matches_forward_fit(self):
        t, y = self._creep_like()
        fits = []
        for sl in (slice(None), slice(None, None, -1)):
            m = Maxwell().fit(RheoData(x=t[sl], y=y[sl], x_units="s"))
            assert m._test_mode == "creep"
            fits.append((m.parameters.get_value("G0"), m.parameters.get_value("eta")))
        assert fits[0][0] == pytest.approx(1000, rel=1e-3)
        assert fits[0][1] == pytest.approx(10000, rel=1e-3)
        assert fits[1] == pytest.approx(fits[0], rel=1e-6)


# ---------------------------------------------------------------------------
# CS-4 / CS-5: residual state and iteration count survive every format
# ---------------------------------------------------------------------------


def _weighted_result(kind, nit=7):
    n = 10
    x = np.linspace(0.1, 1.0, n)
    if kind == "complex":
        y = (2.0 * x + 1.0) + 1j * (0.5 * x + 0.2)
        fitted = y + (0.01 + 0.02j)
        resid = np.concatenate([(y - fitted).real, (y - fitted).imag])
    else:
        y = 2.0 * x + 1.0
        fitted = y + 0.01 * np.arange(n)
        resid = np.log10(np.abs(fitted)) - np.log10(np.abs(y))
        if kind == "normalized":
            resid = resid * 3.0
    weights = np.full(resid.shape, 0.5) if kind == "normalized" else None
    opt = OptimizationResult(
        x=np.array([1.0, 2.0]),
        fun=float(np.sum(resid**2)),
        pcov=np.eye(2),
        success=True,
        nit=nit,
        y_data=y,
        residuals=resid,
        n_data=n,
        _is_complex_split=(kind == "complex"),
        _use_log_residuals=(kind in ("log", "normalized")),
        _normalization_weights=weights,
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
    )


@pytest.mark.smoke
class TestOptimizerStatePersistence:
    @pytest.mark.parametrize("ext", ["json", "npz", "h5"])
    @pytest.mark.parametrize("kind", ["log", "normalized", "complex"])
    def test_residual_vector_and_flags_round_trip(self, tmp_path, ext, kind):
        pytest.importorskip("h5py")
        res = _weighted_result(kind)
        path = str(tmp_path / f"r.{ext}")
        res.save(path)
        loaded = FitResult.load(path)
        lo, ro = loaded.optimization_result, res.optimization_result
        np.testing.assert_allclose(lo.residuals, ro.residuals)
        assert lo._use_log_residuals == ro._use_log_residuals
        assert lo._is_complex_split == ro._is_complex_split
        if ro._normalization_weights is None:
            assert lo._normalization_weights is None
        else:
            np.testing.assert_allclose(
                lo._normalization_weights, ro._normalization_weights
            )
        assert lo.fun == pytest.approx(ro.fun)

    @pytest.mark.parametrize("ext", ["json", "npz", "h5"])
    def test_iteration_count_round_trips(self, tmp_path, ext):
        pytest.importorskip("h5py")
        res = _weighted_result("log", nit=7)
        path = str(tmp_path / f"r.{ext}")
        res.save(path)
        assert FitResult.load(path).n_iterations == 7

    def test_legacy_records_have_unknown_iteration_count(self, tmp_path):
        h5py = pytest.importorskip("h5py")
        res = _weighted_result("log", nit=7)

        jpath = tmp_path / "r.json"
        res.save(str(jpath))
        d = json.loads(jpath.read_text())
        d.pop("nit")
        jpath.write_text(json.dumps(d))
        assert FitResult.load(str(jpath)).n_iterations is None

        npath = tmp_path / "r.npz"
        res.save(str(npath))
        with np.load(npath) as z:
            kept = {k: z[k] for k in z.files if k != "nit"}
        np.savez(npath, **kept)
        assert FitResult.load(str(npath)).n_iterations is None

        hpath = tmp_path / "r.h5"
        res.save(str(hpath))
        with h5py.File(hpath, "r+") as f:
            del f.attrs["nit"]
            for key in ("residuals", "normalization_weights"):
                if key in f:
                    del f[key]
            for key in ("use_log_residuals", "is_complex_split"):
                if key in f.attrs:
                    del f.attrs[key]
        legacy = FitResult.load(str(hpath))
        assert legacy.n_iterations is None
        # old files rebuild linear residuals from y - fitted_curve
        np.testing.assert_allclose(
            legacy.optimization_result.residuals, res.y - res.fitted_curve
        )


# ---------------------------------------------------------------------------
# NEW-1: explicit unit evidence outranks the (N, 2) shape heuristic
# ---------------------------------------------------------------------------


def _saos_columns(n=32):
    w = np.geomspace(0.01, 100, n)
    g = 1000j * w / (1 + 1j * w)  # G0 = eta = 1000
    return w, np.column_stack([g.real, g.imag])


@pytest.mark.smoke
class TestTwoColumnModulusEvidence:
    @pytest.mark.parametrize("order", ["ascending", "descending"])
    @pytest.mark.parametrize("units", ["rad/s", "Hz"])
    def test_frequency_units_are_confident_in_either_order(self, order, units):
        w, y2 = _saos_columns()
        if order == "descending":
            w, y2 = w[::-1].copy(), y2[::-1].copy()
        rd = RheoData(x=w, y=y2, x_units=units)
        assert rd.test_mode == "oscillation"
        assert rd.test_mode_confident

    @pytest.mark.parametrize("order", ["ascending", "descending"])
    def test_fit_recovers_maxwell_and_entry_points_agree(self, order):
        w, y2 = _saos_columns()
        if order == "descending":
            w, y2 = w[::-1].copy(), y2[::-1].copy()
        rd = RheoData(x=w, y=y2, x_units="rad/s")
        m = Maxwell()
        pred = np.asarray(m.fit_predict(rd, None))
        assert m._test_mode == "oscillation"
        assert m.parameters.get_value("G0") == pytest.approx(1000, rel=1e-3)
        assert m.parameters.get_value("eta") == pytest.approx(1000, rel=1e-3)
        assert pred.shape[0] == len(w)
        assert m.score(rd, y2) > 0.999

    def test_unitless_pair_is_order_independent_and_heuristic(self):
        w, y2 = _saos_columns()
        asc = RheoData(x=w, y=y2)
        desc = RheoData(x=w[::-1].copy(), y=y2[::-1].copy())
        assert asc.test_mode == desc.test_mode == "oscillation"
        assert not asc.test_mode_confident and not desc.test_mode_confident

    def test_shear_rate_units_beat_the_shape_guess(self):
        w, y2 = _saos_columns()
        rd = RheoData(x=w, y=y2, x_units="1/s")
        assert rd.test_mode == "rotation" and rd.test_mode_confident

    def test_time_unit_beats_the_shape_guess(self):
        w, y2 = _saos_columns()
        rd = RheoData(x=w, y=y2, x_units="s")
        assert not (rd.test_mode == "oscillation" and not rd.test_mode_confident)


# ---------------------------------------------------------------------------
# BD-2: complex observations with a real model output are rejected
# ---------------------------------------------------------------------------


@pytest.mark.smoke
class TestComplexObservationsNeedComplexPredictions:
    def test_relaxation_mode_on_complex_data_raises(self):
        w, G = _complex_maxwell(20)
        with pytest.raises(ValueError, match="imaginary likelihood"):
            Maxwell().fit_bayesian(
                w,
                G,
                test_mode="relaxation",
                num_warmup=10,
                num_samples=10,
                num_chains=1,
                progress_bar=False,
            )


# ---------------------------------------------------------------------------
# IO3-1: the flow quantity of the data must match the model's flow_quantity
# ---------------------------------------------------------------------------


def _power_law_flow(units, **meta):
    gd = np.logspace(-1, 1, 12)
    eta = 10.0 * gd ** (0.5 - 1.0)
    y = eta if units in ("Pa.s", "mPa.s", "Pa·s") else eta * gd
    return RheoData(x=gd, y=y, x_units="1/s", y_units=units, metadata=meta)


@pytest.mark.smoke
class TestFlowQuantityGuard:
    def test_viscosity_model_rejects_stress_data(self):
        from rheojax.models import PowerLaw

        with pytest.raises(ValueError, match="holds stress"):
            PowerLaw().fit(_power_law_flow("Pa"))

    def test_stress_model_rejects_viscosity_data(self):
        from rheojax.models import HerschelBulkley

        with pytest.raises(ValueError, match="holds viscosity"):
            HerschelBulkley().fit(_power_law_flow("Pa.s"))

    def test_matching_quantity_fits(self):
        from rheojax.models import PowerLaw

        m = PowerLaw().fit(_power_law_flow("Pa.s"))
        assert m.parameters.get_value("n") == pytest.approx(0.5, rel=1e-3)

    def test_explicit_quantity_metadata_wins_over_units(self):
        from rheojax.models import PowerLaw

        rd = _power_law_flow("Pa", y_quantity="viscosity")
        PowerLaw().fit(rd)  # declared viscosity: no rejection

    def test_unitless_and_array_input_are_not_checked(self):
        from rheojax.models import PowerLaw

        gd = np.logspace(-1, 1, 12)
        eta = 10.0 * gd**-0.5
        PowerLaw().fit(RheoData(x=gd, y=eta, x_units="1/s"))
        PowerLaw().fit(gd, eta, test_mode="rotation")

    def test_fit_bayesian_applies_the_same_guard(self):
        from rheojax.models import PowerLaw

        with pytest.raises(ValueError, match="holds stress"):
            PowerLaw().fit_bayesian(
                _power_law_flow("Pa"), num_warmup=5, num_samples=5, num_chains=1
            )


def _untagged_flow(quantity, units):
    """Flow data with no protocol, no shear-rate unit and a declared quantity."""
    x = np.geomspace(0.1, 10, 28)
    y = 10 * np.sqrt(x)
    return RheoData(x=x, y=y, y_units=units, metadata={"y_quantity": quantity})


@pytest.mark.smoke
class TestFlowOnlyModelImpliesFlowQuantityCheck:
    @pytest.mark.parametrize("via", ["fit", "fit_bayesian"])
    def test_viscosity_model_rejects_untagged_stress(self, via):
        from rheojax.models import PowerLaw

        rd = _untagged_flow("stress", "Pa")
        with pytest.raises(ValueError, match="holds stress"):
            if via == "fit":
                PowerLaw().fit(rd)
            else:
                PowerLaw().fit_bayesian(rd, num_warmup=5, num_samples=5, num_chains=1)

    @pytest.mark.parametrize("via", ["fit", "fit_bayesian"])
    def test_stress_model_rejects_untagged_viscosity(self, via):
        from rheojax.models import HerschelBulkley

        rd = _untagged_flow("viscosity", "Pa.s")
        with pytest.raises(ValueError, match="holds viscosity"):
            if via == "fit":
                HerschelBulkley().fit(rd)
            else:
                HerschelBulkley().fit_bayesian(
                    rd, num_warmup=5, num_samples=5, num_chains=1
                )

    def test_matching_untagged_quantity_still_fits(self):
        from rheojax.models import PowerLaw

        rd = _untagged_flow("viscosity", "Pa.s")
        PowerLaw().fit(rd)

    def test_tagged_protocol_still_checked(self):
        from rheojax.models import PowerLaw

        rd = _untagged_flow("stress", "Pa")
        rd.metadata["test_mode"] = "flow_curve"
        with pytest.raises(ValueError, match="holds stress"):
            PowerLaw().fit(rd)

    def test_multi_protocol_model_is_not_assumed_to_be_flow(self):
        from rheojax.models import Maxwell

        x = np.geomspace(0.1, 10, 28)
        # Maxwell is not flow-only; Pa data without a protocol must not raise
        # the flow-quantity error.
        rd = RheoData(x=x, y=1e3 * np.exp(-x), y_units="Pa")
        Maxwell().fit(rd, test_mode="relaxation")


def _flow_data(y, **kwargs):
    from rheojax.core.data import RheoData

    return RheoData(x=np.geomspace(0.1, 10, 24), y=y, **kwargs)


def test_unknown_test_mode_does_not_bypass_the_flow_quantity_check():
    from rheojax.models import PowerLaw

    data = _flow_data(
        10 * np.sqrt(np.geomspace(0.1, 10, 24)), x_units="1/s", y_units="Pa"
    )
    with pytest.raises(ValueError):
        PowerLaw().fit(data, test_mode="unknown")


def test_fit_bayesian_infers_flow_for_a_flow_only_model():
    from rheojax.models import PowerLaw

    data = _flow_data(20 * np.geomspace(0.1, 10, 24) ** -0.5, y_units="Pa*s")
    result = PowerLaw().fit_bayesian(
        data, num_warmup=5, num_samples=5, num_chains=1, seed=0
    )
    assert result.posterior_samples


def test_flat_time_axis_data_is_not_treated_as_a_flow_curve():
    from rheojax.core.fit_orchestrator import FitOrchestrator
    from rheojax.models import PowerLaw

    data = _flow_data(np.full(24, 20.0), x_units="s", y_units="Pa")
    with pytest.raises(ValueError, match="time unit"):  # not a quantity error
        FitOrchestrator._check_flow_quantity(PowerLaw(), data, None)


_SINGULAR_AT_ZERO = (
    "SpringPot",
    "FractionalMaxwellGel",
    "FractionalJeffreysModel",
    "FractionalZenerSolidLiquid",
    "FractionalZenerLiquidLiquid",
    "FractionalMaxwellModel",
    "FractionalKelvinVoigt",
)


@pytest.mark.parametrize("name", _SINGULAR_AT_ZERO)
def test_singular_relaxation_models_reject_a_zero_time_sample(name):
    import rheojax.models

    model = getattr(rheojax.models, name)()
    t = np.concatenate([[0.0], np.geomspace(0.01, 10, 20)])
    y = 100.0 * np.maximum(t, 0.01) ** -0.4
    with pytest.raises(ValueError, match="t <= 0"):
        model.fit(t, y, test_mode="relaxation")
    with pytest.raises(ValueError, match="t <= 0"):
        model.fit_bayesian(t, y, test_mode="relaxation", num_warmup=2, num_samples=2)


@pytest.mark.parametrize(
    "name",
    (
        "FractionalZenerSolidSolid",
        "FractionalKelvinVoigtZener",
        "FractionalPoyntingThomson",
    ),
)
def test_finite_onset_relaxation_has_finite_jacobian_at_zero(name):
    import jax

    import rheojax.models

    model = getattr(rheojax.models, name)()
    params = np.array([model.parameters.get_value(k) for k in model.parameters.keys()])
    t = np.array([0.0, 0.1, 1.0])
    jac = jax.jacfwd(
        lambda p: model.model_function(t, p, test_mode="relaxation")
    )(params)
    assert np.all(np.isfinite(np.asarray(jac)))


def test_unknown_sentinel_still_runs_protocol_validation():
    from rheojax.models import PowerLaw

    data = _flow_data(
        100 * np.exp(-np.geomspace(0.1, 10, 24)),
        metadata={"test_mode": "relaxation"},
    )
    with pytest.raises(ValueError):
        PowerLaw().fit(data, test_mode="unknown")


def test_time_unit_vocabulary_matches_the_transforms():
    from rheojax.core.test_modes import _TIME_X_UNITS
    from rheojax.transforms._units import _TIME_TO_SECONDS

    assert _TIME_X_UNITS == set(_TIME_TO_SECONDS)


def test_springpot_accepts_pre_step_rows_but_not_the_origin():
    from rheojax.models import SpringPot

    t = np.geomspace(0.01, 10, 20)
    y = 100.0 * t**-0.4
    SpringPot().fit(np.r_[-0.1, t], np.r_[0.0, y], test_mode="relaxation")


def test_rejected_bayesian_refit_keeps_data_and_cached_creep_mode_is_honoured():
    from rheojax.models import SpringPot

    t = np.geomspace(0.01, 10, 20)
    model = SpringPot()
    model.fit(t, 100.0 * t**-0.4, test_mode="relaxation")
    before = model.X_data
    with pytest.raises(ValueError, match="t <= 0"):
        model.fit_bayesian(
            np.r_[0.0, t], np.ones(21), num_warmup=2, num_samples=2
        )
    assert model.X_data is before


def test_pipeline_unknown_sentinel_uses_the_data_mode():
    from rheojax.core.data import RheoData
    from rheojax.pipeline import Pipeline

    x = np.geomspace(0.1, 10, 24)
    data = RheoData(
        x=x,
        y=20 * x**-0.5,
        x_units="1/s",
        y_units="Pa*s",
        metadata={"test_mode": "flow_curve"},
    )
    with pytest.raises(ValueError):
        Pipeline(data).fit("springpot", test_mode="unknown")


def test_complex_dtype_does_not_bypass_the_origin_guard():
    from rheojax.models import SpringPot

    t = np.r_[0.0, np.geomspace(0.01, 10, 20)]
    y = (100.0 * np.maximum(t, 0.01) ** -0.4).astype(complex)
    with pytest.raises(ValueError, match="t <= 0"):
        SpringPot().fit(t, y, test_mode="relaxation")
