"""Regression tests for batch-4 IO defects (HDF5 metadata, Bayesian export, NPZ units)."""

from __future__ import annotations

import json

import h5py
import numpy as np

from rheojax.core.bayesian_result import BayesianResult
from rheojax.core.data import RheoData
from rheojax.core.fit_result import FitResult
from rheojax.io.analysis_exporter import AnalysisExporter
from rheojax.io.writers.hdf5_writer import load_hdf5, save_hdf5
from rheojax.io.writers.npz_writer import save_fit_result_npz


def _data(metadata):
    return RheoData(
        x=np.array([1.0, 2.0, 3.0]),
        y=np.array([3.0, 2.0, 1.0]),
        x_units="s",
        y_units="Pa",
        domain="time",
        metadata=metadata,
    )


class TestHDF5MetadataJSON:
    def test_provenance_and_float_keys_round_trip(self, tmp_path):
        prov = [
            {"transform": "mastercurve", "params": {"T_ref": 353.15}, "n": 3},
            {"transform": "smooth", "params": {"window": np.int64(5)}},
        ]
        shifts = {353.15: 1.0, 363.15: 0.25}
        path = tmp_path / "m.h5"
        save_hdf5(_data({"provenance": prov, "shift_factors": shifts, "a": 1}), path)
        meta = load_hdf5(path).metadata
        assert meta["provenance"] == [
            {"transform": "mastercurve", "params": {"T_ref": 353.15}, "n": 3},
            {"transform": "smooth", "params": {"window": 5}},
        ]
        assert meta["shift_factors"] == shifts
        assert meta["a"] == 1
        assert "__rheojax_json_keys__" not in meta

    def test_large_json_stored_as_dataset(self, tmp_path):
        prov = [{"i": i, "s": "x" * 20} for i in range(3000)]
        path = tmp_path / "big.h5"
        save_hdf5(_data({"provenance": prov}), path)
        assert load_hdf5(path).metadata["provenance"] == prov

    def test_old_format_file_still_loads(self, tmp_path):
        path = tmp_path / "old.h5"
        save_hdf5(_data({"a": 1}), path)
        with h5py.File(path, "a") as f:
            f["metadata"].attrs["provenance"] = str([{"t": "x"}])
            g = f["metadata"].create_group("shift_factors")
            g.attrs["353.15"] = 1.0
        meta = load_hdf5(path).metadata
        assert meta["provenance"] == "[{'t': 'x'}]"
        assert meta["shift_factors"] == {"353.15": 1.0}
        assert meta["a"] == 1


class TestBayesianDirectoryExport:
    def test_summary_has_rhat_ess_and_posterior_written(self, tmp_path):
        class _Mcmc:
            num_warmup = 50

        br = BayesianResult(
            posterior_samples={"G": np.linspace(1.0, 2.0, 20)},
            summary={"G": {"mean": 1.5}},
            diagnostics={
                "r_hat": {"G": 1.01},
                "ess": {"G": 123.0},
                "divergences": 2,
                "bfmi": 0.9,
            },
            num_samples=20,
            num_chains=1,
            mcmc=_Mcmc(),
        )
        state = {
            "timestamp": "t",
            "metadata": {},
            "history": [],
            "fit_result": None,
            "bayesian_result": br,
            "transform_results": {},
        }
        exp = AnalysisExporter()
        exp._write_summary(state, tmp_path)
        exp._write_bayesian_results(state, tmp_path)

        bayes = json.loads((tmp_path / "summary.json").read_text())["bayesian"]
        assert bayes["num_warmup"] == 50
        assert bayes["num_divergences"] == 2
        assert bayes["num_samples"] == 20
        assert bayes["diagnostics"]["r_hat"] == {"G": 1.01}
        assert bayes["diagnostics"]["ess"] == {"G": 123.0}
        post = np.load(tmp_path / "results" / "posterior_samples.npz")
        np.testing.assert_allclose(post["G"], np.linspace(1.0, 2.0, 20))


class TestNPZFitResultUnits:
    def _result(self):
        return FitResult(
            model_name="maxwell",
            model_class_name="Maxwell",
            protocol="relaxation",
            params={"G": 1000.0},
            params_units={"G": "Pa"},
            n_params=1,
            optimization_result=None,
        )

    def test_units_round_trip_via_writer(self, tmp_path):
        path = tmp_path / "fr.npz"
        save_fit_result_npz(self._result(), path)
        assert FitResult.load(str(path)).params_units == {"G": "Pa"}

    def test_loader_accepts_legacy_underscore_key(self, tmp_path):
        path = tmp_path / "fr.npz"
        save_fit_result_npz(self._result(), path)
        with np.load(path) as z:
            arrays = {k: z[k] for k in z.files}
        arrays["_params_units"] = arrays.pop("params_units")
        np.savez(path, **arrays)
        assert FitResult.load(str(path)).params_units == {"G": "Pa"}
