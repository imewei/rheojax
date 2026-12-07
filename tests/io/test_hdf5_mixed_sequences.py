"""Mixed-type metadata sequences must round-trip through HDF5 or warn (IO-2)."""

import warnings

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from rheojax.core.data import RheoData  # noqa: E402
from rheojax.io._exceptions import RheoJaxValidationWarning  # noqa: E402
from rheojax.io.writers.hdf5_writer import load_hdf5, save_hdf5  # noqa: E402


def _roundtrip(tmp_path, meta):
    rd = RheoData(
        x=np.linspace(1, 2, 5),
        y=np.linspace(2, 1, 5),
        domain="time",
        metadata=dict(meta),
    )
    path = tmp_path / "m.h5"
    save_hdf5(rd, path)
    return load_hdf5(path).metadata


@pytest.mark.smoke
class TestMixedSequences:
    @pytest.mark.parametrize(
        "value",
        [[1, "a"], ["a", 2.5, True], [None, 2.0], ["x", None]],
    )
    def test_mixed_lists_keep_their_element_types(self, tmp_path, value):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RheoJaxValidationWarning)
            meta = _roundtrip(tmp_path, {"mixed": value})
        assert list(meta["mixed"]) == value
        assert [type(v) for v in meta["mixed"]] == [type(v) for v in value]

    def test_mixed_object_array_is_saved_not_aborted(self, tmp_path):
        arr = np.array([1, "x"], dtype=object)
        meta = _roundtrip(tmp_path, {"obj": arr})
        assert list(meta["obj"]) == [1, "x"]

    def test_object_array_with_none_is_saved(self, tmp_path):
        arr = np.array([None, 2.0], dtype=object)
        meta = _roundtrip(tmp_path, {"obj": arr})
        assert list(meta["obj"]) == [None, 2.0]

    def test_nested_mixed_sequences_keep_types(self, tmp_path):
        meta = _roundtrip(tmp_path, {"nest": {"inner": [1, "a"]}})
        assert meta["nest"]["inner"] == [1, "a"]

    def test_unencodable_mixed_list_warns_and_is_stringified(self, tmp_path):
        class Opaque:
            def __repr__(self):
                return "<opaque>"

        with pytest.warns(RheoJaxValidationWarning, match="mixed-type"):
            meta = _roundtrip(tmp_path, {"bad": [1, Opaque()]})
        assert "<opaque>" in meta["bad"]

    def test_homogeneous_sequences_are_unchanged(self, tmp_path):
        meta = _roundtrip(
            tmp_path,
            {"nums": [1, 2, 3], "strs": ["a", "b"], "floats": [0.5, 1.5]},
        )
        assert list(meta["nums"]) == [1, 2, 3]
        assert list(meta["strs"]) == ["a", "b"]
        assert list(meta["floats"]) == [0.5, 1.5]


# ---------------------------------------------------------------------------
# IO3-2 / IO3-5 / IO3-9
# ---------------------------------------------------------------------------


@pytest.mark.smoke
class TestDeclaredTestModeOnly:
    def test_detected_guess_is_not_promoted_to_a_declaration(self, tmp_path):
        t = np.linspace(0.1, 10, 20)
        rd = RheoData(x=t, y=1 - np.exp(-t))
        assert rd.test_mode == "creep" and not rd.test_mode_confident
        path = tmp_path / "g.h5"
        save_hdf5(rd, path)
        with h5py.File(path, "r") as f:
            assert "test_mode" not in f.attrs
        loaded = load_hdf5(path)
        assert "test_mode" not in loaded.metadata
        assert not loaded.test_mode_confident

    def test_declared_mode_survives(self, tmp_path):
        t = np.linspace(0.1, 10, 20)
        rd = RheoData(x=t, y=1 - np.exp(-t), metadata={"test_mode": "creep"})
        path = tmp_path / "d.h5"
        save_hdf5(rd, path)
        loaded = load_hdf5(path)
        assert loaded.test_mode == "creep" and loaded.test_mode_confident

    def test_legacy_file_with_attribute_is_read_as_declared(self, tmp_path):
        t = np.linspace(0.1, 10, 20)
        rd = RheoData(x=t, y=1 - np.exp(-t))
        path = tmp_path / "l.h5"
        save_hdf5(rd, path)
        with h5py.File(path, "r+") as f:
            f.attrs["test_mode"] = "creep"
        assert load_hdf5(path).test_mode_confident


@pytest.mark.smoke
class TestFitResultMetadata:
    def _result(self, metadata):
        from rheojax.core.fit_result import FitResult

        return FitResult(
            model_name="m",
            model_class_name="M",
            protocol="relaxation",
            params={"a": 1.0},
            params_units={},
            n_params=1,
            optimization_result=None,
            metadata=metadata,
        )

    def test_error_metadata_of_a_failed_fit_round_trips(self, tmp_path):
        from rheojax.core.fit_result import FitResult
        from rheojax.models import Maxwell

        failed = Maxwell()._make_error_result("relaxation", RuntimeError("diverged"))
        path = tmp_path / "f.h5"
        failed.save(str(path))
        loaded = FitResult.load(str(path))
        assert loaded.metadata["error"] == "diverged"
        assert loaded.metadata["error_type"] == "RuntimeError"

    def test_user_metadata_round_trips(self, tmp_path):
        from rheojax.core.fit_result import FitResult

        meta = {"note": "x", "temps": [1, 2], "nested": {"k": 3.5}}
        path = tmp_path / "u.h5"
        self._result(meta).save(str(path))
        got = FitResult.load(str(path)).metadata
        assert got["note"] == "x"
        assert list(got["temps"]) == [1, 2]
        assert got["nested"]["k"] == 3.5

    def test_archive_without_metadata_group_loads(self, tmp_path):
        from rheojax.core.fit_result import FitResult

        path = tmp_path / "n.h5"
        self._result({"k": 1}).save(str(path))
        with h5py.File(path, "r+") as f:
            del f["metadata"]
        assert FitResult.load(str(path)).metadata == {}


@pytest.mark.smoke
class TestScalarAndNumericTypes:
    def test_bool_and_int_stay_distinct(self, tmp_path):
        meta = _roundtrip(tmp_path, {"mix": [True, 2], "flags": [True, False]})
        assert meta["mix"] == [True, 2]
        assert [type(v) for v in meta["mix"]] == [bool, int]
        assert [bool(v) for v in meta["flags"]] == [True, False]

    def test_complex_scalar_is_native(self, tmp_path):
        meta = _roundtrip(tmp_path, {"z": 1 + 2j})
        assert meta["z"] == 1 + 2j

    @pytest.mark.parametrize("big", [2**70, -(2**70), 2**64])
    def test_oversized_int_does_not_abort_the_save(self, tmp_path, big):
        meta = _roundtrip(tmp_path, {"big": big, "ok": 3})
        assert meta["big"] == big and isinstance(meta["big"], int)
        assert meta["ok"] == 3

    def test_oversized_int_in_a_list_is_kept_exact(self, tmp_path):
        meta = _roundtrip(tmp_path, {"seq": [1, 2**70]})
        assert list(meta["seq"]) == [1, 2**70]
