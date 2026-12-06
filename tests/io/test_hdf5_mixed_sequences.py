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
