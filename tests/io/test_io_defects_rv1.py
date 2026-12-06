"""Regression tests for the io review findings (IO-1 .. IO-8)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rheojax.io.readers import load_csv, load_excel
from rheojax.io.readers._utils import extract_unit_from_header

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# IO-1: square-bracket unit headers
# ---------------------------------------------------------------------------


class TestBracketUnits:
    def test_extract_unit_accepts_matched_pairs_only(self):
        assert extract_unit_from_header("Stress [MPa]") == ("Stress", "MPa")
        assert extract_unit_from_header("Stress (MPa)") == ("Stress", "MPa")
        assert extract_unit_from_header("Stress (MPa]") == ("Stress (MPa]", None)

    @pytest.mark.parametrize("kind", ["csv", "xlsx"])
    def test_square_bracket_matches_parenthesised(self, tmp_path, kind):
        def load(xh, yh):
            p = tmp_path / f"d_{abs(hash((xh, yh)))}.{kind}"
            df = pd.DataFrame({xh: [1.0, 2.0], yh: [3.0, 4.0]})
            if kind == "csv":
                df.to_csv(p, index=False)
                return load_csv(str(p), x_col=xh, y_col=yh)
            df.to_excel(p, index=False)
            return load_excel(str(p), x_col=xh, y_col=yh)

        sq = load("Time [ms]", "Stress [MPa]")
        rd = load("Time (ms)", "Stress (MPa)")
        np.testing.assert_allclose(sq.x, [1e-3, 2e-3])
        np.testing.assert_allclose(sq.y, [3e6, 4e6])
        assert (sq.x_units, sq.y_units) == (rd.x_units, rd.y_units) == ("s", "Pa")

    @pytest.mark.parametrize("kind", ["csv", "xlsx"])
    def test_unparseable_unit_is_not_guessed_as_si(self, tmp_path, kind):
        yh = "Stress [MPa"  # unmatched bracket: unit cannot be parsed
        p = tmp_path / f"u.{kind}"
        df = pd.DataFrame({"Time (s)": [1.0, 2.0], yh: [3.0, 4.0]})
        if kind == "csv":
            df.to_csv(p, index=False)
            r = load_csv(str(p), x_col="Time (s)", y_col=yh)
        else:
            df.to_excel(p, index=False)
            r = load_excel(str(p), x_col="Time (s)", y_col=yh)
        assert r.y_units is None
        np.testing.assert_allclose(r.y, [3.0, 4.0])

    @pytest.mark.parametrize("kind", ["csv", "xlsx"])
    def test_complex_components_square_bracket(self, tmp_path, kind):
        cols = ["Freq [Hz]", "G' [kPa]", "G'' [kPa]"]
        df = pd.DataFrame(
            {cols[0]: [1.0, 2.0], cols[1]: [3.0, 4.0], cols[2]: [1.0, 2.0]}
        )
        p = tmp_path / f"c.{kind}"
        if kind == "csv":
            df.to_csv(p, index=False)
            r = load_csv(str(p), x_col=cols[0], y_cols=cols[1:])
        else:
            df.to_excel(p, index=False)
            r = load_excel(str(p), x_col=cols[0], y_cols=cols[1:])
        np.testing.assert_allclose(np.asarray(r.y), [3e3 + 1e3j, 4e3 + 2e3j])
        assert r.y_units == "Pa"


# ---------------------------------------------------------------------------
# IO-2 / IO-5: Anton Paar per-interval temperature and trailing tabs
# ---------------------------------------------------------------------------

AP_FIXTURE = "tests/fixtures/rheocompass/multi_interval.csv"


class TestAntonPaarIntervals:
    def test_per_interval_temperature_kelvin(self):
        from rheojax.io.readers import load_anton_paar

        res = load_anton_paar(AP_FIXTURE)
        temps = [r.metadata["temperature"] for r in res]
        np.testing.assert_allclose(temps, [298.15, 313.15, 333.15])
        np.testing.assert_allclose(
            [r.metadata["temperature_celsius"] for r in res], [25.0, 40.0, 60.0]
        )

    def test_interval_temperature_overrides_global(self, tmp_path):
        from rheojax.io.readers import load_anton_paar

        text = open(AP_FIXTURE, encoding="utf-8").read()
        text = text.replace("Gap:\t1.0 mm", "Gap:\t1.0 mm\nTemperature:\t99.0 °C", 1)
        p = tmp_path / "g.csv"
        p.write_text(text, encoding="utf-8")
        temps = [r.metadata["temperature"] for r in load_anton_paar(str(p))]
        np.testing.assert_allclose(temps, [298.15, 313.15, 333.15])

    def test_trailing_tab_on_data_rows(self, tmp_path):
        from rheojax.io.readers import load_anton_paar

        text = open(AP_FIXTURE, encoding="utf-8").read()
        text = "\n".join(
            ln + "\t" if ln[:1].isdigit() else ln for ln in text.split("\n")
        )
        p = tmp_path / "t.csv"
        p.write_text(text, encoding="utf-8")
        ref = load_anton_paar(AP_FIXTURE)
        res = load_anton_paar(str(p))
        assert [len(r.x) for r in res] == [len(r.x) for r in ref]
        np.testing.assert_allclose(np.asarray(res[0].y), np.asarray(ref[0].y))

    def test_overlong_row_with_data_is_diagnosed(self, tmp_path):
        from rheojax.io.readers.anton_paar import parse_rheocompass_intervals

        text = open(AP_FIXTURE, encoding="utf-8").read()
        text = text.replace("1.0\t1000\t100\t1005", "1.0\t1000\t100\t1005\t7", 1)
        p = tmp_path / "o.csv"
        p.write_text(text, encoding="utf-8")
        meta, blocks = parse_rheocompass_intervals(str(p))
        assert meta["n_intervals_skipped"] == 1
        assert "fields" in meta["skipped_intervals"][0][1]

    def test_terminal_empty_measurement_stays_nan(self, tmp_path):
        from rheojax.io.readers.anton_paar import parse_rheocompass_intervals

        text = open(AP_FIXTURE, encoding="utf-8").read()
        text = text.replace("1.0\t1000\t100\t1005", "1.0\t1000\t100\t", 1)
        p = tmp_path / "e.csv"
        p.write_text(text, encoding="utf-8")
        _, blocks = parse_rheocompass_intervals(str(p))
        assert np.isnan(blocks[0].df.iloc[0, 3])
        assert len(blocks[0].df) == 5

    def test_load_tts_expands_temperature_sweep_file(self):
        from rheojax.io.readers import load_tts

        res = load_tts([AP_FIXTURE], T_ref=313.15)
        np.testing.assert_allclose(
            [r.metadata["temperature"] for r in res], [298.15, 313.15, 333.15]
        )
        assert all(r.metadata["T_ref"] == 313.15 for r in res)


# ---------------------------------------------------------------------------
# IO-6: TRIOS TXT header temperature and decimal-comma data
# ---------------------------------------------------------------------------

TRIOS_FLOW = "tests/fixtures/trios/flow_ramp.txt"


class TestTriosTxt:
    def test_header_temperature_in_kelvin(self):
        from rheojax.io.readers import load_trios

        r = load_trios(TRIOS_FLOW)
        assert r.metadata["temperature"] == pytest.approx(298.15)
        assert r.metadata["temperature_celsius"] == pytest.approx(25.0)

    def test_step_temperature_overrides_header(self, tmp_path):
        from rheojax.io.readers import load_trios

        text = open(TRIOS_FLOW, encoding="utf-8").read()
        text = text.replace("[step]\n1\n", "[step]\n1\nStep name\tRamp (40.0 °C)\n", 1)
        p = tmp_path / "s.txt"
        p.write_text(text, encoding="utf-8")
        r = load_trios(str(p))
        assert r.metadata["temperature"] == pytest.approx(313.15)

    def test_decimal_comma_matches_dot(self, tmp_path):
        import re

        from rheojax.io.readers import load_trios

        text = open(TRIOS_FLOW, encoding="utf-8").read()
        head, body = text.split("[step]", 1)
        eu = head + "[step]" + re.sub(r"(\d)\.(\d)", r"\1,\2", body)
        p = tmp_path / "eu.txt"
        p.write_text(eu, encoding="utf-8")
        ref = load_trios(TRIOS_FLOW)
        r = load_trios(str(p))
        np.testing.assert_allclose(np.asarray(r.x), np.asarray(ref.x))
        np.testing.assert_allclose(np.asarray(r.y), np.asarray(ref.y))

    def test_decimal_comma_chunked(self, tmp_path):
        from rheojax.io.readers.trios import load_trios_chunked

        rows = [f"data point {i}\t{0.5 + i}\t{1000 + 10.5 * i}" for i in range(12)]
        body = "\n".join(
            [
                "Filename\tt.txt",
                "",
                "[step]",
                "Number of points\t12",
                "Variables\tTime\tStress",
                "\ts\tPa",
                *rows,
            ]
        )
        dot = tmp_path / "dot.txt"
        dot.write_text(body + "\n")
        eu = tmp_path / "eu.txt"
        eu.write_text(
            body.replace(".", ",", body.count(".")).replace("t,txt", "t.txt") + "\n"
        )

        def load(path):
            ch = list(load_trios_chunked(str(path), chunk_size=5))
            return (
                np.concatenate([c.x for c in ch]),
                np.concatenate([c.y for c in ch]),
            )

        (xd, yd), (xe, ye) = load(dot), load(eu)
        np.testing.assert_allclose(xe, xd)
        np.testing.assert_allclose(ye, yd)


# ---------------------------------------------------------------------------
# IO-3 / IO-8: Excel data export
# ---------------------------------------------------------------------------


class TestExcelData:
    @staticmethod
    def _rd(complex_y=False):
        from rheojax.core.data import RheoData

        x = np.logspace(-1, 1, 4)
        y = x * 10 + (1j * x if complex_y else 0)
        return RheoData(
            x=x,
            y=y,
            x_units="rad/s",
            y_units="Pa",
            domain="frequency",
            metadata={"test_mode": "oscillation"},
        )

    def test_save_excel_accepts_rheodata(self, tmp_path):
        from rheojax.io.writers import save_excel

        d = self._rd()
        save_excel(d, tmp_path / "d.xlsx")
        df = pd.read_excel(tmp_path / "d.xlsx", sheet_name="Data")
        assert list(df.columns) == ["x (rad/s)", "y (Pa)"]
        np.testing.assert_allclose(df.iloc[:, 0], d.x)
        np.testing.assert_allclose(df.iloc[:, 1], d.y)

    def test_complex_components_and_load_excel_round_trip(self, tmp_path):
        from rheojax.io.writers import save_excel

        d = self._rd(complex_y=True)
        save_excel(d, tmp_path / "c.xlsx")
        df = pd.read_excel(tmp_path / "c.xlsx", sheet_name="Data")
        assert list(df.columns) == ["x (rad/s)", "y_real (Pa)", "y_imag (Pa)"]
        np.testing.assert_allclose(df.iloc[:, 2], np.imag(d.y))

    def test_gui_export_service_xlsx(self, tmp_path):
        from rheojax.gui.services.export_service import ExportService

        ExportService().export_data(self._rd(), str(tmp_path / "g.xlsx"))
        assert "Data" in pd.ExcelFile(tmp_path / "g.xlsx").sheet_names

    def test_pipeline_excel_has_no_predictions_sheet_without_fit(self, tmp_path):
        # Measured values must never be relabelled as model predictions.
        from rheojax.pipeline import Pipeline

        p = Pipeline()
        p.data = self._rd()
        p.save(str(tmp_path / "q.xlsx"), format="excel")
        sheets = pd.ExcelFile(tmp_path / "q.xlsx").sheet_names
        assert "Data" in sheets
        assert "Predictions" not in sheets

    def test_pipeline_excel_keeps_x_and_units(self, tmp_path):
        from rheojax.pipeline import Pipeline

        p = Pipeline()
        p.data = self._rd()
        p.save(str(tmp_path / "p.xlsx"), format="excel")
        df = pd.read_excel(tmp_path / "p.xlsx", sheet_name="Data")
        np.testing.assert_allclose(df["x (rad/s)"], p.data.x)

    def test_mismatched_data_rejected_before_file_created(self, tmp_path):
        from rheojax.io.writers import save_excel

        with pytest.raises(ValueError, match="matching lengths"):
            save_excel({"data": {"x": [1.0, 2.0], "y": [1.0]}}, tmp_path / "m.xlsx")
        assert not list(tmp_path.glob("*"))

    @pytest.mark.parametrize(
        "payload,kw",
        [({"oops": 1}, {}), ({"plots": {"a": object()}}, {"include_plots": False})],
    )
    def test_no_recognised_keys_raises_value_error(self, tmp_path, payload, kw):
        from rheojax.io.writers import save_excel

        with pytest.raises(ValueError, match="No exportable content"):
            save_excel(payload, tmp_path / "n.xlsx", **kw)
        assert not list(tmp_path.glob("*"))


# ---------------------------------------------------------------------------
# IO-4 / IO-7: HDF5 metadata
# ---------------------------------------------------------------------------


class TestHdf5Metadata:
    @staticmethod
    def _roundtrip(tmp_path, meta):
        from rheojax.core.data import RheoData
        from rheojax.io.writers import load_hdf5, save_hdf5

        x = np.linspace(0, 1, 5)
        d = RheoData(x=x, y=np.exp(-x), domain="time", metadata=dict(meta))
        save_hdf5(d, tmp_path / "m.h5")
        return load_hdf5(tmp_path / "m.h5").metadata

    def test_oversized_numeric_list(self, tmp_path):
        vals = list(np.linspace(0, 1, 10000))
        out = self._roundtrip(tmp_path, {"v": vals})
        np.testing.assert_allclose(out["v"], vals)

    def test_numpy_string_array(self, tmp_path):
        out = self._roundtrip(tmp_path, {"a": np.array(["a", "bb"])})
        assert list(out["a"]) == ["a", "bb"]

    def test_large_unicode_array_and_nested(self, tmp_path):
        big = np.array([f"label-{i}-é" for i in range(8000)])
        out = self._roundtrip(tmp_path, {"sub": {"big": big, "n": [1.5, 2.5]}})
        assert list(out["sub"]["big"]) == list(big)
        np.testing.assert_allclose(out["sub"]["n"], [1.5, 2.5])

    @pytest.mark.parametrize("literal", ["__None__", "__rheojax_None__"])
    def test_sentinel_lookalike_string_is_not_none(self, tmp_path, literal):
        out = self._roundtrip(tmp_path, {"s": literal, "n": None})
        assert out["s"] == literal
        assert out["n"] is None

    def test_legacy_none_markers_still_read(self, tmp_path):
        import h5py

        from rheojax.io.writers import hdf5_writer

        x = np.linspace(0, 1, 5)
        from rheojax.core.data import RheoData
        from rheojax.io.writers import load_hdf5, save_hdf5

        save_hdf5(
            RheoData(x=x, y=x + 1, domain="time", metadata={"keep": 1.0}),
            tmp_path / "l.h5",
        )
        with h5py.File(tmp_path / "l.h5", "r+") as f:
            g = next(g for g in f.values() if hdf5_writer._NONE_KEYS_ATTR in g.attrs)
            del g.attrs[hdf5_writer._NONE_KEYS_ATTR]
            g.attrs["old"] = "__None__"
            g.attrs["old2"] = "__rheojax_None__"
        md = load_hdf5(tmp_path / "l.h5").metadata
        assert md["old"] is None and md["old2"] is None


class TestHdf5ReservedKeys:
    @pytest.mark.parametrize(
        "key",
        [
            "__rheojax_none_keys__",
            "__rheojax_v1_none_keys__",
            "__rheojax_json_keys__",
            "__rheojax_esc__x",
        ],
    )
    def test_user_key_colliding_with_bookkeeping_name(self, tmp_path, key):
        out = TestHdf5Metadata._roundtrip(
            tmp_path, {key: "client key", "n": None, "s": "__None__"}
        )
        assert out[key] == "client key"
        assert out["n"] is None and out["s"] == "__None__"

    def test_user_dict_and_json_value_under_reserved_name(self, tmp_path):
        out = TestHdf5Metadata._roundtrip(
            tmp_path, {"__rheojax_none_keys__": {"a": 1.0}, "m": {1.5: "x"}}
        )
        assert out["__rheojax_none_keys__"] == {"a": 1.0}
        assert out["m"] == {1.5: "x"}

    def test_legacy_non_json_none_keys_attribute_does_not_raise(self, tmp_path):
        import h5py

        from rheojax.io.writers import load_hdf5

        TestHdf5Metadata._roundtrip(tmp_path, {"keep": 1.0})
        with h5py.File(tmp_path / "m.h5", "r+") as f:
            g = next(g for g in f.values() if "keep" in g.attrs)
            del g.attrs["__rheojax_v1_none_keys__"]  # legacy file: no marker
            g.attrs["__rheojax_none_keys__"] = "ordinary text"
            g.attrs["old"] = "__None__"
        md = load_hdf5(tmp_path / "m.h5").metadata
        assert md["__rheojax_none_keys__"] == "ordinary text"
        assert md["old"] is None

    def test_legacy_group_with_escape_prefix_attribute_read_verbatim(self, tmp_path):
        import h5py

        from rheojax.io.writers import load_hdf5

        TestHdf5Metadata._roundtrip(tmp_path, {"keep": 1.0})
        with h5py.File(tmp_path / "m.h5", "r+") as f:
            g = next(g for g in f.values() if "keep" in g.attrs)
            del g.attrs["__rheojax_v1_none_keys__"]  # unversioned legacy group
            g.attrs["sample"] = "good"
            g.attrs["__rheojax_esc__sample"] = "legacy collision"
        md = load_hdf5(tmp_path / "m.h5").metadata
        assert md["sample"] == "good"
        assert md["__rheojax_esc__sample"] == "legacy collision"

    def test_new_file_round_trips_reserved_and_escape_prefixed_names(self, tmp_path):
        meta = {
            "sample": "good",
            "__rheojax_esc__sample": "escaped-looking",
            "__rheojax_v1_none_keys__": "reserved",
            "sub": {"__rheojax_esc__sample": 2.0, "sample": 1.0},
        }
        out = TestHdf5Metadata._roundtrip(tmp_path, meta)
        for k, v in meta.items():
            assert out[k] == v


# ---------------------------------------------------------------------------
# Chunked TRIOS reader: segments without a "Number of points" line
# ---------------------------------------------------------------------------


class TestTriosChunkedFallback:
    def test_flow_ramp_fixture_not_silently_empty(self):
        from rheojax.io.readers import load_trios
        from rheojax.io.readers.trios import load_trios_chunked

        ref = load_trios(TRIOS_FLOW)
        chunks = list(load_trios_chunked(TRIOS_FLOW, chunk_size=4))
        assert [len(c.x) for c in chunks] == [4, 4, 2]
        np.testing.assert_allclose(np.concatenate([c.x for c in chunks]), ref.x)
        np.testing.assert_allclose(np.concatenate([c.y for c in chunks]), ref.y)
        assert chunks[0].metadata["temperature"] == pytest.approx(298.15)

    def test_explicit_chunk_size_through_load_trios(self):
        from rheojax.io.readers import load_trios

        ref = load_trios(TRIOS_FLOW)
        r = load_trios(TRIOS_FLOW, chunk_size=4)
        np.testing.assert_allclose(np.asarray(r.y), np.asarray(ref.y))

    def test_auto_chunked_multi_segment_keeps_every_segment(
        self, tmp_path, monkeypatch
    ):
        from rheojax.io.readers import load_trios
        from rheojax.io.readers.trios import txt

        text = open(TRIOS_FLOW, encoding="utf-8").read()
        second = text.split("[step]\n1\n", 1)[1]
        p = tmp_path / "two.txt"
        p.write_text(text + "\n[step]\n2\n" + second, encoding="utf-8")
        ref = load_trios(str(p))
        monkeypatch.setattr(txt, "AUTO_CHUNK_THRESHOLD_MB", 0.0)
        got = load_trios(str(p))
        assert isinstance(got, list) and len(got) == len(ref) == 2
        for a, b in zip(got, ref, strict=True):
            np.testing.assert_allclose(np.asarray(a.y), np.asarray(b.y))

    def test_unparseable_numeric_segment_raises_with_context(self, tmp_path):
        from rheojax.io.readers.trios import load_trios_chunked

        body = "\n".join(
            [
                "Filename\tt.txt",
                "",
                "[step]",
                "1",
                "A\tB",
                "x\ty",
                "abc\tdef",
                "ghi\t1.0",
                "",
            ]
        )
        p = tmp_path / "bad.txt"
        p.write_text(body)
        with pytest.raises(ValueError, match="segment starting at line 3"):
            list(load_trios_chunked(str(p)))

    def test_dataless_step_still_skipped(self, tmp_path):
        from rheojax.io.readers.trios import load_trios_chunked

        body = "\n".join(
            [
                "Filename\tt.txt",
                "",
                "[step]",
                "Temperature\t°C",
                "25.0",
                "",
                "[step]",
                "Number of points\t2",
                "Variables\tTime\tStress",
                "\ts\tPa",
                "data point 1\t0.1\t1.0",
                "data point 2\t0.2\t2.0",
                "",
            ]
        )
        p = tmp_path / "ok.txt"
        p.write_text(body)
        chunks = list(load_trios_chunked(str(p)))
        assert len(chunks) == 1 and len(chunks[0].x) == 2
