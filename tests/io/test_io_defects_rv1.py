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


# ---------------------------------------------------------------------------
# Iteration 3: TRIOS default flow quantity and SI conversion across formats
# ---------------------------------------------------------------------------

_T_MS = [10, 20, 50, 100, 200]
_G_KPA = [5.9, 5.8, 5.7, 5.5, 5.0]
_HDR = (
    "Filename\tx.tri\nInstrument name\tDiscovery HR-2\nSample name\tS\n"
    "Geometry name\t40 mm parallel plate\n"
)


def _write_relaxation_files(tmp_path):
    import json

    rows = "".join(f"Data point\t{a}\t{b}\n" for a, b in zip(_T_MS, _G_KPA))
    csv = tmp_path / "r.csv"
    csv.write_text(
        _HDR
        + "Number of points\t5\nVariables\tStep time\tRelaxation modulus\n\tms\tkPa\n"
        + rows
    )
    js = {
        "Experiment": {
            "Properties": {"Name": "x"},
            "Procedure": {
                "Name": "Stress Relaxation",
                "Steps": [{"Name": "Relaxation", "Type": "Stress Relaxation"}],
            },
            "Results": [
                {
                    "Properties": {"Name": "r", "Step": 1},
                    "DataSet": [
                        {
                            "Properties": {},
                            "Data": {
                                "columns": [
                                    {
                                        "name": "Step time",
                                        "unit": "ms",
                                        "type": "float",
                                    },
                                    {
                                        "name": "Relaxation Modulus",
                                        "unit": "kPa",
                                        "type": "float",
                                    },
                                ],
                                "values": [[a, b] for a, b in zip(_T_MS, _G_KPA)],
                            },
                        }
                    ],
                }
            ],
        }
    }
    jpath = tmp_path / "r.json"
    jpath.write_text(json.dumps(js))
    return csv, jpath


class TestTriosFlowAndUnits:
    def test_txt_and_csv_flow_ramp_load_same_quantity(self):
        from rheojax.io.readers import load_trios

        t = load_trios("tests/fixtures/trios/flow_ramp.txt")
        c = load_trios("tests/fixtures/trios/flow_ramp.csv")
        assert t.y_units == c.y_units == "Pa.s"
        np.testing.assert_allclose(np.asarray(t.y), np.asarray(c.y))

    @pytest.mark.parametrize("ext", ["csv", "json"])
    def test_real_y_and_time_x_converted_to_si(self, tmp_path, ext):
        from rheojax.io.readers import load_trios

        csv, js = _write_relaxation_files(tmp_path)
        r = load_trios(str(csv if ext == "csv" else js))
        r = r[0] if isinstance(r, list) else r
        np.testing.assert_allclose(np.asarray(r.x), np.array(_T_MS) * 1e-3)
        np.testing.assert_allclose(np.asarray(r.y), np.array(_G_KPA) * 1e3)
        assert (r.x_units, r.y_units) == ("s", "Pa")
        assert r.metadata["source_units"] == {"x": "ms", "y": "kPa"}

    def test_excel_time_x_converted_to_si(self, tmp_path):
        import openpyxl

        from rheojax.io.readers import load_trios

        src = "tests/fixtures/trios/creep_recovery.xlsx"
        ref = load_trios(src)
        ref = ref[0] if isinstance(ref, list) else ref
        wb = openpyxl.load_workbook(src)
        for ws in wb:
            ws["A13"] = "ms"
        wb.save(tmp_path / "ms.xlsx")
        got = load_trios(str(tmp_path / "ms.xlsx"))
        got = got[0] if isinstance(got, list) else got
        np.testing.assert_allclose(np.asarray(got.x), np.asarray(ref.x) * 1e-3)
        assert got.x_units == "s"


class TestTriosCsvDecimalComma:
    @staticmethod
    def _eu(text):
        import re

        return "\n".join(
            "\t".join(re.sub(r"^(-?\d+)\.(\d+)$", r"\1,\2", f) for f in ln.split("\t"))
            for ln in text.split("\n")
        )

    @pytest.mark.parametrize("loader", ["trios", "auto"])
    def test_decimal_comma_csv_matches_dot(self, tmp_path, loader):
        from rheojax.io.readers import auto_load, load_trios

        raw = open("tests/fixtures/trios/frequency_sweep.csv", encoding="utf-8").read()
        p = tmp_path / "eu.csv"
        p.write_text(self._eu(raw), encoding="utf-8")
        fn = load_trios if loader == "trios" else auto_load
        ref = load_trios("tests/fixtures/trios/frequency_sweep.csv")
        got = fn(str(p))
        got = got[0] if isinstance(got, list) else got
        np.testing.assert_allclose(np.asarray(got.x), np.asarray(ref.x))
        np.testing.assert_allclose(np.asarray(got.y), np.asarray(ref.y))

    def test_dot_metadata_field_does_not_force_dot_decimal(self, tmp_path):
        from rheojax.io.readers import load_trios

        raw = open("tests/fixtures/trios/frequency_sweep.csv", encoding="utf-8").read()
        eu = self._eu(raw).replace("\n", "\nFluid density\t0.0000\n", 1)
        p = tmp_path / "eu2.csv"
        p.write_text(eu, encoding="utf-8")
        ref = load_trios("tests/fixtures/trios/frequency_sweep.csv")
        np.testing.assert_allclose(np.asarray(load_trios(str(p)).y), np.asarray(ref.y))


class TestAnalysisExporterRv3:
    @staticmethod
    def _oscillation_pipeline():
        from rheojax.core.data import RheoData
        from rheojax.pipeline import Pipeline

        w = np.logspace(-2, 2, 30)
        G = 1e4 * (1j * w * 0.5) / (1 + 1j * w * 0.5)
        noise = 1 + 0.01 * np.random.default_rng(0).standard_normal(30)
        d = RheoData(
            x=w,
            y=G * noise,
            x_units="rad/s",
            y_units="Pa",
            domain="frequency",
            initial_test_mode="oscillation",
        )
        p = Pipeline()
        p.data = d
        p.fit("maxwell")
        return p

    def test_excel_residuals_split_into_labelled_components(self, tmp_path):
        from rheojax.io.analysis_exporter import AnalysisExporter

        p = self._oscillation_pipeline()
        f = tmp_path / "a.xlsx"
        AnalysisExporter().export_excel(p, str(f), include_plots=False)
        sheets = pd.read_excel(f, sheet_name=None)
        res = sheets["Residuals"]
        assert len(res) == len(sheets["Predictions"]) == 30
        cols = [c for c in res.columns if c != "Index"]
        assert len(cols) == 2 and "G'" in cols[0] and "G''" in cols[1]
        fr = p.get_fit_result()
        np.testing.assert_allclose(res[cols[0]], np.asarray(fr.residuals)[:30])
        np.testing.assert_allclose(res[cols[1]], np.asarray(fr.residuals)[30:])

    def test_export_directory_with_non_finite_parameter(self, tmp_path):
        import json

        from rheojax.core.fit_result import FitResult
        from rheojax.io.analysis_exporter import AnalysisExporter

        p = self._oscillation_pipeline()
        fr = p.get_fit_result()
        params = dict(fr.params)
        first = next(iter(params))
        params[first] = float("nan")
        bad = FitResult(
            model_name=fr.model_name,
            model_class_name=fr.model_class_name,
            protocol=fr.protocol,
            params=params,
            params_units=fr.params_units,
            n_params=len(params),
            optimization_result=fr.optimization_result,
            fitted_curve=fr.fitted_curve,
            X=fr.X,
            y=fr.y,
        )
        p.get_fit_result = lambda: bad
        out = tmp_path / "out"
        AnalysisExporter().export_directory(
            p, str(out), include_figures=False, include_diagnostics=False
        )
        summary = json.loads((out / "summary.json").read_text())
        assert summary["fit"]["params"][first] == "nan"
        assert f"{first} = nan" in (out / "summary.txt").read_text()


class TestTriosQuantitySelector:
    FIXTURES = {
        "txt": "tests/fixtures/trios/flow_ramp.txt",
        "csv": "tests/fixtures/trios/flow_ramp.csv",
    }

    @pytest.mark.parametrize("ext", ["txt", "csv"])
    def test_default_is_viscosity_with_quantity_metadata(self, ext):
        from rheojax.io.readers import load_trios

        r = load_trios(self.FIXTURES[ext])
        assert r.y_units == "Pa.s"
        assert r.metadata["y_quantity"] == "viscosity"

    @pytest.mark.parametrize("ext", ["txt", "csv"])
    @pytest.mark.parametrize("kw", [{"quantity": "stress"}, {"y_col": "Shear Stress"}])
    def test_explicit_stress_selection(self, ext, kw):
        from rheojax.io.readers import load_trios

        r = load_trios(self.FIXTURES[ext], **kw)
        assert r.y_units == "Pa"
        assert r.metadata["y_quantity"] == "stress"
        np.testing.assert_allclose(np.asarray(r.y)[:2], [3.1623, 4.6416])

    @pytest.mark.parametrize("ext", ["txt", "csv"])
    def test_explicit_viscosity_selection_and_chunked_txt(self, ext):
        from rheojax.io.readers import load_trios

        r = load_trios(self.FIXTURES[ext], quantity="viscosity")
        assert r.metadata["y_quantity"] == "viscosity"
        if ext == "txt":
            rc = load_trios(self.FIXTURES[ext], chunk_size=4, quantity="stress")
            assert rc.y_units == "Pa" and rc.metadata["y_quantity"] == "stress"

    @pytest.mark.parametrize("ext", ["txt", "csv"])
    def test_bad_selection_raises(self, ext):
        from rheojax.io.readers import load_trios

        with pytest.raises(ValueError, match="not found"):
            load_trios(self.FIXTURES[ext], y_col="No Such Column")
        with pytest.raises(ValueError, match="quantity must be"):
            load_trios(self.FIXTURES[ext], quantity="torque")

    def test_stress_metadata_is_rejected_by_viscosity_model(self):
        from rheojax.io.readers import load_trios
        from rheojax.models import PowerLaw

        r = load_trios(self.FIXTURES["txt"], quantity="stress")
        with pytest.raises(ValueError, match="viscosity"):
            PowerLaw().fit(r)

    def test_auto_load_passes_selector(self):
        from rheojax.io.readers import auto_load

        r = auto_load(self.FIXTURES["txt"], quantity="stress")
        assert r.y_units == "Pa"


class TestTriosCsvSemicolon:
    @pytest.mark.parametrize("decimal", [".", ","])
    @pytest.mark.parametrize("loader", ["trios", "auto"])
    def test_semicolon_delimited_matches_tab(self, tmp_path, decimal, loader):
        import re

        from rheojax.io.readers import auto_load, load_trios

        src = "tests/fixtures/trios/frequency_sweep.csv"
        raw = open(src, encoding="utf-8").read()
        text = raw.replace("\t", ";")
        if decimal == ",":
            text = re.sub(r"(?<=\d)\.(?=\d)", ",", text)
        p = tmp_path / "semi.csv"
        p.write_text(text, encoding="utf-8")
        ref = load_trios(src)
        got = (load_trios if loader == "trios" else auto_load)(str(p))
        got = got[0] if isinstance(got, list) else got
        np.testing.assert_allclose(np.asarray(got.x), np.asarray(ref.x))
        np.testing.assert_allclose(np.asarray(got.y), np.asarray(ref.y))
        for key in ("sample_name", "instrument_name", "geometry"):
            assert got.metadata.get(key) == ref.metadata.get(key)
