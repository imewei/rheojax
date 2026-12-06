"""Robustness tests for CSV/auto reader delimiter and encoding inference."""

from pathlib import Path

import numpy as np
import pytest

from rheojax.io.readers import auto_load, load_csv


def _write(path: Path, content: str, encoding="utf-8"):
    path.write_bytes(content.encode(encoding))


def test_load_csv_semicolon_windows1252(tmp_path: Path):
    csv_path = tmp_path / "semicol.csv"
    _write(csv_path, "Time (s);Stress [Pa]\n1,0;10,5\n2,0;20,5\n", encoding="cp1252")

    data = load_csv(csv_path, x_col=0, y_col=1, delimiter=None)
    assert np.isclose(data.x[0], 1.0)
    assert np.isclose(data.y[1], 20.5)


def test_load_csv_tab_bom(tmp_path: Path):
    csv_path = tmp_path / "tab.tsv"
    # UTF-8 BOM + tab
    content = "\ufefftime\tstress\n1\t3.0\n"
    _write(csv_path, content, encoding="utf-8")

    data = load_csv(csv_path, x_col="time", y_col="stress", delimiter=None)
    assert len(data.x) == 1
    assert np.isclose(data.y[0], 3.0)


def test_auto_load_excel_fallback_on_dat(tmp_path: Path):
    try:
        import pandas as pd  # noqa: F401
    except ImportError:
        pytest.skip("pandas not installed")

    excel_path = tmp_path / "sample.dat"
    # Simple two-column Excel file
    import pandas as pd

    df = pd.DataFrame({"time": [1, 2], "stress": [3.0, 4.0]})
    df.to_excel(excel_path, index=False)

    data = auto_load(excel_path, x_col="time", y_col="stress")
    assert len(data.x) == 2
    assert np.isclose(data.y[1], 4.0)
    # Verify actual column values are correct (guards against pandas index offset)
    np.testing.assert_allclose(data.x, [1.0, 2.0], rtol=1e-10)
    np.testing.assert_allclose(data.y, [3.0, 4.0], rtol=1e-10)


def test_load_csv_quoted_semicolon_with_preamble(tmp_path: Path):
    csv_path = tmp_path / "quoted.csv"
    content = '# header line\n# second\n"Time (s)";"Stress [Pa]"\n"1,000";"10,5"\n'
    _write(csv_path, content, encoding="cp1252")

    data = load_csv(csv_path, x_col=0, y_col=1, delimiter=None, header=2)
    assert np.isclose(data.x[0], 1.0)
    assert np.isclose(data.y[0], 10.5)


def test_load_csv_utf16_tab(tmp_path: Path):
    csv_path = tmp_path / "utf16.tsv"
    content = "time\tstress\n1\t5.5\n"
    _write(csv_path, content, encoding="utf-16le")

    data = load_csv(csv_path, x_col=0, y_col=1, delimiter="\t", header=0)
    assert np.isclose(data.y[0], 5.5)


def test_load_csv_comment_preamble_autodetect(tmp_path: Path):
    """Test automatic detection of # comment preamble lines."""
    csv_path = tmp_path / "preamble.csv"
    csv_path.write_text("# comment1\n# comment2\ntime,stress\n1.0,100\n2.0,200\n")
    data = load_csv(str(csv_path), x_col="time", y_col="stress")
    assert len(data.x) == 2
    np.testing.assert_allclose(data.x, [1.0, 2.0], rtol=1e-10)
    np.testing.assert_allclose(data.y, [100.0, 200.0], rtol=1e-10)


def test_load_csv_hash_prefixed_header_is_not_stripped_as_preamble(tmp_path: Path):
    """A '#'-prefixed header row (numpy.savetxt style, e.g. "#time,stress")
    is real column data, not a metadata preamble -- the auto-comment
    detector must not enable comment='#' when the caller's usecols already
    carry that literal '#' prefix, or pandas strips the very header row
    usecols expects to find.
    """
    csv_path = tmp_path / "hashheader.csv"
    csv_path.write_text("#time,stress\n0.1,100\n0.2,95\n")

    data = auto_load(str(csv_path))
    np.testing.assert_allclose(data.x, [0.1, 0.2], rtol=1e-10)
    np.testing.assert_allclose(data.y, [100.0, 95.0], rtol=1e-10)


def test_load_csv_semicolon_values(tmp_path: Path):
    """Test that column values are correctly extracted after delimiter detection."""
    csv_path = tmp_path / "simple.csv"
    _write(csv_path, "time,stress\n1.0,3.0\n2.0,4.0\n")

    data = load_csv(csv_path, x_col="time", y_col="stress")
    np.testing.assert_allclose(data.x, [1.0, 2.0], rtol=1e-10)
    np.testing.assert_allclose(data.y, [3.0, 4.0], rtol=1e-10)


def test_to_float_eu_locale_mixed_with_plain_and_thousands():
    """Regression test for two _to_float bugs found in PR #67 review:

    1. A plain US-style decimal ("5.5") in an EU-detected column must not
       have its dot blanket-stripped into 55.0.
    2. A dot-only EU-thousands-grouped value ("1.234" meaning 1234) must not
       be left as the literal decimal 1.234 just because it lacks a comma.
    """
    from rheojax.io.readers.csv_reader import _to_float

    result = _to_float(np.array(["1.234.567,89", "1.234", "42", "5,5"], dtype=object))
    np.testing.assert_allclose(result, [1234567.89, 1234.0, 42.0, 5.5])


def test_load_csv_auto_detected_units_normalized_to_si(tmp_path: Path):
    """load_csv must normalize auto-detected header units to SI, matching
    the anton_paar/TRIOS readers (PR #67), not just extract the raw unit
    string and leave the numeric values unconverted."""
    csv_path = tmp_path / "units.csv"
    _write(csv_path, "Frequency (Hz),Storage Modulus (kPa)\n1.0,10.0\n2.0,20.0\n")

    data = load_csv(csv_path, x_col="Frequency (Hz)", y_col="Storage Modulus (kPa)")

    assert data.x_units == "rad/s"
    np.testing.assert_allclose(data.x, [2 * np.pi, 4 * np.pi])
    assert data.y_units == "Pa"
    np.testing.assert_allclose(data.y, [10000.0, 20000.0])


def test_load_csv_percent_strain_normalized_to_fraction(tmp_path: Path):
    """A '%' unit header must be converted to a dimensionless fraction, not
    left as a raw percentage (a 100x silent error if downstream code assumes
    fractional strain)."""
    csv_path = tmp_path / "strain.csv"
    _write(csv_path, "Time (s),Strain (%)\n1.0,5.0\n2.0,10.0\n")

    data = load_csv(csv_path, x_col="Time (s)", y_col="Strain (%)")

    assert data.y_units == "dimensionless"
    np.testing.assert_allclose(data.y, [0.05, 0.10])


def test_load_csv_unparseable_file_raises_value_error(tmp_path: Path):
    """A structurally malformed CSV (unterminated quote) must fail through
    _read_csv_dataframe's generic `except Exception` branch: the first
    strict-encoding read raises pandas.errors.ParserError, the utf-16le
    retry also fails (garbled headers), and the function must give up with
    a ValueError rather than letting the ParserError or the retry's
    unrelated ValueError propagate raw."""
    csv_path = tmp_path / "malformed.csv"
    _write(csv_path, 'time,stress\n1,"5.5\n2,6.0\n')

    with pytest.raises(ValueError, match="Failed to parse CSV file"):
        load_csv(csv_path, x_col="time", y_col="stress")


def test_read_csv_dataframe_corrupted_numeric_column_raises(tmp_path: Path):
    """VIS-CSV-001: a replacement character (U+FFFD) inside a value that
    otherwise looks numeric must raise -- silently keeping corrupted
    numeric data would poison a downstream fit."""
    from rheojax.io.readers.csv_reader import _read_csv_dataframe

    csv_path = tmp_path / "corrupt_numeric.csv"
    csv_path.write_bytes(b"time,stress\n1.0,5\xff5\n2.0,6.0\n")

    with pytest.raises(
        ValueError, match="Encoding corruption detected in numeric column"
    ):
        _read_csv_dataframe(
            csv_path,
            x_col="time",
            y_col="stress",
            y_cols=None,
            column_mapping=None,
            delimiter=None,
            encoding=None,
            header=0,
        )


def test_read_csv_dataframe_corrupted_non_numeric_column_warns_only(tmp_path: Path):
    """VIS-CSV-001: a replacement character inside a non-numeric-looking
    value (e.g. a text label) must not raise -- only numeric columns are
    treated as corruption, since text-mode data is expected to carry all
    kinds of arbitrary characters."""
    from rheojax.io.readers.csv_reader import _read_csv_dataframe

    csv_path = tmp_path / "corrupt_label.csv"
    csv_path.write_bytes(b"time,label\n1.0,ab\xffcd\n2.0,xyz\n")

    df, used_encoding, default_encoding = _read_csv_dataframe(
        csv_path,
        x_col="time",
        y_col="label",
        y_cols=None,
        column_mapping=None,
        delimiter=None,
        encoding=None,
        header=0,
    )
    # Lone 0xFF is "ÿ" under the strict cp1252 fallback, U+FFFD otherwise.
    assert df["label"].iloc[0] in ("ab\ufffdcd", "abÿcd")


def test_read_csv_dataframe_nested_retry_failure_is_wrapped(tmp_path: Path):
    """Regression test for #115.

    A file with BOTH an invalid encoding byte (so the strict-mode read
    raises UnicodeDecodeError, entering the replacement-character retry
    path) AND a structurally malformed row (an unterminated quote, so the
    replace-mode retry raises pandas.errors.ParserError instead of
    succeeding or raising another UnicodeDecodeError) used to escape
    _read_csv_dataframe completely unhandled and unlogged: a sibling
    `except Exception` cannot catch an exception raised inside another
    `except` block of the same `try` statement, so the ParserError
    propagated raw past every handler in the function.

    Note pandas.errors.ParserError subclasses ValueError, so a naive
    ``pytest.raises(ValueError)`` would pass even with the bug present --
    this test asserts the *exact* exception type and message prefix to
    distinguish "our deliberately wrapped ValueError" from "an unrelated
    ValueError subclass that leaked out unwrapped".
    """
    from rheojax.io.readers.csv_reader import _read_csv_dataframe

    csv_path = tmp_path / "corrupt_and_malformed.csv"
    csv_path.write_bytes(b'time,label\n1.0,"ab\xffcd\n2.0,xyz\n')

    with pytest.raises(ValueError, match="Failed to parse CSV file") as exc_info:
        _read_csv_dataframe(
            csv_path,
            x_col="time",
            y_col="label",
            y_cols=None,
            column_mapping=None,
            delimiter=None,
            encoding=None,
            header=0,
        )

    assert type(exc_info.value) is ValueError


def test_load_csv_whitespace_delimiter_uses_python_engine(tmp_path: Path):
    """PR #127 made the C parser engine the default (engine="c") for
    single-char delimiters, falling back to engine="python" only for
    regex delimiters. The r"\\s+" whitespace fallback in _detect_delimiter
    is the only multi-char delimiter this reader ever produces, so this is
    the sole path that exercises the python-engine branch -- previously
    untested (flagged by pr-test-analyzer during PR #127's review).
    """
    from rheojax.io.readers.csv_reader import _detect_delimiter

    txt_path = tmp_path / "whitespace.txt"
    _write(txt_path, "x        y\n1.0      10.0\n2.0      20.0\n3.0      30.0\n")

    # Confirm this file actually exercises the multi-char regex path.
    assert _detect_delimiter(txt_path) == r"\s+"

    data = load_csv(txt_path, x_col="x", y_col="y", delimiter=None)
    np.testing.assert_allclose(data.x, [1.0, 2.0, 3.0], rtol=1e-10)
    np.testing.assert_allclose(data.y, [10.0, 20.0, 30.0], rtol=1e-10)


def test_load_csv_single_char_delimiter_uses_c_engine(tmp_path: Path):
    """Companion to the whitespace-delimiter test above: confirms the
    common single-char-delimiter case still resolves to the fast C engine
    (the actual optimization PR #127 introduced) and parses correctly.
    """
    csv_path = tmp_path / "comma.csv"
    _write(csv_path, "x,y\n1.0,10.0\n2.0,20.0\n3.0,30.0\n")

    data = load_csv(csv_path, x_col="x", y_col="y", delimiter=None)
    np.testing.assert_allclose(data.x, [1.0, 2.0, 3.0], rtol=1e-10)
    np.testing.assert_allclose(data.y, [10.0, 20.0, 30.0], rtol=1e-10)
