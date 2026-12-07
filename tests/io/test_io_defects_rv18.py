"""Reader data-loss defects: IO-1 (locale), IO-2 (TRIOS JSON), GUI-4 (tan delta)."""

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from rheojax.core.data import RheoData
from rheojax.io import auto_load, load_csv, load_excel
from rheojax.io._exceptions import RheoJaxValidationWarning
from rheojax.io.readers.auto import _detect_modulus_pair
from rheojax.io.readers.csv_reader import _to_float
from rheojax.io.readers.trios import load_trios

# ---------------------------------------------------------------- IO-1

_PLAIN = [24.0 * k + 0.125 for k in range(1, 30)]  # all below 1000
_LATE = {"eu": ["1.300,375", "1.400,625"], "us": ["1,300.375", "1,400.625"]}


def _column(locale):
    plain = [f"{v:.3f}" for v in _PLAIN]
    if locale == "eu":
        plain = [s.replace(".", ",") for s in plain]
    return plain + _LATE[locale]


@pytest.mark.parametrize("locale", ["eu", "us"])
@pytest.mark.parametrize("fmt", ["csv", "xlsx"])
def test_late_grouped_values_are_kept(tmp_path, locale, fmt):
    y = _column(locale)
    df = pd.DataFrame({"time": [str(i + 1) for i in range(len(y))], "stress": y})
    path = tmp_path / f"late.{fmt}"
    if fmt == "csv":
        df.to_csv(path, index=False, sep=";")
        data = load_csv(path, x_col="time", y_col="stress", delimiter=";")
    else:
        df.to_excel(path, index=False)
        data = load_excel(path, x_col="time", y_col="stress")
    np.testing.assert_allclose(data.y, [*_PLAIN, 1300.375, 1400.625])


def test_numeric_excel_cells_are_not_reinterpreted():
    arr = np.array([720.125, 5.5, "1.300,375"], dtype=object)
    np.testing.assert_allclose(_to_float(arr), [720.125, 5.5, 1300.375])


@pytest.mark.parametrize(
    "tokens",
    [
        ["1,300.5", "1.300,5"],  # comma is grouping and decimal
        ["1,300.5", "0,5"],  # US mode used to read 0,5 as 5
        ["1.300,5", "5.5", "1.234"],
        ["1.234", "1,005"],  # neither value fixes the decimal mark
    ],
)
def test_mixed_locale_column_raises(tokens):
    for column in (tokens, tokens[::-1]):
        with pytest.raises(ValueError, match="mixes number formats"):
            _to_float(np.array(column, dtype=object))


@pytest.mark.parametrize(
    "tokens, expected",
    [
        (["5.5", "5,5"], [5.5, 5.5]),
        (["0,500", "1,234"], [0.5, 1.234]),
        (["1,234,567", "1,234"], [1234567.0, 1234.0]),
        (["1.234.567", "1.234"], [1234567.0, 1234.0]),
        (["-1.300,5e1", "7"], [-13005.0, 7.0]),
        (["0.125", "1,300.5"], [0.125, 1300.5]),
        # US log-spaced axis: the dot decimal fixes the comma as grouping
        (["0.1", "100", "1,000", "10,000"], [0.1, 100.0, 1000.0, 10000.0]),
        (["5.5", "1,005"], [5.5, 1005.0]),
        # the EU mirror: a comma decimal fixes the dot as grouping
        (["1,5", "1.234"], [1.5, 1234.0]),
    ],
)
def test_unambiguous_columns_are_order_independent(tokens, expected):
    arr = np.array(tokens, dtype=object)
    np.testing.assert_allclose(_to_float(arr), expected)
    np.testing.assert_allclose(_to_float(arr[::-1]), expected[::-1])


def test_unparsable_tokens_are_named():
    arr = np.array(["1.5", "12 Pa", None, "", np.nan, "1,23,4"], dtype=object)
    with pytest.warns(RheoJaxValidationWarning, match=r"'G'.*2 .*12 Pa.*1,23,4"):
        out = _to_float(arr, name="G")
    assert np.isnan(out[1:]).all() and out[0] == 1.5


@pytest.mark.parametrize("loader", [load_csv, auto_load])
def test_explicit_locale_is_honoured(tmp_path, loader):
    path = tmp_path / "explicit.csv"
    path.write_text('time;stress\n1;"1,005"\n2;"804,5"\n3;bad\n4;"2,000"\n')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        data = loader(path, x_col="time", y_col="stress", thousands=",")
    # "804,5" is not thousands grouping, so it is reported rather than read as 8045
    np.testing.assert_allclose(data.y, [1005.0, 2000.0])
    assert any("bad" in str(w.message) and "804,5" in str(w.message) for w in caught)


# ---------------------------------------------------------------- IO-2


def _dataset(n, unit, name, columns=("Time", "Relaxation modulus")):
    return {
        "Properties": {"Name": name},
        "Data": {
            "columns": [
                {"name": columns[0], "unit": "s"},
                {"name": columns[1], "unit": unit},
            ],
            "values": [[float(i + 1), 10.0 - i] for i in range(n)],
        },
    }


def _trios_json(tmp_path, *results):
    path = tmp_path / "multi.json"
    path.write_text(
        json.dumps({"Experiment": {"Results": [{"DataSet": list(r)} for r in results]}})
    )
    return path


def _load(path, **kwargs):
    return load_trios(path, validate_schema=False, **kwargs)


def test_every_dataset_is_loaded_with_its_own_units(tmp_path):
    path = _trios_json(
        tmp_path,
        [_dataset(4, "Pa", "a"), _dataset(6, "kPa", "b")],
        [_dataset(3, "Pa", "c")],
    )
    first = _load(path)
    assert isinstance(first, list)
    assert [len(d.x) for d in first] == [4, 6]
    assert first[1].y[0] == pytest.approx(10_000.0)
    assert first[1].metadata["source_units"]["y"] == "kPa"
    assert [d.metadata["dataset_index"] for d in first] == [0, 1]
    assert [d.metadata["dataset_name"] for d in first] == ["a", "b"]

    everything = _load(path, result_index=-1, return_all_segments=True)
    assert [len(d.x) for d in everything] == [4, 6, 3]
    assert [d.metadata["result_index"] for d in everything] == [0, 0, 1]


def test_single_dataset_still_returns_rheodata(tmp_path):
    path = _trios_json(tmp_path, [_dataset(4, "Pa", "a")])
    assert isinstance(_load(path), RheoData)


@pytest.mark.parametrize("order", [1, -1])
def test_y_col_present_in_one_dataset_only(tmp_path, order):
    other = _dataset(5, "Pa", "b", columns=("Time", "Shear stress"))
    path = _trios_json(tmp_path, [_dataset(4, "Pa", "a"), other][::order])
    with pytest.warns(UserWarning, match="Shear stress"):
        data = _load(path, y_col="Relaxation modulus")
    assert len(data.x) == 4
    with pytest.raises(ValueError, match="not found"):
        _load(path, y_col="nope")


# ---------------------------------------------------------------- GUI-4


@pytest.mark.parametrize(
    "storage, ratio",
    [
        ("G'", "G''/G' (tan delta)"),
        ("E'", "E''/E' (tanδ)"),
        ("G_stor", "G_loss_factor"),
        ("E_stor", "E_loss tangent"),
        ("Storage modulus", "tan(delta) = loss modulus/storage modulus"),
    ],
)
def test_tangent_labels_are_not_a_loss_modulus(storage, ratio):
    columns = ["omega", storage, ratio]
    assert _detect_modulus_pair(columns, [c.lower() for c in columns]) is None


def test_real_loss_modulus_wins_over_tangent_column():
    columns = ["omega", "G_stor", "G_loss", "G_loss_factor"]
    pair = _detect_modulus_pair(columns, [c.lower() for c in columns])
    assert pair == ["G_stor", "G_loss"]
