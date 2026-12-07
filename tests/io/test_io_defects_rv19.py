"""Regression tests for the round-19 reader findings (IO-1, IO-2, GUI-4)."""

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from rheojax.io._exceptions import RheoJaxValidationWarning
from rheojax.io.readers.auto import _detect_modulus_pair, auto_load
from rheojax.io.readers.csv_reader import _to_float, load_csv
from rheojax.io.readers.excel_reader import load_excel
from rheojax.io.readers.trios.json import load_trios_json

# ---------------------------------------------------------------- IO-1


def _load_column(tmp_path, fmt, cells, **kwargs):
    df = pd.DataFrame({"time": range(1, len(cells) + 1), "stress": cells})
    path = tmp_path / f"col.{fmt}"
    if fmt == "csv":
        df.to_csv(path, index=False, sep=";")
        return load_csv(path, x_col="time", y_col="stress", delimiter=";", **kwargs)
    df.to_excel(path, index=False)
    return load_excel(path, x_col="time", y_col="stress", **kwargs)


@pytest.mark.parametrize("fmt", ["csv", "xlsx"])
@pytest.mark.parametrize(
    "kwargs, cells, expected, bad",
    [
        # no unreadable filler token: pandas must not strip the mark on its own
        ({"thousands": ","}, ["1,234", "0,5", "1.2"], [1234.0, 1.2], "0,5"),
        ({"thousands": "."}, ["1.234", "0.5", "1,2"], [1234.0, 1.2], "0.5"),
        ({"decimal": ","}, ["1.250", "2.500", "0.5"], [1250.0, 2500.0], "0.5"),
        ({"decimal": "."}, ["1,250", "2.5", "5,5"], [1250.0, 2.5], "5,5"),
    ],
)
def test_declared_mark_is_only_removed_from_real_grouping(
    tmp_path, fmt, kwargs, cells, expected, bad
):
    with pytest.warns(RheoJaxValidationWarning, match=f"'{bad}'"):
        data = _load_column(tmp_path, fmt, cells, **kwargs)
    np.testing.assert_allclose(data.y, expected)


@pytest.mark.parametrize("fmt", ["csv", "xlsx"])
def test_decimal_alone_reads_grouped_values(tmp_path, fmt):
    cells = ["1,50", "1.250,25", "10,75"]
    data = _load_column(tmp_path, fmt, cells, decimal=",")
    np.testing.assert_allclose(data.y, [1.5, 1250.25, 10.75])


@pytest.mark.parametrize("fmt", ["csv", "xlsx"])
def test_consistent_european_column_is_read_with_warning(tmp_path, fmt):
    with pytest.warns(RheoJaxValidationWarning, match="1.250.*thousands-grouped"):
        data = _load_column(tmp_path, fmt, ["12,25", "1.250", "9,75"])
    np.testing.assert_allclose(data.y, [12.25, 1250.0, 9.75])


def test_dot_decimal_beside_comma_decimal_still_raises():
    with pytest.raises(ValueError, match="mixes number formats"):
        _to_float(np.array(["12,25", "1.250", "0.5"], dtype=object))


def test_same_decimal_and_thousands_mark_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="different"):
        _load_column(tmp_path, "csv", ["1,234"], decimal=",", thousands=",")


# ---------------------------------------------------------------- IO-2

_FREQ = ("Angular frequency", "Storage modulus", "Loss modulus")


def _dataset(rows, columns=_FREQ, props=None):
    return {
        "Properties": props or {},
        "Data": {
            "columns": [
                {"name": c, "unit": u}
                for c, u in zip(columns, ("rad/s", "Pa", "Pa"), strict=False)
            ],
            "values": rows,
        },
    }


_GOOD = [[1.0, 100.0, 50.0], [2.0, 150.0, 75.0], [3.0, 200.0, 100.0]]
_NULL = [[1.0, None, None], [2.0, None, None]]


def _write(tmp_path, *results):
    path = tmp_path / "multi.json"
    path.write_text(json.dumps({"Experiment": {"Results": list(results)}}))
    return path


def test_file_properties_cannot_overwrite_identity(tmp_path):
    result = {
        "Properties": {"Index": 42},
        "DataSet": [_dataset(_GOOD), _dataset(_GOOD, props={"Index": 99})],
    }
    data = load_trios_json(_write(tmp_path, result), validate_json_schema=False)
    assert [d.metadata["dataset_index"] for d in data] == [0, 1]
    assert [d.metadata["result_index"] for d in data] == [0, 0]


@pytest.mark.parametrize("order", [1, -1])
def test_empty_sibling_datasets_do_not_block_the_file(tmp_path, order):
    sets = [_dataset(_GOOD), _dataset(_NULL), _dataset(_NULL)][::order]
    path = _write(tmp_path, {"DataSet": sets})
    with pytest.warns(RheoJaxValidationWarning, match="no valid data"):
        data = load_trios_json(path, validate_json_schema=False)
    np.testing.assert_allclose(data.x, [1.0, 2.0, 3.0])


def test_mostly_empty_results_are_still_refused(tmp_path):
    path = _write(
        tmp_path,
        *({"DataSet": [_dataset(rows)]} for rows in (_GOOD, _NULL, _NULL)),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="refusing to return"):
            load_trios_json(path, result_index=-1, validate_json_schema=False)


def test_explicit_y_col_policy_does_not_depend_on_grouping(tmp_path):
    other = _dataset([[1.0, 0.5]], columns=("Angular frequency", "Tan delta"))
    path = _write(
        tmp_path,
        {"DataSet": [_dataset(_GOOD), _dataset(_GOOD)]},
        {"DataSet": [other]},
    )
    kwargs = {"result_index": -1, "validate_json_schema": False}
    with pytest.warns(UserWarning, match="Tan delta"):
        data = load_trios_json(path, y_col="Storage modulus", **kwargs)
    assert len(data) == 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="not found"):
            load_trios_json(path, y_col="nope", **kwargs)


# ---------------------------------------------------------------- GUI-4


def _pair(columns):
    return _detect_modulus_pair(columns, [c.lower() for c in columns])


@pytest.mark.parametrize(
    "ratio",
    [
        "G''/G'",
        "G'' / G' (-)",
        "G″/G′",
        "E''/E'",
        "G_loss/G_stor",
        "G''/|G*|",
        "Loss modulus/Storage modulus",
    ],
)
def test_quotient_header_is_never_the_loss_modulus(ratio):
    storage = "Storage modulus" if "modulus" in ratio else f"{ratio[0]}'"
    if "_" in ratio:
        storage = "G_stor"
    assert _pair([storage, ratio]) is None


@pytest.mark.parametrize(
    "pair",
    [
        ["G' / Pa", "G'' / Pa"],
        ["G'/GPa", "G''/GPa"],
        ["G' (N/m^2)", "G'' (N/m^2)"],
        ["G'/G0", "G''/G0"],
    ],
)
def test_unit_slash_headers_are_still_paired(pair):
    assert _pair(pair) == pair


@pytest.mark.parametrize(
    "header, row, expected",
    [
        # the ratio used to override the real G'' that precedes it
        ("G' (Pa),G'' (Pa),G''/G'", "100,40,0.4", 100 + 40j),
        # no real G'': the user must map columns, nothing is guessed
        ("G' (Pa),G''/G'", "100,0.4", None),
    ],
)
def test_auto_load_does_not_import_a_quotient(tmp_path, header, row, expected):
    path = tmp_path / "ratio.csv"
    path.write_text(f"Angular frequency (rad/s),{header}\n1,{row}\n2,{row}\n3,{row}\n")
    if expected is None:
        with pytest.raises(ValueError, match="auto-detect"):
            auto_load(path)
    else:
        np.testing.assert_allclose(auto_load(path).y, expected)
