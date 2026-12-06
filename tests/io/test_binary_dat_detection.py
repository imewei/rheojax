"""Binary/unsupported-data pre-scan must not treat containers as text."""

import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rheojax.io._exceptions import UnsupportedDataError
from rheojax.io.readers import auto_load
from rheojax.io.readers._utils import check_file_for_unsupported_data

_TENSILE = "Time\tE' (Pa)\n1\t2\n"


def test_xlsx_as_dat_never_flagged_across_timestamps(tmp_path: Path):
    """xlsx zip bytes depend on the creation timestamp; none may be rejected."""
    base = datetime.datetime(2026, 1, 1)
    for i in range(200):
        p = tmp_path / f"s{i}.dat"
        with pd.ExcelWriter(p, engine="openpyxl") as w:
            pd.DataFrame({"time": [1, 2], "stress": [3.0, 4.0]}).to_excel(
                w, index=False
            )
            created = base + datetime.timedelta(seconds=i * 7919 + i * i * 104729)
            w.book.properties.created = created
            w.book.properties.modified = created
        check_file_for_unsupported_data(p)
        if i % 20 == 0:
            data = auto_load(p, x_col="time", y_col="stress")
            np.testing.assert_allclose(data.y, [3.0, 4.0])


@pytest.mark.parametrize(
    "payload",
    [
        b"PK\x03\x04" + b"E' E* \x00",  # zip magic
        b"\xd0\xcf\x11\xe0" + b"E' E* \x00",  # OLE magic
        b"\x00\x01\x02 E' E*\n",  # generic binary (NUL, no BOM)
    ],
)
def test_binary_content_skips_text_scan(tmp_path: Path, payload: bytes):
    p = tmp_path / "blob.dat"
    p.write_bytes(payload)
    check_file_for_unsupported_data(p)


def test_text_tensile_dat_still_raises(tmp_path: Path):
    p = tmp_path / "tensile.dat"
    p.write_text(_TENSILE, encoding="utf-8")
    with pytest.raises(UnsupportedDataError):
        check_file_for_unsupported_data(p)


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-le", "utf-16-be"])
def test_utf16_text_is_still_scanned(tmp_path: Path, encoding: str):
    p = tmp_path / "t16.dat"
    data = _TENSILE.encode(encoding)
    if encoding != "utf-16":  # add the BOM that the bare codecs omit
        data = (b"\xff\xfe" if encoding.endswith("le") else b"\xfe\xff") + data
    p.write_bytes(data)
    with pytest.raises(UnsupportedDataError):
        check_file_for_unsupported_data(p)

    ok = tmp_path / "ok16.dat"
    ok.write_text("Time\tG' (Pa)\n1\t2\n", encoding="utf-16")
    check_file_for_unsupported_data(ok)
