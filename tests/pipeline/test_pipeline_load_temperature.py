"""Pipeline.load(temperature=...) stores the measurement temperature."""

from __future__ import annotations

import pytest

from rheojax.pipeline import Pipeline


@pytest.fixture
def csv_path(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text(
        "time,G\n" + "\n".join(f"{t},{10 - t}" for t in (1, 2, 3, 4, 5)) + "\n"
    )
    return p


@pytest.mark.unit
def test_load_temperature_sets_metadata(csv_path):
    p = Pipeline().load(csv_path, x_col="time", y_col="G", temperature=308.15)
    assert p.data.metadata["temperature"] == 308.15


@pytest.mark.unit
@pytest.mark.parametrize("bad", [0.0, -5.0, float("nan")])
def test_load_rejects_nonpositive_temperature(csv_path, bad):
    with pytest.raises(ValueError, match="kelvin"):
        Pipeline().load(csv_path, x_col="time", y_col="G", temperature=bad)
