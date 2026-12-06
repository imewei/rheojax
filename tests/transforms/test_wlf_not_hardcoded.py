"""Mastercurve must never silently shift data with universal WLF constants."""

import numpy as np
import pytest

from rheojax.core.data import RheoData
from rheojax.transforms.mastercurve import Mastercurve

C1_TRUE, C2_TRUE, T_REF = 8.0, 90.0, 300.0
TEMPS = [280.0, 290.0, 300.0, 310.0, 320.0, 340.0]


def _log_aT(T, C1=C1_TRUE, C2=C2_TRUE):
    return -C1 * (T - T_REF) / (C2 + T - T_REF)


@pytest.fixture
def datasets():
    w = np.logspace(-1, 2, 25)
    out = []
    for T in TEMPS:
        x = w * 10 ** _log_aT(T)
        out.append(
            RheoData(
                x=w,
                y=1e5 * x**2 / (1 + x**2),
                domain="frequency",
                metadata={"temperature": T},
                validate=False,
            )
        )
    return out


def test_defaults_are_unset():
    mc = Mastercurve(reference_temp=T_REF)
    assert mc.C1 is None and mc.C2 is None


def test_wlf_without_constants_raises(datasets):
    mc = Mastercurve(reference_temp=T_REF)
    with pytest.raises(ValueError, match="C1 and C2"):
        mc.transform(datasets)
    with pytest.raises(ValueError, match="C1 and C2"):
        mc.transform(datasets[0])
    with pytest.raises(ValueError, match="C1/C2"):
        mc.get_wlf_parameters()


def test_one_constant_missing_raises(datasets):
    with pytest.raises(ValueError, match="C1 and C2"):
        Mastercurve(reference_temp=T_REF, C1=8.0).get_shift_factor(310.0)


def test_optimize_recovers_known_constants_from_literature_start(datasets):
    mc = Mastercurve(reference_temp=T_REF)
    C1, C2 = mc.optimize_wlf_parameters(datasets)  # starts at 17.44 / 51.6
    assert C1 == pytest.approx(C1_TRUE, rel=0.02)
    assert C2 == pytest.approx(C2_TRUE, rel=0.02)
    _, shifts = mc.transform(datasets)
    for T, a_T in shifts.items():
        assert np.log10(a_T) == pytest.approx(_log_aT(T), abs=0.02)


def test_explicit_constants_still_applied(datasets):
    mc = Mastercurve(reference_temp=T_REF, C1=C1_TRUE, C2=C2_TRUE)
    _, shifts = mc.transform(datasets)
    for T, a_T in shifts.items():
        assert np.log10(a_T) == pytest.approx(_log_aT(T), abs=1e-12)


def _curves(temps, ys):
    x = np.geomspace(1, 10, 8)
    return [
        RheoData(
            x=x,
            y=y(x),
            domain="frequency",
            metadata={"temperature": T},
            validate=False,
        )
        for T, y in zip(temps, ys, strict=True)
    ]


def test_review_repro_two_curves_300_340_raises():
    # Seed (17.44, 51.6) shifts the 340 K curve completely out of range; this
    # used to return the seed labelled "fitted".
    data = _curves([300.0, 340.0], [lambda x: x, lambda x: 2 * x])
    mc = Mastercurve(reference_temp=300.0)
    with pytest.raises(ValueError, match="not identifiable"):
        mc.optimize_wlf_parameters(data)
    assert mc.C1 is None and mc.C2 is None


def test_optimize_rejects_non_identifiable_two_temperature_fit():
    # T_ref and one other temperature identify only C1/(C2+dT), not (C1, C2).
    data = _curves([300.0, 310.0], [lambda x: x, lambda x: 2 * x])
    mc = Mastercurve(reference_temp=300.0)
    with pytest.raises(ValueError, match="not identifiable"):
        mc.optimize_wlf_parameters(data)


def test_optimize_rejects_duplicate_temperatures():
    data = _curves([310.0, 310.0, 310.0], [lambda x: x] * 3)
    with pytest.raises(ValueError, match="not identifiable"):
        Mastercurve(reference_temp=300.0).optimize_wlf_parameters(data)


def test_three_distinct_temperatures_is_enough(datasets):
    sub = [d for d in datasets if d.metadata["temperature"] in (280.0, 300.0, 340.0)]
    C1, C2 = Mastercurve(reference_temp=T_REF).optimize_wlf_parameters(sub)
    assert C1 == pytest.approx(C1_TRUE, rel=0.05)
    assert C2 == pytest.approx(C2_TRUE, rel=0.05)


def test_optimizer_failure_is_raised_not_published(datasets, monkeypatch):
    # Infinite objective everywhere (no overlap for any constants): must raise
    # and leave the constants unset instead of returning the literature seed.
    mc = Mastercurve(reference_temp=T_REF)
    monkeypatch.setattr(
        Mastercurve, "compute_overlap_error", lambda self, d, strict=False: np.inf
    )
    with pytest.raises(ValueError, match="could not be fitted"):
        mc.optimize_wlf_parameters(datasets)
    assert mc.C1 is None and mc.C2 is None
