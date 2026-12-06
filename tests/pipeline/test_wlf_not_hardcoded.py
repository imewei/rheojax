"""MastercurvePipeline must never apply literature WLF constants silently.

Oracle: synthetic Maxwell TTS data generated with known C1, C2, T_ref that
differ from the textbook 17.44 / 51.6 K.
"""

import numpy as np
import pytest

from rheojax.core.data import RheoData
from rheojax.pipeline.workflows import MastercurvePipeline

C1_TRUE, C2_TRUE, T_REF = 8.0, 90.0, 300.0
TEMPS = [280.0, 290.0, 300.0, 310.0, 320.0, 340.0]


def _log_aT(T, C1=C1_TRUE, C2=C2_TRUE):
    return -C1 * (T - T_REF) / (C2 + T - T_REF)


def _pipeline_data(pipeline):
    w = np.logspace(-1, 2, 25)
    datasets = [
        RheoData(
            x=w,
            y=1e5 * (w * 10 ** _log_aT(T)) ** 2 / (1 + (w * 10 ** _log_aT(T)) ** 2),
            domain="frequency",
            validate=False,
        )
        for T in TEMPS
    ]
    pipeline.data = pipeline._merge_datasets(datasets, TEMPS)
    return pipeline


def test_constants_fitted_from_data_not_literature():
    p = _pipeline_data(MastercurvePipeline(reference_temp=T_REF))
    p._apply_mastercurve_shift()

    assert p.wlf_parameters["source"] == "fitted"
    assert p.wlf_parameters["C1"] == pytest.approx(C1_TRUE, rel=0.02)
    assert p.wlf_parameters["C2"] == pytest.approx(C2_TRUE, rel=0.02)
    for T, a_T in p.shift_factors.items():
        assert np.log10(a_T) == pytest.approx(_log_aT(T), abs=0.02)
        # and clearly not the 17.44/51.6 result
        if T != T_REF:
            assert abs(np.log10(a_T) - _log_aT(T, 17.44, 51.6)) > 0.5


def test_user_supplied_constants_are_used_verbatim():
    p = _pipeline_data(
        MastercurvePipeline(reference_temp=T_REF, C1=C1_TRUE, C2=C2_TRUE)
    )
    p._apply_mastercurve_shift()
    assert p.wlf_parameters["source"] == "user"
    for T, a_T in p.shift_factors.items():
        assert np.log10(a_T) == pytest.approx(_log_aT(T), abs=1e-12)


def test_single_constant_rejected():
    with pytest.raises(ValueError, match="both C1 and C2"):
        MastercurvePipeline(C1=8.0)


def test_single_temperature_cannot_fit_and_raises():
    p = MastercurvePipeline(reference_temp=T_REF)
    w = np.logspace(-1, 2, 10)
    p.data = p._merge_datasets(
        [RheoData(x=w, y=w, domain="frequency", validate=False)], [310.0]
    )
    with pytest.raises(ValueError, match="not identifiable"):
        p._apply_mastercurve_shift()


def _two_curve_pipeline(temps):
    p = MastercurvePipeline(reference_temp=300.0)
    x = np.geomspace(1, 10, 8)
    p.data = p._merge_datasets(
        [
            RheoData(x=x, y=k * x, domain="frequency", validate=False)
            for k in (1.0, 2.0)
        ],
        temps,
    )
    return p


def test_failed_fit_is_not_reported_as_fitted_seed():
    # Review repro: two curves at 300 and 340 K, no overlap at the seed.
    with pytest.raises(ValueError, match="not identifiable|could not be fitted"):
        _two_curve_pipeline([300.0, 340.0])._apply_mastercurve_shift()


def test_reference_plus_one_temperature_is_not_identifiable():
    with pytest.raises(ValueError, match="not identifiable"):
        _two_curve_pipeline([300.0, 310.0])._apply_mastercurve_shift()


def _pipeline_from(xs, ys, temps):
    p = MastercurvePipeline(reference_temp=T_REF)
    p.data = p._merge_datasets(
        [
            RheoData(x=x, y=y, domain="frequency", validate=False)
            for x, y in zip(xs, ys, strict=True)
        ],
        temps,
    )
    return p


def test_flat_data_is_rejected_as_uninformative():
    x = np.geomspace(1.0, 10.0, 16)
    p = _pipeline_from([x] * 3, [np.full_like(x, 100.0)] * 3, [280.0, 300.0, 340.0])
    with pytest.raises(ValueError, match="not identifiable"):
        p._apply_mastercurve_shift()


def test_connected_non_adjacent_overlap_is_fitted():
    # Reduced windows [1,3], [5,7], [1,7]: 290/300 never overlap each other.
    temps = [290.0, 300.0, 310.0]
    ws = [np.geomspace(lo, hi, 40) for lo, hi in ((1, 3), (5, 7), (1, 7))]
    xs = [w / 10 ** _log_aT(T) for w, T in zip(ws, temps, strict=True)]
    p = _pipeline_from(xs, [w / (1 + w) for w in ws], temps)
    p._apply_mastercurve_shift()
    assert p.wlf_parameters["source"] == "fitted"
    for T in temps:
        assert np.log10(p.shift_factors[T]) == pytest.approx(_log_aT(T), abs=0.01)
