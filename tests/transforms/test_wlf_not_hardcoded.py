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
    # Three curve temperatures, none of them the reference, suffice.
    sub = [d for d in datasets if d.metadata["temperature"] in (290.0, 310.0, 340.0)]
    C1, C2 = Mastercurve(reference_temp=T_REF).optimize_wlf_parameters(sub)
    assert C1 == pytest.approx(C1_TRUE, rel=0.05)
    assert C2 == pytest.approx(C2_TRUE, rel=0.05)


def test_curve_overlapping_on_the_plateau_only_is_rejected(datasets):
    # At 280 K the 25-point window reduces to w*a_T in [19, 2e4], where
    # 1e5*x^2/(1+x^2) is within 0.3% of its plateau: its shift is unresolved.
    sub = [d for d in datasets if d.metadata["temperature"] in (280.0, 300.0, 340.0)]
    with pytest.raises(ValueError, match="not identifiable"):
        Mastercurve(reference_temp=T_REF).optimize_wlf_parameters(sub)


def test_optimizer_failure_is_raised_not_published(datasets, monkeypatch):
    # Infinite objective everywhere (no overlap for any constants): must raise
    # and leave the constants unset instead of returning the literature seed.
    mc = Mastercurve(reference_temp=T_REF)
    from rheojax.transforms import mastercurve as mc_mod

    monkeypatch.setattr(mc_mod, "_wlf_fit_objective", lambda xs, ys: (1e3, None))
    with pytest.raises(ValueError, match="could not be fitted"):
        mc.optimize_wlf_parameters(datasets)
    assert mc.C1 is None and mc.C2 is None


# --- Review round 2 fixtures (identifiability, seed optimum, connectivity) ---


def _wlf_shift(T):
    return 10 ** _log_aT(T)


def test_flat_curves_are_not_identifiable():
    # Any overlapping shift has zero misfit for flat data: no information on
    # (C1, C2), so a "fit" would be fabricated.
    x = np.geomspace(1.0, 10.0, 16)
    curves = [
        RheoData(
            x=x,
            y=np.full_like(x, 100.0),
            domain="frequency",
            metadata={"temperature": t},
        )
        for t in (280.0, 300.0, 340.0)
    ]
    mc = Mastercurve(reference_temp=300.0)
    with pytest.raises(ValueError, match="not identifiable|uninformative"):
        mc.optimize_wlf_parameters(curves)
    assert mc.C1 is None and mc.C2 is None


def test_noise_only_curves_are_not_identifiable():
    # Flat curves with 1% noise: the optimiser finds *some* minimum, but a
    # 0.05-decade shift changes the misfit by less than the noise level.
    rng = np.random.default_rng(0)
    x = np.geomspace(1.0, 10.0, 16)
    curves = [
        RheoData(
            x=x,
            y=100 + rng.normal(0, 1, x.size),
            domain="frequency",
            metadata={"temperature": t},
        )
        for t in (280.0, 300.0, 340.0)
    ]
    mc = Mastercurve(reference_temp=300.0)
    with pytest.raises(ValueError, match="not identifiable"):
        mc.optimize_wlf_parameters(curves)
    assert mc.C1 is None and mc.C2 is None


def test_noisy_informative_curves_are_fitted(datasets):
    rng = np.random.default_rng(1)
    noisy = [
        RheoData(
            x=d.x,
            y=np.asarray(d.y) * (1 + rng.normal(0, 0.03, len(d.y))),
            domain="frequency",
            metadata=d.metadata,
            validate=False,
        )
        for d in datasets
    ]
    C1, C2 = Mastercurve(reference_temp=T_REF).optimize_wlf_parameters(noisy)
    assert C1 == pytest.approx(C1_TRUE, rel=0.05)
    assert C2 == pytest.approx(C2_TRUE, rel=0.05)


def test_curve_overlapping_only_on_a_plateau_is_not_identifiable():
    # 290 and 300 K overlap on the informative flank; 310 K overlaps 300 K only
    # where 1000*w/(1+w) is flat, so its shift (hence C1, C2) is unresolved.
    curves = []
    for t, (lo, hi) in zip(
        (290.0, 300.0, 310.0), ((0.1, 1e3), (0.1, 1e5), (1e4, 1e6)), strict=True
    ):
        w = np.geomspace(lo, hi, 40)
        curves.append(
            RheoData(
                x=w / _wlf_shift(t),
                y=1000 * w / (1 + w),
                domain="frequency",
                metadata={"temperature": t},
            )
        )
    mc = Mastercurve(reference_temp=T_REF)
    with pytest.raises(ValueError, match="not identifiable"):
        mc.optimize_wlf_parameters(curves, initial_C1=8.0, initial_C2=90.0)
    assert mc.C1 is None and mc.C2 is None


def test_good_optimum_at_initial_guess_is_accepted():
    # The seed is the exact optimum; equality with the seed is not a failure.
    w = np.geomspace(0.1, 1e3, 40)
    y = 1000 * w / (1 + w)
    curves = [
        RheoData(
            x=w / _wlf_shift(t), y=y, domain="frequency", metadata={"temperature": t}
        )
        for t in (290.0, 300.0, 310.0)
    ]
    mc = Mastercurve(reference_temp=T_REF)
    C1, C2 = mc.optimize_wlf_parameters(curves, initial_C1=8.0, initial_C2=90.0)
    assert C1 == pytest.approx(C1_TRUE, rel=0.02)
    assert C2 == pytest.approx(C2_TRUE, rel=0.02)


def _interval_curves():
    # Reduced-frequency windows [1,3], [5,7], [1,7]: the first two never
    # overlap each other, but each overlaps the third (connected overlap graph).
    out = []
    for t, (lo, hi) in zip(
        (290.0, 300.0, 310.0), ((1.0, 3.0), (5.0, 7.0), (1.0, 7.0)), strict=True
    ):
        w = np.geomspace(lo, hi, 40)
        out.append(
            RheoData(
                x=w / _wlf_shift(t),
                y=w / (1 + w),
                domain="frequency",
                metadata={"temperature": t},
            )
        )
    return out


def test_connected_but_non_adjacent_overlap_is_finite_at_true_constants():
    curves = _interval_curves()
    mc = Mastercurve(reference_temp=T_REF, C1=C1_TRUE, C2=C2_TRUE)
    assert mc.compute_overlap_error(curves) < 1e-3
    assert mc.compute_overlap_error(curves, strict=True) < 1e-3


def test_connected_but_non_adjacent_overlap_is_fitted():
    mc = Mastercurve(reference_temp=T_REF)
    C1, C2 = mc.optimize_wlf_parameters(
        _interval_curves()  # literature start (17.44, 51.6)
    )
    for T in (290.0, 310.0):
        assert _log_aT(T, C1, C2) == pytest.approx(_log_aT(T), abs=0.01)


def test_disconnected_overlap_graph_is_infinite_in_strict_mode():
    # Two curves overlap each other, the third overlaps neither.
    x = np.geomspace(1.0, 10.0, 10)
    curves = [
        RheoData(x=x * s, y=x, domain="frequency", metadata={"temperature": t})
        for t, s in ((290.0, 1.0), (300.0, 1.0), (310.0, 1e6))
    ]
    mc = Mastercurve(reference_temp=T_REF, method="manual")
    mc.set_manual_shifts({290.0: 1.0, 300.0: 1.0, 310.0: 1.0})
    assert np.isfinite(mc.compute_overlap_error(curves))
    assert mc.compute_overlap_error(curves, strict=True) == np.inf


@pytest.mark.parametrize("kwargs", [{"method": "manual"}, {"method": "arrhenius"}])
def test_optimize_rejects_non_wlf_instance(datasets, kwargs):
    # Changing C1/C2 cannot change a manual/Arrhenius alignment, so any
    # "fitted" pair would be the starting guess.
    mc = Mastercurve(reference_temp=T_REF, **kwargs)
    with pytest.raises(ValueError, match="method='wlf'"):
        mc.optimize_wlf_parameters(datasets)
    assert mc.C1 is None and mc.C2 is None


def test_narrow_band_informative_data_is_fitted():
    """Probe size adapts to the overlap width (0.033 decade here, probe was 0.1)."""
    temps = [290.0, 300.0, 310.0]
    w = np.geomspace(1.0, 1.08, 100)
    curves = []
    for T in temps:
        x = w / 10 ** _log_aT(T)
        curves.append(
            RheoData(
                x=x,
                y=0.1 + 1 / (1 + np.exp(-250 * (w - 1.04))),
                domain="frequency",
                metadata={"temperature": T},
                validate=False,
            )
        )
    mc = Mastercurve(reference_temp=T_REF)
    C1, C2 = mc.optimize_wlf_parameters(curves, initial_C1=8.01, initial_C2=90.01)
    assert C1 == pytest.approx(C1_TRUE, rel=0.05)
    assert C2 == pytest.approx(C2_TRUE, rel=0.05)


def test_non_strict_overlap_error_accepts_sparse_exact_overlap():
    curves = [
        RheoData(
            x=np.array([1.0, 2.0]),
            y=np.array([1.0, 2.0]),
            domain="frequency",
            metadata={"temperature": T},
            validate=False,
        )
        for T in (300.0, 310.0)
    ]
    mc = Mastercurve(reference_temp=300.0, C1=0.0, C2=90.0)
    assert mc.compute_overlap_error(curves) == 0.0
    assert mc.compute_overlap_error(curves, strict=True) == float("inf")
