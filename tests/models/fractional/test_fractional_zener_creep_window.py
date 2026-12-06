"""FZLL/FZSL creep J(t) over many decades of t/tau (no tau-anchored window).

The creep paths used to fit a retardation series on a grid anchored at tau
(lambda/tau in [1e-6, 1e6]), so J(t) was wrong outside ~8 decades of t/tau:
FZLL at tau=1e-4 was +13.7% at t=100 s and +130% at t=1000 s. They now invert
J~(s) = 1/(s Q(s)) on a per-t Talbot contour.

Reference values are frozen mpmath (dps=30) de Hoog inversions, independent
of the JAX Talbot code, with Q built exactly as the model builds it:

    mp.mp.dps = 30
    T = mp.mpf(tau) + mp.mpf("1e-12")
    Q_fzll = lambda s: c1 * s**a / (1 + (s * T) ** b) + c2 * s**g
    Q_fzsl = lambda s: Ge + ca * s**a * (s * T) ** (1 - a) / (1 + (s * T) ** (1 - a))
    mp.invertlaplace(lambda s: 1 / (s * Q(s)), t, method="dehoog")

(orders passed as mp.mpf strings, e.g. mp.mpf("0.5")).
"""

from math import gamma as gamma_fn

import numpy as np
import pytest

from rheojax.core.jax_config import safe_import_jax
from rheojax.models import FractionalZenerLiquidLiquid as FZLL
from rheojax.models import FractionalZenerSolidLiquid as FZSL

jax, jnp = safe_import_jax()

# Max relative error vs the frozen oracle; the Talbot inversion reaches ~1e-12.
RTOL = 1e-9

FZLL_DEFAULTS_TAU_1E4 = (500.0, 500.0, 0.5, 0.5, 0.5, 1e-4)
FZLL_DEFAULTS_TAU_1E4_REF = [
    (0.01, 0.00011769704498943903),
    (0.1, 0.00036178022572550289),
    (1.0, 0.0011333650625570855),
    (10.0, 0.0035732437720257826),
    (100.0, 0.011288790260506329),
    (1000.0, 0.035687481877049394),
]

FZLL_MIXED = (1e3, 10.0, 0.7, 0.2, 0.4, 1.0)
FZLL_MIXED_REF = [
    (1e-06, 1.1946656805364541e-6),
    (0.001, 4.4153217817893181e-5),
    (1.0, 0.0021870415768623329),
    (1000.0, 0.15944428106261952),
    (1e8, 129.98366049815819),
]

FZSL_DEFAULTS = (1000.0, 500.0, 0.5, 1.0)
FZSL_DEFAULTS_REF = [
    (1e-09, 7.1362964646112846e-8),
    (1e-07, 7.1344964648110072e-7),
    (0.001, 6.9366889856166713e-5),
    (1.0, 0.00090347473294587539),
    (1e4, 0.00099999985895260544),
    (1e8, 0.00099999999999985895),
]


def _check(pred, params, ref):
    t = np.array([r[0] for r in ref])
    j_ref = np.array([r[1] for r in ref])
    j = np.asarray(pred(jnp.asarray(t), *params))
    np.testing.assert_allclose(j, j_ref, rtol=RTOL, atol=0.0)


@pytest.mark.smoke
def test_fzll_creep_realistic_window_small_tau():
    """Rheometer window 0.01-1000 s with tau=1e-4 (was +130% at 1000 s)."""
    _check(FZLL._predict_creep, FZLL_DEFAULTS_TAU_1E4, FZLL_DEFAULTS_TAU_1E4_REF)


def test_fzll_creep_fourteen_decades():
    _check(FZLL._predict_creep, FZLL_MIXED, FZLL_MIXED_REF)


def test_fzsl_creep_seventeen_decades():
    """FZSL was +70% at t/tau=1e-7 and +1400% at 1e-9."""
    _check(FZSL._predict_creep, FZSL_DEFAULTS, FZSL_DEFAULTS_REF)


def test_public_predict_uses_same_path():
    m = FZLL()
    for k, v in zip(
        ["c1", "c2", "alpha", "beta", "gamma", "tau"],
        FZLL_DEFAULTS_TAU_1E4,
        strict=True,
    ):
        m.parameters.set_value(k, v)
    t = np.array([r[0] for r in FZLL_DEFAULTS_TAU_1E4_REF])
    j = np.asarray(m.predict(t, test_mode="creep"))
    np.testing.assert_allclose(
        j, [r[1] for r in FZLL_DEFAULTS_TAU_1E4_REF], rtol=RTOL, atol=0.0
    )


def test_fzll_power_law_tails():
    """Q(s) ~ c1 tau^-b s^(a-b) + c2 s^g (s->inf), ~ c1 s^a + c2 s^g (s->0).

    With a-b=0.5 > g=0.4 the c1 branch sets the short tail,
    J ~ tau^b t^(a-b)/(c1 G(1+a-b)); with g=0.4 < a=0.7 the c2 springpot
    sets the long tail, J ~ t^g/(c2 G(1+g)).
    """
    c1, c2, a, b, g, tau = FZLL_MIXED
    t_short, t_long = 1e-30, 1e30
    j = np.asarray(FZLL._predict_creep(jnp.array([t_short, t_long]), *FZLL_MIXED))
    m = a - b
    short = (tau + 1e-12) ** b * t_short**m / (c1 * gamma_fn(1 + m))
    long = t_long**g / (c2 * gamma_fn(1 + g))
    assert j[0] == pytest.approx(short, rel=1e-4)
    assert j[1] == pytest.approx(long, rel=1e-4)


def test_fzsl_tails():
    """J ~ t^a/(c_a G(1+a)) as t->0 and J -> 1/Ge as t->inf."""
    Ge, ca, a, _tau = FZSL_DEFAULTS
    j = np.asarray(FZSL._predict_creep(jnp.array([1e-14, 1e14]), *FZSL_DEFAULTS))
    assert j[0] == pytest.approx(1e-14**a / (ca * gamma_fn(1 + a)), rel=1e-5)
    assert j[1] == pytest.approx(1.0 / Ge, rel=1e-10)


def test_laplace_kernel_matches_oscillation():
    """The Q(s) inverted for creep is the model's own G*(w) at s = i w."""
    w = np.logspace(-6, 6, 25)
    c1, c2, a, b, g, tau = FZLL_MIXED
    q = c1 * (1j * w) ** a / (1 + (1j * w * (tau + 1e-12)) ** b) + c2 * (1j * w) ** g
    G = np.asarray(FZLL._predict_oscillation(jnp.asarray(w), *FZLL_MIXED))
    np.testing.assert_allclose(G[:, 0] + 1j * G[:, 1], q, rtol=1e-12)

    Ge, ca, a, tau = FZSL_DEFAULTS
    z = (1j * w * (tau + 1e-12)) ** (1 - a)
    q = Ge + ca * (1j * w) ** a * z / (1 + z)
    G = np.asarray(FZSL._predict_oscillation(jnp.asarray(w), *FZSL_DEFAULTS))
    np.testing.assert_allclose(G[:, 0] + 1j * G[:, 1], q, rtol=1e-12)


def test_t_zero_shape_and_finite_gradients():
    t = jnp.array([[0.0, 1e-3], [1.0, 1e3]])
    for pred, params in (
        (FZLL._predict_creep, FZLL_MIXED),
        (FZSL._predict_creep, FZSL_DEFAULTS),
    ):
        j = pred(t, *params)
        assert j.shape == t.shape
        assert np.all(np.isfinite(np.asarray(j)))
        assert float(j[0, 0]) < 1e-12  # J(0) = 0 for both (no instantaneous spring)
        grads = jax.grad(lambda p, pred=pred: jnp.sum(pred(t, *p)))(
            tuple(jnp.asarray(v) for v in params)
        )
        assert all(np.isfinite(np.asarray(gv)) for gv in grads)
