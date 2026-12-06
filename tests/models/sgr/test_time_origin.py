"""SGR LAOS is closed-form in t: independent of where the sample grid starts.

SGRConventional._laos_stress_response and SGRGeneric.simulate_laos contain no
ODE integration; evolve_x / evolve_lambda take a caller-supplied initial state
at the first sample, so they are translation-invariant by definition and keep
t[0] as their IC time.
"""

import numpy as np

from rheojax.models import SGRConventional

T_FULL = np.linspace(0.0, 20.0, 201)
T_LATE = T_FULL[10:]  # starts at 1.0


def test_conventional_laos_late_grid_matches_origin_grid():
    m = SGRConventional()
    m.parameters.set_value("x", 1.5)
    full = m.predict(T_FULL, test_mode="laos", gamma_0=0.5, omega=2.0)
    late = m.predict(T_LATE, test_mode="laos", gamma_0=0.5, omega=2.0)
    np.testing.assert_allclose(late, np.asarray(full)[10:], rtol=1e-6, atol=1e-12)
    assert abs(late[0]) > 0.0
