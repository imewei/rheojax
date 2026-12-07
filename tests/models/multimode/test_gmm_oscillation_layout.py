"""GeneralizedMaxwell rejects ambiguous oscillation y layouts clearly."""

import numpy as np
import pytest

from rheojax.models import GeneralizedMaxwell


def _data(n=20):
    w = np.geomspace(0.01, 100, n)
    g = 1000j * w / (1 + 1j * w)
    return w, g


@pytest.mark.smoke
class TestOscillationLayouts:
    @pytest.mark.parametrize("n", [20, 40])
    def test_real_magnitude_raises_a_clear_error(self, n):
        w, g = _data(n)
        with pytest.raises(ValueError, match="complex G\\*"):
            GeneralizedMaxwell(n_modes=3).fit(w, np.abs(g), test_mode="oscillation")

    def test_modulus_count_must_match_frequency_count(self):
        w, g = _data(20)
        bad = np.column_stack([g.real, g.imag])[:15]
        with pytest.raises(ValueError):
            GeneralizedMaxwell(n_modes=3).fit(w, bad, test_mode="oscillation")

    @pytest.mark.parametrize("layout", ["complex", "columns", "rows"])
    def test_accepted_layouts_still_fit(self, layout):
        w, g = _data(20)
        y = {
            "complex": g,
            "columns": np.column_stack([g.real, g.imag]),
            "rows": np.vstack([g.real, g.imag]),
        }[layout]
        m = GeneralizedMaxwell(n_modes=3).fit(w, y, test_mode="oscillation")
        assert m.score(w, np.column_stack([g.real, g.imag])) > 0.99
