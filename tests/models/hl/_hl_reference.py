"""Deterministic HL kernel outputs used as a numerical-equivalence reference.

Run ``python -m tests.models.hl._hl_reference`` only to (re)generate
``data/hl_reference.json`` (JSON: *.npz is gitignored); regenerate solely for an intentional numerics change.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np

from rheojax.core.jax_config import safe_import_jax
from rheojax.utils import hl_kernels as hk

jax, jnp = safe_import_jax()

REF_PATH = pathlib.Path(__file__).parent / "data" / "hl_reference.json"
NB = 101
SM = 10.0

# Mixed step counts exercise the per-bucket grouping + order restoration.
MIXED_SCHEDULE = [(0.005, 500), (0.01, 1000), (0.005, 500), (0.02, 1000), (0.01, 1000)]
GDOTS = [0.05, 0.2, 1.0, 3.0, 8.0]


def compute_outputs(hk=hk) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    g = jnp.asarray(GDOTS)
    out["flow_mixed"] = np.asarray(
        hk.run_flow_curve(
            g, 0.3, 1.0, 2.0, 0.005, SM, NB, per_rate_schedule=MIXED_SCHEDULE
        )
    )
    uni = [(0.01, 800)] * len(GDOTS)
    out["flow_uniform"] = np.asarray(
        hk.run_flow_curve(g, 0.45, 0.7, 1.5, 0.005, SM, NB, per_rate_schedule=uni)
    )
    out["flow_vmap"] = np.asarray(
        hk.run_flow_curve(g, 0.3, 1.0, 2.0, 0.01, SM, NB, steps=400)
    )
    t = jnp.linspace(0.1, 3.0, 12)
    out["startup"] = np.asarray(hk.run_startup(t, 1.0, 0.3, 0.37, 2.0, 0.01, SM, NB))
    out["creep"] = np.asarray(hk.run_creep(t, 1.0, 0.3, 0.37, 2.0, 1.0, 0.01, SM, NB))
    # modulus=1.0: the normalized (sigma/G0) units the model's relaxation path
    # uses; the kernel default modulus is sigma_c.
    out["relaxation"] = np.asarray(
        hk.run_relaxation(t, 0.1, 0.3, 0.37, 0.1, 0.01, 5.0, NB, modulus=1.0)
    )
    out["laos"] = np.asarray(hk.run_laos(t, 0.5, 2.0, 0.3, 0.37, 2.0, 0.01, SM, NB))
    out["saos"] = np.asarray(
        hk.run_saos(jnp.asarray([1.0, 5.0]), 0.3, 0.37, 2.0, 0.01, 2, SM, NB)
    )
    return out


if __name__ == "__main__":
    import importlib.util
    import sys

    # Optional argv[1]: path to a pre-change copy of hl_kernels.py to snapshot.
    mod = hk
    if len(sys.argv) > 1:
        spec = importlib.util.spec_from_file_location("hl_snapshot", sys.argv[1])
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    REF_PATH.parent.mkdir(exist_ok=True)
    REF_PATH.write_text(
        json.dumps({k: v.tolist() for k, v in compute_outputs(mod).items()}, indent=0)
    )
    print("wrote", REF_PATH)
