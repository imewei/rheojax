"""Probe one (model name, protocol): predict -> NLSQ fit -> tiny NUTS. Prints one JSON line."""

import json
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
name, proto = sys.argv[1], sys.argv[2]
out = {"name": name, "proto": proto, "stage": "start"}
t0 = time.time()
try:
    from rheojax.core.registry import ModelRegistry
    from rheojax.models import _ensure_all_registered

    _ensure_all_registered()
    m0 = ModelRegistry.create(name)
    if proto == "flow_curve":
        x = np.logspace(-2, 2, 15)
    elif proto == "oscillation":
        x = np.logspace(-2, 2, 15)
    else:
        x = np.linspace(0.05, 5.0, 20)
    out["stage"] = "predict"
    y = np.asarray(m0.predict(x, test_mode=proto))
    if not np.all(np.isfinite(y)):
        out["status"] = "predict_nonfinite"
        raise SystemExit
    rng = np.random.default_rng(0)
    y = y * (1.0 + 0.02 * rng.standard_normal(y.shape))
    out["y_shape"] = list(y.shape)
    out["stage"] = "nlsq"
    m = ModelRegistry.create(name)
    m.fit(x, y, test_mode=proto)
    out["nlsq"] = "ok"
    out["stage"] = "bayes"
    res = m.fit_bayesian(
        x,
        y,
        test_mode=proto,
        num_warmup=40,
        num_samples=40,
        num_chains=1,
        seed=0,
    )
    out["status"] = "ok"
    diag = getattr(res, "diagnostics", None) or {}
    out["diag_keys"] = (
        sorted(map(str, diag.keys()))[:6] if hasattr(diag, "keys") else str(type(diag))
    )
except SystemExit:
    pass
except BaseException as e:  # noqa: BLE001
    out["status"] = "error"
    out["err"] = f"{type(e).__name__}: {str(e)[:160]}"
out["secs"] = round(time.time() - t0, 1)
print("JSON " + json.dumps(out))
