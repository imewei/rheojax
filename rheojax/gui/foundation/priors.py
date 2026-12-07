"""Prior format conversion utilities.

Converts between PriorsEditor's ``{"distribution", "params"}`` format and the
``{"type", ...}`` format expected by ``prior_dict_to_dist``.
"""

from __future__ import annotations

import math


def adapt_prior(editor_dict: dict) -> dict:
    """Convert one PriorsEditor entry to the ``prior_dict_to_dist`` format.

    Parameters
    ----------
    editor_dict:
        A single entry from ``PriorsEditor.get_all_priors()``, e.g.
        ``{"distribution": "lognormal", "params": {"loc": 0.0, "scale": 1.0}}``.

    Returns
    -------
    dict
        ``{"type": <name>, **params}`` as consumed by ``prior_dict_to_dist``.

    Notes
    -----
    PriorsEditor stores ``scale`` for the Exponential distribution, but NumPyro's
    ``Exponential`` uses ``rate = 1/scale``.  This conversion is applied here.
    """
    dist_name = editor_dict["distribution"].lower()
    params = dict(editor_dict.get("params", {}))
    t = dist_name
    # PriorsEditor stores scale for exponential, but NumPyro Exponential uses rate
    if dist_name == "exponential" and "scale" in params:
        scale = params.pop("scale")
        params["rate"] = 1.0 / scale if scale != 0.0 else 1.0
    return {"type": t, **params}


def numpyro_priors_for_editor(priors: dict[str, dict]) -> dict[str, dict]:
    """Invert :func:`adapt_prior` for every entry, ready for ``PriorsEditor.load_numpyro_priors``.

    The editor keeps ``scale`` for the Exponential family while the sampler
    (and the project file) use ``rate = 1 / scale``; loading ``rate`` unchanged
    leaves the editor on its default scale. All other families use the same
    parameter names on both sides and pass through unchanged.
    """
    out: dict[str, dict] = {}
    for name, spec in priors.items():
        spec = dict(spec)
        if str(spec.get("type", "")).lower() == "exponential" and "rate" in spec:
            rate = float(spec.pop("rate"))
            spec["scale"] = 1.0 / rate if rate > 0.0 else 1.0
        out[name] = spec
    return out


def map_centered_priors(map_estimate: dict[str, float]) -> dict[str, dict]:
    """Build LogNormal priors centered on MAP values plus a HalfNormal sigma prior.

    Parameters
    ----------
    map_estimate:
        ``{param_name: map_value}`` from a MAP optimisation run.

    Returns
    -------
    dict
        ``{param_name: {"type": "lognormal", "loc": log(val), "scale": 1.0}, ...,
        "sigma": {"type": "halfnormal", "scale": 1.0}}`` for non-negative MAP
        values. A strictly negative MAP value instead gets
        ``{"type": "normal", "loc": val, "scale": max(|val|, 1.0)}``, since
        LogNormal's support is ``(0, inf)`` and cannot represent a negative
        value at all -- not even with the "wrong" ``loc``.

    Notes
    -----
    ``loc = log(val)`` so the LogNormal median equals the MAP value.
    ``scale = 1.0`` is a broad default; callers may tighten it.
    Zero or None values fall back to ``loc = 0.0``.
    """
    priors: dict[str, dict] = {}
    for name, val in map_estimate.items():
        if val not in (0.0, None) and val < 0:
            priors[name] = {"type": "normal", "loc": val, "scale": max(abs(val), 1.0)}
        else:
            loc = math.log(val) if val not in (0.0, None) else 0.0
            priors[name] = {"type": "lognormal", "loc": loc, "scale": 1.0}
    priors["sigma"] = {"type": "halfnormal", "scale": 1.0}
    return priors


def _same_prior(a: dict, b: dict) -> bool:
    """Equal family and parameters, to the editor's 6-decimal spinbox step."""
    if a.keys() != b.keys() or str(a.get("type")) != str(b.get("type")):
        return False
    return all(
        math.isclose(float(a[k]), float(b[k]), rel_tol=1e-9, abs_tol=1e-6)
        for k in a
        if k != "type"
    )


def drop_unedited_model_priors(
    priors: dict[str, dict],
    suggested: dict[str, dict],
    model_key: str | None,
    model_config: dict | None = None,
) -> dict[str, dict]:
    """Remove suggestion rows the model's own prior should replace.

    A row still equal to the displayed MAP suggestion is not a user setting.
    When the model supplies a prior for that parameter through
    ``bayesian_prior_factory`` (and its data-dependent bounds through
    ``bayesian_parameter_bounds``), sending the row as ``Parameter.prior``
    would override both. Edited rows, and rows for parameters the model does
    not cover, are kept.
    """
    if not model_key:
        return priors
    from rheojax.core.registry import ModelRegistry

    try:
        model = ModelRegistry.create(model_key, **(model_config or {}))
    except Exception:  # noqa: BLE001 -- unknown or unbuildable model: keep all
        return priors
    factory = getattr(model, "bayesian_prior_factory", None)
    if not callable(factory):
        return priors
    out: dict[str, dict] = {}
    for name, spec in priors.items():
        param = model.parameters.get(name)
        if (
            param is not None
            and param.bounds is not None
            and name in suggested
            and _same_prior(spec, suggested[name])
        ):
            lo, hi = param.bounds
            lo = -math.inf if lo is None else float(lo)
            hi = math.inf if hi is None else float(hi)
            if factory(name, lo, hi) is not None:
                continue
        out[name] = spec
    return out
