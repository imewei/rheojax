"""A replay copy fits the new file's experiment, not the template's last one."""

from __future__ import annotations

import ast
import pathlib

import numpy as np
import pytest

import rheojax.models as models
from rheojax.core.data import RheoData
from rheojax.pipeline.batch import _FIT_PROTOCOL_STATE, _without_protocol

_MISSING = object()

# (model, fit-derived attributes it carries after a fit); a family each
FAMILIES = [
    ("MIKH", ["_oscillation_domain", "_fit_gamma_dot", "_fit_sigma_applied"]),
    ("MLIKH", ["_oscillation_domain", "_fit_sigma_0"]),
    ("DMTLocal", ["_sigma_applied", "_gamma_0", "_omega_laos", "_creep_lam_init"]),
    ("FluidityNonlocal", ["_sigma_applied", "_gamma_0", "_omega_laos", "_sigma_0"]),
    ("FluiditySaramitoLocal", ["_sigma_applied", "_t_wait", "_gamma_0"]),
    ("FIKH", ["_fit_sigma_applied", "_fit_gamma_0", "_fit_n_cycles"]),
    ("HVMLocal", ["_gamma_step_applied", "_gamma_dot_applied", "_sigma_applied"]),
    ("VLBLocal", ["_gamma_0", "_omega_laos", "_sigma_applied"]),
    ("TNTSingleMode", ["_gamma_0", "_omega_laos"]),
    ("SGRConventional", ["_startup_gamma_dot", "_gamma_0"]),
    ("STZConventional", ["_sigma_0", "_sigma_applied"]),
    ("SPPYieldStress", ["_omega"]),
    ("HebraudLequeux", ["_fit_data_metadata"]),
    ("ITTMCTSchematic", ["_last_protocol"]),
    ("GeneralizedMaxwell", ["_startup_gamma_dot", "_laos_omega"]),
]


@pytest.mark.parametrize("name, attrs", FAMILIES, ids=[f[0] for f in FAMILIES])
def test_copy_starts_fit_derived_protocol_state_from_the_constructor(name, attrs):
    fresh = vars(getattr(models, name)())
    model = getattr(models, name)()
    for attr in attrs:
        assert attr in _FIT_PROTOCOL_STATE, attr
        setattr(model, attr, 123.0)  # what the template's last file left behind
    copy_ = _without_protocol(model._fit_check_clone())
    for attr in attrs:
        assert vars(copy_).get(attr, _MISSING) == fresh.get(attr, _MISSING), attr
    assert vars(model)[attrs[0]] == 123.0  # the template itself is untouched


def test_every_fit_assigned_attribute_is_surveyed():
    """Guard for the survey: an attribute a fit body assigns must be either in
    the reset list or known not to describe the experiment."""
    not_protocol = {
        "_test_mode", "fitted_", "_nlsq_result", "_fit_result", "_fitted",
        "_fit_success", "_last_fit_r_squared", "_last_fit_kwargs",
        "_bayesian_result", "_passive_quiet", "X_data", "y_data",
        "_current_callback", "_current_use_log_residuals", "_current_y_data",
        "_nlsq_residual_std", "_yield_type",
    }  # fmt: skip
    root = pathlib.Path(models.__file__).parent
    unsurveyed = {}
    for path in sorted(root.rglob("*.py")):
        for cls in [
            n
            for n in ast.walk(ast.parse(path.read_text()))
            if isinstance(n, ast.ClassDef)
        ]:
            for fn in cls.body:
                if not (
                    isinstance(fn, ast.FunctionDef)
                    and (fn.name == "fit" or fn.name.startswith("_fit"))
                ):
                    continue
                for node in ast.walk(fn):
                    targets = (
                        node.targets
                        if isinstance(node, ast.Assign)
                        else [node.target]
                        if isinstance(node, (ast.AnnAssign, ast.AugAssign))
                        else []
                    )
                    for t in targets:
                        for tt in t.elts if isinstance(t, ast.Tuple) else [t]:
                            if (
                                isinstance(tt, ast.Attribute)
                                and isinstance(tt.value, ast.Name)
                                and tt.value.id == "self"
                                and tt.attr not in _FIT_PROTOCOL_STATE
                                and tt.attr not in not_protocol
                                and not tt.attr.startswith("_cached_")
                            ):
                                unsurveyed.setdefault(tt.attr, set()).add(
                                    f"{path.name}:{cls.name}"
                                )
    assert not unsurveyed, unsurveyed


def _time_series(mode, **meta):
    t = np.linspace(0.5, 5.0, 6)
    return RheoData(
        x=t, y=0.1 * t, domain="time", metadata={"test_mode": mode, **meta},
        validate=False,
    )  # fmt: skip


def test_mikh_template_fitted_in_time_domain_replays_magnitude_data_as_fresh(
    monkeypatch,
):
    """The remembered oscillation law must not override the new file's data."""
    from tests.pipeline.test_fit_check_pipeline import _Reached, _run_template

    domains = []

    def fit(self, x, y, **k):
        domains.append(self._resolve_oscillation_domain(x, y, **k))
        raise _Reached("fit reached")

    monkeypatch.setattr(models.MIKH, "fit", fit)
    template = models.MIKH()
    template._oscillation_domain = "time"  # from a time-domain template fit
    w = np.logspace(-1, 1, 6)
    data = RheoData(  # magnitude only: nothing in the data names the law
        x=w,
        y=1.0 + 0.1 * w,
        domain="frequency",
        metadata={"test_mode": "oscillation"},
        validate=False,
    )
    fresh = models.MIKH()
    expected = fresh._resolve_oscillation_domain(w, data.y)
    with pytest.raises(_Reached):
        _run_template(
            monkeypatch, [("fit_bayesian", template, {"num_samples": 5})], data
        )
    assert domains == [expected] == ["frequency"]


def test_recorded_experiment_inputs_cover_every_alias_a_model_resolves_itself():
    """One source of names: core's forwarded keys plus the aliases models take
    in their own ``fit_bayesian``; never a solver option."""
    from rheojax.core.bayesian import MODEL_PROTOCOL_KEYS, PROTOCOL_KEYS
    from rheojax.models.epm.base import _PROTOCOL_INPUT_KEYS as epm_keys
    from rheojax.models.hl.hebraud_lequeux import (
        _GAMMA0_NAMES,
        _GDOT_NAMES,
        _STRESS_NAMES,
    )
    from rheojax.pipeline.batch import _SOLVER_OPTION_KEYS

    recorded = PROTOCOL_KEYS | MODEL_PROTOCOL_KEYS
    assert set(epm_keys) <= recorded
    assert {*_STRESS_NAMES, *_GAMMA0_NAMES, *_GDOT_NAMES} <= recorded
    assert not recorded & _SOLVER_OPTION_KEYS
