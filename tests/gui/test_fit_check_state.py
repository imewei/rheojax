"""The app carries the core fit-check verdict through state, the sampling path,
the project file and the diagnostics tab (Task 8 of the fit-check plan)."""

from __future__ import annotations

import dataclasses
import json
import os
import zipfile
from datetime import datetime

import numpy as np
import pytest

pytest.importorskip("PySide6")

import rheojax.models  # noqa: F401
from rheojax.core.data import RheoData
from rheojax.core.fit_check import FitCheck, InitProvenance
from rheojax.gui.foundation.project_codec import load_project_v2, save_project_v2
from rheojax.gui.foundation.state import AppState, BayesianResult, FitState
from rheojax.gui.jobs.process_adapter import bayesian_result_from_dict
from rheojax.gui.services.bayesian_service import BayesianService
from rheojax.gui.workspace.fit.step5_visualize import VisualizeStep

_SUSPECT = FitCheck(
    status="suspect",
    reason="samples are further from the data than the reference fit",
    bad_fraction=0.8,
    draws_scored=40,
    sample_error={"real": 2.0},
    reference_error={"real": 0.1},
    reference_source="caller_values",
    init=InitProvenance(requested=True, attempted=False, applied=True, note="n"),
)


def _result_kwargs() -> dict:
    return dict(
        model_name="maxwell",
        dataset_id="d1",
        posterior_samples=None,
        summary=None,
        r_hat={},
        ess={},
        divergences=0,
        credible_intervals={},
        mcmc_time=0.0,
        timestamp=datetime.now(),
    )


def test_state_field_defaults_none():
    r = BayesianResult(**_result_kwargs())
    assert r.fit_check is None
    # last field: positional construction elsewhere keeps working
    assert dataclasses.fields(BayesianResult)[-1].name == "fit_check"
    assert BayesianResult(**_result_kwargs(), fit_check={"status": "ok"}).fit_check == {
        "status": "ok"
    }


def _nuts_dict(**extra) -> dict:
    return {
        "model_name": "maxwell",
        "dataset_id": "d1",
        "posterior_samples": {"G0": np.array([1.0, 2.0])},
        "r_hat": {"G0": 1.0},
        "ess": {"G0": 100.0},
        "divergences": 0,
        "num_chains": 1,
        **extra,
    }


def _save_load(tmp_path, nuts_result):
    state = AppState()
    state.fit = FitState(protocol="relaxation", model_key="maxwell")
    state.fit.nuts_result = nuts_result
    path = tmp_path / "p.rheojax"
    save_project_v2(state, path)
    return path, load_project_v2(path)


def test_codec_round_trip_with_and_without_fit_check(tmp_path):
    verdict = dataclasses.asdict(_SUSPECT)
    path, loaded = _save_load(tmp_path, _nuts_dict(fit_check=verdict))
    assert loaded.fit.nuts_result["fit_check"] == verdict
    assert bayesian_result_from_dict(loaded.fit.nuts_result).fit_check == verdict

    # A project saved before this change has no "fit_check" key (fixture dict).
    legacy = _nuts_dict()
    assert "fit_check" not in legacy
    path, loaded = _save_load(tmp_path, legacy)
    assert "fit_check" not in loaded.fit.nuts_result
    assert bayesian_result_from_dict(loaded.fit.nuts_result).fit_check is None
    with zipfile.ZipFile(path) as zf:  # the archive itself carries no such key
        assert "fit_check" not in json.dumps(json.loads(zf.read("fit.json")))

    # A core result whose fit check was off / not produced carries None.
    _, loaded = _save_load(tmp_path, _nuts_dict(fit_check=None))
    assert bayesian_result_from_dict(loaded.fit.nuts_result).fit_check is None


def test_service_attaches_snapshot_with_warm_start(monkeypatch):
    if os.environ.get("RHEOJAX_SKIP_MCMC"):
        pytest.skip("MCMC disabled via env")
    from rheojax.models.classical.maxwell import Maxwell

    calls = {"fit": 0}
    original = Maxwell.fit

    def counting_fit(self, *a, **k):
        calls["fit"] += 1
        return original(self, *a, **k)

    monkeypatch.setattr(Maxwell, "fit", counting_fit)

    x = np.linspace(0.01, 1.0, 12)
    y = 1.0e3 * np.exp(-x / 0.5)
    data = RheoData(x=x, y=y, metadata={"test_mode": "relaxation"}, validate=False)
    result = BayesianService().run_mcmc(
        "maxwell",
        data,
        num_warmup=10,
        num_samples=10,
        num_chains=1,
        max_tree_depth=3,
        warm_start={"G0": 1.0e3, "eta": 5.0e2},
        test_mode="relaxation",
    )
    # The app's own start values are the reference: no second fit, no copy fit.
    assert calls["fit"] == 0
    assert result.fit_check is not None
    assert result.fit_check["reference_source"] == "caller_values"
    assert result.fit_check["status"] in ("ok", "suspect")
    assert isinstance(result.fit_check["init"], dict)


def test_service_without_full_warm_start_attaches_no_snapshot(monkeypatch):
    # Partial/absent warm start: no snapshot (and no exception); the core
    # check then falls back to its own copy fit or reports not_checked.
    if os.environ.get("RHEOJAX_SKIP_MCMC"):
        pytest.skip("MCMC disabled via env")
    from rheojax.gui.services import bayesian_service as svc

    seen = []
    orig = svc._attach_warm_start_reference
    monkeypatch.setattr(
        svc,
        "_attach_warm_start_reference",
        lambda model, *a, **k: seen.append(model) or orig(model, *a, **k),
    )
    x = np.linspace(0.01, 1.0, 12)
    y = 1.0e3 * np.exp(-x / 0.5)
    data = RheoData(x=x, y=y, metadata={"test_mode": "relaxation"}, validate=False)
    result = BayesianService().run_mcmc(
        "maxwell",
        data,
        num_warmup=10,
        num_samples=10,
        num_chains=1,
        max_tree_depth=3,
        warm_start={"G0": 1.0e3},
        test_mode="relaxation",
    )
    assert seen and seen[0]._fit_reference is None
    assert result.fit_check is None or result.fit_check["reference_source"] != (
        "caller_values"
    )


def _step_with(qtbot, fit_check):
    st = FitState(
        nlsq_result={"params": {"a": 1.0}, "r_squared": 0.9},
        nuts_result=_nuts_dict(
            fit_check=fit_check,
            verdict={"converged": True, "reasons": []},
        ),
    )
    step = VisualizeStep(st)
    qtbot.addWidget(step)
    return step


def test_suspect_line_shown(qtbot):
    step = _step_with(qtbot, dataclasses.asdict(_SUSPECT))
    text = step.fit_check_line_text()
    assert "fit check" in text and _SUSPECT.reason in text
    assert not step._fit_check_label.isHidden()
    assert step._fit_check_label.text() == text


@pytest.mark.parametrize(
    "fit_check",
    [
        None,
        dataclasses.asdict(FitCheck(status="ok")),
        dataclasses.asdict(FitCheck(status="not_checked", reason="no free parameter")),
        dataclasses.asdict(FitCheck(status="off")),
    ],
    ids=["none", "ok", "not_checked", "off"],
)
def test_no_suspect_line_unless_suspect(qtbot, fit_check):
    step = _step_with(qtbot, fit_check)
    assert step.fit_check_line_text() == ""
    assert step._fit_check_label.isHidden()


def test_suspect_line_hides_when_next_result_is_clean(qtbot):
    step = _step_with(qtbot, dataclasses.asdict(_SUSPECT))
    assert not step._fit_check_label.isHidden()
    step._state.nuts_result = _nuts_dict(verdict={"converged": True, "reasons": []})
    step.refresh()
    assert step._fit_check_label.isHidden()
