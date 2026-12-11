"""``fit_check`` and ``warm_start`` through ``Pipeline`` and ``BatchPipeline``."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from rheojax.core.data import RheoData
from rheojax.core.fit_check import FitCheckError
from rheojax.core.jax_config import safe_import_jax
from rheojax.core.test_modes import TestMode
from rheojax.models import Zener
from rheojax.pipeline import BatchPipeline, Pipeline

_, jnp = safe_import_jax()

pytestmark = pytest.mark.filterwarnings(
    "ignore:Bayesian fit has questionable convergence:RuntimeWarning",
    "ignore:NUTS is starting without an NLSQ warm start",
)

TRUE = np.array([100.0, 1000.0, 1000.0])  # Ge, Gm, eta; far from model defaults
KW = {"num_warmup": 100, "num_samples": 100, "num_chains": 1, "progress_bar": False}


def relaxation_data() -> RheoData:
    t = np.logspace(-2.0, 2.0, 30)
    pred = np.asarray(
        Zener().model_function(t, jnp.asarray(TRUE), TestMode.RELAXATION)
    ).real
    y = pred * (1 + 0.01 * np.random.default_rng(0).standard_normal(t.size))
    return RheoData(
        x=t, y=y, domain="time", initial_test_mode="relaxation", validate=False
    )


def test_named_model_unfitted_warm_starts():
    pipeline = Pipeline(relaxation_data()).fit_bayesian(
        model="zener", fit_check="warn", **KW
    )
    assert pipeline._last_bayesian_result.fit_check.init.applied is True


def test_midpoint_when_warm_start_false(monkeypatch):
    seen = {}
    original = Zener.fit_bayesian

    def spy(self, *a, **k):
        seen.update(k)
        return original(self, *a, **k)

    monkeypatch.setattr(Zener, "fit_bayesian", spy)
    Pipeline(relaxation_data()).fit_bayesian(model="zener", warm_start=False, **KW)
    assert seen["warm_start"] is False
    assert set(seen["initial_values"]) == {"Ge", "Gm", "eta"}


@pytest.fixture(scope="module")
def strict_run():
    pipeline = Pipeline(relaxation_data())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(FitCheckError) as e:
            # explicit far-off start values (the model defaults) keep the start cold
            pipeline.fit_bayesian(
                model="zener",
                warm_start=False,
                fit_check="raise",
                initial_values={"Ge": 1e4, "Gm": 1e5, "eta": 1e3},
                **KW,
            )
    return pipeline, e.value


def test_strict_error_still_publishes_result(strict_run):
    pipeline, error = strict_run
    assert pipeline._last_bayesian_result is not None
    assert pipeline._last_bayesian_result.fit_check.status == "suspect"
    assert pipeline._last_model is not None
    assert pipeline.steps[-1][0] == "fit_bayesian"
    assert pipeline.history[-1][0] == "fit_bayesian"
    assert error.check.status == "suspect"


def test_batch_replay_carries_fit_check_and_fails_file(
    tmp_path, monkeypatch, strict_run
):
    _, error = strict_run
    for name in ("good", "bad"):
        data = relaxation_data()
        (tmp_path / f"{name}.csv").write_text(
            "t,G\n" + "\n".join(f"{a},{b}" for a, b in zip(data.x, data.y)) + "\n"
        )

    template = Pipeline(relaxation_data())
    model = Zener()
    model._last_fit_kwargs = {"test_mode": "relaxation"}
    model._last_bayesian_kwargs = {"fit_check": "raise", "num_samples": 100}
    template.steps = [("fit", model), ("fit_bayesian", model)]

    calls = []

    def fake(_self, _x, _y, **k):
        calls.append(k)
        if len(calls) == 2:
            raise error
        return object()

    monkeypatch.setattr(Zener, "fit_bayesian", fake)
    batch = BatchPipeline(template)
    with pytest.warns(UserWarning, match="Failed to process"):
        batch.process_files(
            [tmp_path / "good.csv", tmp_path / "bad.csv"],
            format="csv",
            x_col="t",
            y_col="G",
            parallel_io=False,
        )

    assert [c["fit_check"] for c in calls] == ["raise", "raise"]
    assert [p.name for p, _ in batch.errors] == ["bad.csv"]
    assert batch.errors[0][1] is error
    assert [p.name for p, _, _ in batch.results] == ["good.csv"]


# --- fix round 1 -----------------------------------------------------------


def write_csvs(tmp_path, names):
    for name in names:
        data = relaxation_data()
        (tmp_path / f"{name}.csv").write_text(
            "t,G\n" + "\n".join(f"{a},{b}" for a, b in zip(data.x, data.y)) + "\n"
        )
    return [tmp_path / f"{n}.csv" for n in names]


def replay(template, paths):
    batch = BatchPipeline(template)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        batch.process_files(
            paths, format="csv", x_col="t", y_col="G", parallel_io=False
        )
    return batch


def test_follow_up_call_on_unfitted_recorded_model_keeps_warm_start(monkeypatch):
    calls = []

    def fake(_self, _x, _y, **k):
        calls.append(k)
        return object()  # the model stays unfitted, as after a real warm start

    monkeypatch.setattr(Zener, "fit_bayesian", fake)
    pipeline = Pipeline(relaxation_data()).fit_bayesian(model="zener", **KW)
    pipeline.fit_bayesian(warm_start=True, **KW)
    assert [c["warm_start"] for c in calls] == [True, True]


def test_batch_replays_named_only_template_and_strict_error_fails_file(
    tmp_path, monkeypatch, strict_run
):
    _, error = strict_run
    paths = write_csvs(tmp_path, ["a", "b"])
    calls = []

    fitted = []

    def fake(_self, _x, _y, **k):
        calls.append(k)
        fitted.append(_self.fitted_)
        if len(calls) == 3:  # template, file a, file b
            raise error
        return object()

    monkeypatch.setattr(Zener, "fit_bayesian", fake)
    template = Pipeline(relaxation_data()).fit_bayesian(
        model="zener", fit_check="raise", **KW
    )
    batch = replay(template, paths)

    assert len(calls) == 3
    assert [c["fit_check"] for c in calls] == ["raise"] * 3
    # replayed on a model fitted by an implicit NLSQ replay, not on constructor values
    assert fitted[1:] == [True, True]
    assert all("warm_start" not in c for c in calls[1:])
    assert [p.name for p, _ in batch.errors] == ["b.csv"]
    assert [p.name for p, _, _ in batch.results] == ["a.csv"]


def test_batch_replays_bayesian_step_on_the_templates_model_class(
    tmp_path, monkeypatch
):
    from rheojax.models import Maxwell

    paths = write_csvs(tmp_path, ["a"])
    seen = []
    monkeypatch.setattr(
        Zener, "fit_bayesian", lambda s, x, y, **k: seen.append(("zener", k))
    )
    monkeypatch.setattr(
        Maxwell, "fit_bayesian", lambda s, x, y, **k: seen.append(("maxwell", k))
    )
    template = (
        Pipeline(relaxation_data())
        .fit("maxwell", test_mode="relaxation")
        .fit_bayesian(model="zener", fit_check="raise", **KW)
    )
    seen.clear()
    batch = replay(template, paths)

    assert [name for name, _ in seen] == ["zener"]
    assert seen[0][1]["fit_check"] == "raise"
    assert not batch.errors


def test_batch_replay_carries_likelihood_space(tmp_path, monkeypatch):
    paths = write_csvs(tmp_path, ["a"])
    calls = []

    def fake(_self, _x, _y, **k):
        calls.append(k)
        return object()

    monkeypatch.setattr(Zener, "fit_bayesian", fake)
    template = Pipeline(relaxation_data()).fit_bayesian(
        model="zener", fit_check="raise", likelihood_space="log", **KW
    )
    replay(template, paths)
    assert [c["likelihood_space"] for c in calls] == ["log", "log"]


def test_bayesian_pipeline_publishes_strict_error_and_records_policy(
    monkeypatch, strict_run
):
    from rheojax.pipeline import BayesianPipeline

    _, error = strict_run
    pipeline = BayesianPipeline(relaxation_data())
    pipeline.fit_nlsq("zener", test_mode="relaxation")
    model = pipeline._last_model

    def fake(_self, _x, _y, **k):
        raise error

    monkeypatch.setattr(Zener, "fit_bayesian", fake)
    with pytest.raises(FitCheckError):
        pipeline.fit_bayesian(
            fit_check="raise",
            likelihood_space="log",
            **{k: KW[k] for k in ("num_warmup", "num_samples", "num_chains")},
        )
    assert pipeline._bayesian_result.fit_check.status == "suspect"
    assert pipeline.steps[-1][:2] == ("fit_bayesian", model)
    assert pipeline.steps[-1][2]["fit_check"] == "raise"
    assert pipeline.steps[-1][2]["likelihood_space"] == "log"
    assert model._last_bayesian_kwargs["fit_check"] == "raise"
    assert model._last_bayesian_kwargs["likelihood_space"] == "log"


# --- fix round 2 -----------------------------------------------------------


def test_named_only_replay_reports_the_nlsq_fit(tmp_path, monkeypatch):
    paths = write_csvs(tmp_path, ["a"])
    monkeypatch.setattr(Zener, "fit_bayesian", lambda *_a, **_k: object())
    template = Pipeline(relaxation_data()).fit_bayesian(model="zener", **KW)
    batch = replay(template, paths)

    ((_, _, metrics),) = batch.results
    assert metrics["bayesian_completed"] is True
    assert metrics["model"] == "Zener"
    # constructor values are Ge=1e4, Gm=1e5; the data were made with 100, 1000
    assert metrics["parameters"]["Ge"] < 1e3
    assert metrics["r_squared"] > 0.99


def test_ordinary_fit_then_bayesian_replay_still_reports_metrics(tmp_path, monkeypatch):
    paths = write_csvs(tmp_path, ["a"])
    monkeypatch.setattr(Zener, "fit_bayesian", lambda *_a, **_k: object())
    template = (
        Pipeline(relaxation_data())
        .fit("zener", test_mode="relaxation")
        .fit_bayesian(**KW)
    )
    ((_, _, metrics),) = replay(template, paths).results
    assert metrics["bayesian_completed"] is True
    assert metrics["r_squared"] > 0.99


def test_consecutive_bayesian_only_steps_both_start_from_the_fit(tmp_path, monkeypatch):
    paths = write_csvs(tmp_path, ["a"])
    seen = []

    def fake(self, _x, _y, **_k):
        seen.append((id(self), self.fitted_))
        return object()

    monkeypatch.setattr(Zener, "fit_bayesian", fake)
    template = Pipeline(relaxation_data()).fit_bayesian(model="zener", **KW)
    template.fit_bayesian(**KW)
    seen.clear()
    replay(template, paths)

    assert [fitted for _, fitted in seen] == [True, True]
    assert len({i for i, _ in seen}) == 1


def flow_data(y, units, quantity):
    rate = np.logspace(-2, 2, 20)
    return RheoData(
        x=rate,
        y=y(rate),
        x_units="1/s",
        y_units=units,
        domain="time",
        metadata={"test_mode": "rotation", "y_quantity": quantity},
        validate=False,
    )


@pytest.mark.parametrize("explicit_fit", [False, True])
def test_wrong_flow_observable_fails_the_file_either_way(
    tmp_path, monkeypatch, explicit_fit
):
    from rheojax.models import PowerLaw

    calls = []
    monkeypatch.setattr(PowerLaw, "fit_bayesian", lambda *_a, **k: calls.append(k))
    visc = flow_data(lambda r: 2.0 * r**-0.5, "Pa.s", "viscosity")
    stress = flow_data(lambda r: 2.0 * r**0.5, "Pa", "stress")
    template = Pipeline(visc)
    if explicit_fit:
        template.fit("power_law", test_mode="rotation")
    template.fit_bayesian(model="power_law", **KW)
    template.steps.append(
        ("export", {"output_path": str(tmp_path / "out"), "format": "directory"})
    )
    calls.clear()
    monkeypatch.setattr(
        Pipeline, "load", lambda self, *_a, **_k: setattr(self, "data", stress) or self
    )
    batch = BatchPipeline(template)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        batch.process_files([tmp_path / "x.csv"], parallel_io=False)

    assert calls == []
    assert [p.name for p, _ in batch.errors] == ["x.csv"]
    assert batch.results == []
    assert not (tmp_path / "out").exists()


def test_implicit_fit_takes_the_data_mode_over_the_template_cache(monkeypatch):
    seen = {}
    original = Zener.fit

    def spy_fit(self, x, y, **k):
        seen["fit"] = k.get("test_mode")
        return original(self, x, y, **k)

    monkeypatch.setattr(Zener, "fit", spy_fit)
    monkeypatch.setattr(
        Zener, "fit_bayesian", lambda _s, _x, _y, **k: seen.update(bayes=k["test_mode"])
    )
    w = np.logspace(-2.0, 2.0, 30)
    g = np.asarray(Zener().model_function(w, jnp.asarray(TRUE), TestMode.OSCILLATION))
    template_model = Zener()
    template_model._last_fit_kwargs = {"test_mode": "relaxation"}
    template_model._last_bayesian_kwargs = {"num_samples": 10}
    template = Pipeline()
    template.steps = [("fit_bayesian", template_model)]

    def run(data):
        seen.clear()
        batch = BatchPipeline(template)
        monkeypatch.setattr(
            Pipeline,
            "load",
            lambda self, *_a, **_k: setattr(self, "data", data) or self,
        )
        batch._process_file("x.csv")
        return dict(seen)

    # conclusive from domain / units alone, nothing in the metadata
    mag = RheoData(
        x=w,
        y=np.abs(g),
        x_units="rad/s",
        y_units="Pa",
        domain="frequency",
        validate=False,
    )
    assert run(mag) == {"fit": "oscillation", "bayes": "oscillation"}
    # an explicit tag beats the template's cached mode
    t = np.logspace(-2.0, 2.0, 30)
    creep = RheoData(
        x=t,
        y=1e-3 * (1 + t),
        domain="time",
        metadata={"test_mode": "creep"},
        validate=False,
    )
    assert run(creep) == {"fit": "creep", "bayes": "creep"}


def test_switched_implicit_fit_drops_the_previous_posterior(monkeypatch):
    from rheojax.models import Maxwell

    kept = []
    original = BatchPipeline._clone_pipeline

    def clone(self, pipeline):
        kept.append(original(self, pipeline))
        return kept[-1]

    monkeypatch.setattr(BatchPipeline, "_clone_pipeline", clone)
    monkeypatch.setattr(Zener, "fit_bayesian", lambda *_a, **_k: object())

    def boom(*_a, **_k):
        raise RuntimeError("sampler failed")

    monkeypatch.setattr(Maxwell, "fit_bayesian", boom)
    first, second = Zener(), Maxwell()
    for m in (first, second):
        m._last_fit_kwargs = {"test_mode": "relaxation"}
        m._last_bayesian_kwargs = {"num_samples": 10}
    template = Pipeline()
    template.steps = [("fit_bayesian", first), ("fit_bayesian", second)]
    data = relaxation_data()
    monkeypatch.setattr(
        Pipeline, "load", lambda self, *_a, **_k: setattr(self, "data", data) or self
    )
    _, metrics = BatchPipeline(template)._process_file("x.csv")

    assert metrics["bayesian_replay_failed"] is True
    assert not metrics.get("bayesian_completed")
    assert type(kept[0]._last_model) is Maxwell
    assert kept[0]._last_bayesian_result is None


def test_explicit_fit_after_bayesian_step_resets_completed_flag(monkeypatch):
    from rheojax.models import Maxwell

    kept = []
    original = BatchPipeline._clone_pipeline

    def clone(self, pipeline):
        kept.append(original(self, pipeline))
        return kept[-1]

    monkeypatch.setattr(BatchPipeline, "_clone_pipeline", clone)
    monkeypatch.setattr(Zener, "fit_bayesian", lambda *_a, **_k: object())
    bayes, fit = Zener(), Maxwell()
    bayes._last_bayesian_kwargs = {"num_samples": 10}
    fit._last_fit_kwargs = {"test_mode": "relaxation"}
    template = Pipeline()
    template.steps = [("fit_bayesian", bayes), ("fit", fit)]
    data = relaxation_data()
    monkeypatch.setattr(
        Pipeline, "load", lambda self, *_a, **_k: setattr(self, "data", data) or self
    )
    _, metrics = BatchPipeline(template)._process_file("x.csv")

    assert not metrics.get("bayesian_completed")
    assert type(kept[0]._last_model) is Maxwell
    assert kept[0]._last_bayesian_result is None


def _counting_zener(monkeypatch, fail_on_call=None):
    """Instrument Zener.__init__; ``fail_on_call`` is the 1-based call that raises."""
    calls = []
    original = Zener.__init__

    def init(self, *a, **k):
        calls.append(1)
        if len(calls) == fail_on_call:
            raise RuntimeError("constructor failed")
        original(self, *a, **k)

    monkeypatch.setattr(Zener, "__init__", init)
    return calls


def _run_template(monkeypatch, steps, data):
    monkeypatch.setattr(
        Pipeline, "load", lambda self, *_a, **_k: setattr(self, "data", data) or self
    )
    template = Pipeline()
    template.steps = steps
    return BatchPipeline(template)._process_file("x.csv")


@pytest.mark.parametrize("route", ["explicit_fit", "implicit_fit"])
def test_replay_constructs_the_model_once(monkeypatch, route):
    model = Zener()
    model._last_fit_kwargs = {"test_mode": "relaxation"}
    model._last_bayesian_kwargs = {"num_samples": 10}
    monkeypatch.setattr(Zener, "fit_bayesian", lambda *_a, **_k: object())
    data = relaxation_data()  # builds a Zener itself: before instrumenting
    calls = _counting_zener(monkeypatch)
    _run_template(
        monkeypatch,
        [("fit", model)] if route == "explicit_fit" else [("fit_bayesian", model)],
        data,
    )
    # both routes copy the configured template model; the one default
    # instance built is where the copy reads the constructor defaults of its
    # fit-derived protocol state, and the replayed model is not constructed
    assert len(calls) == 1


def test_implicit_fit_survives_a_constructor_that_fails_second(monkeypatch):
    model = Zener()
    model._last_bayesian_kwargs = {"num_samples": 10}
    sampled = []
    monkeypatch.setattr(
        Zener, "fit_bayesian", lambda *_a, **_k: sampled.append(1) or object()
    )
    data = relaxation_data()
    _counting_zener(monkeypatch, fail_on_call=2)
    _, metrics = _run_template(monkeypatch, [("fit_bayesian", model)], data)
    assert metrics["bayesian_completed"] is True
    assert sampled == [1]


def test_strict_bayesian_pipeline_publishes_protocol_and_history(
    monkeypatch, strict_run
):
    from rheojax.pipeline import BayesianPipeline

    _, error = strict_run

    def fake(_self, _x, _y, **_k):
        raise error

    pipeline = BayesianPipeline(relaxation_data())
    pipeline.fit_nlsq("zener", test_mode="relaxation")
    monkeypatch.setattr(Zener, "fit_bayesian", fake)
    with pytest.raises(FitCheckError):
        pipeline.fit_bayesian(
            test_mode="creep", fit_check="raise", num_warmup=7, num_samples=9
        )
    assert pipeline._fit_test_mode == "creep"
    div = error.result.diagnostics.get("divergences")
    assert pipeline.history[-1] == ("fit_bayesian", 9, 7, div if div is not None else 0)


# --- final review --------------------------------------------------------


def _spy_bayes(monkeypatch, cls=Zener):
    calls = []

    def fake(self, _x, _y, **k):
        calls.append((self, k))
        return object()

    monkeypatch.setattr(cls, "fit_bayesian", fake)
    return calls


@pytest.mark.parametrize("order", [("raise", "off"), ("off", "raise")])
def test_replay_applies_each_steps_own_policy(tmp_path, monkeypatch, order):
    paths = write_csvs(tmp_path, ["a"])
    calls = _spy_bayes(monkeypatch)
    template = Pipeline(relaxation_data()).fit("zener", test_mode="relaxation")
    for policy in order:
        template.fit_bayesian(fit_check=policy, **KW)
    calls.clear()
    replay(template, paths)
    assert [k["fit_check"] for _, k in calls] == list(order)


def test_replay_honours_recorded_warm_start_false(tmp_path, monkeypatch):
    (path,) = write_csvs(tmp_path, ["a"])
    calls = _spy_bayes(monkeypatch)
    template = (
        Pipeline(relaxation_data())
        .fit("zener", test_mode="relaxation")
        .fit_bayesian(warm_start=False, **KW)
        .fit_bayesian(**KW)  # a later default step on the same model
    )
    calls.clear()
    replay(template, [path])
    replayed = [k.get("initial_values") for _, k in calls]

    # what the pipeline itself supplies for the same file and model
    calls.clear()
    direct = Pipeline().load(path, format="csv", x_col="t", y_col="G")
    direct.fit("zener", test_mode="relaxation").fit_bayesian(warm_start=False, **KW)
    expected = calls[0][1]["initial_values"]

    assert set(expected) == {"Ge", "Gm", "eta"}
    assert replayed == [expected, None]


def _epm_fit(monkeypatch):
    from rheojax.models import LatticeEPM

    def fit(self, _x, _y, **_k):
        self.fitted_ = True
        return self

    monkeypatch.setattr(LatticeEPM, "fit", fit)
    # the stubbed fit leaves nothing to simulate for the replay's metrics
    monkeypatch.setattr(LatticeEPM, "predict", lambda _s, x, **_k: np.zeros(len(x)))
    return LatticeEPM


def test_bayesian_only_replay_samples_the_configured_model(monkeypatch):
    LatticeEPM = _epm_fit(monkeypatch)
    calls = _spy_bayes(monkeypatch, LatticeEPM)
    model = LatticeEPM(L=8, dt=0.1)
    model._last_fit_kwargs = {"test_mode": "relaxation"}
    data = relaxation_data()
    _, metrics = _run_template(
        monkeypatch, [("fit_bayesian", model, {"num_samples": 10})], data
    )
    assert metrics["bayesian_completed"] is True
    ((sampled, _),) = calls
    assert sampled is not model
    assert (sampled.L, sampled.dt) == (8, 0.1)


def test_switch_to_a_differently_configured_instance_is_replayed(monkeypatch):
    LatticeEPM = _epm_fit(monkeypatch)
    calls = _spy_bayes(monkeypatch, LatticeEPM)
    first, second = LatticeEPM(L=8), LatticeEPM(L=16)
    for m in (first, second):
        m._last_fit_kwargs = {"test_mode": "relaxation"}
    data = relaxation_data()
    _run_template(
        monkeypatch,
        [("fit", first), ("fit_bayesian", second, {"num_samples": 10})],
        data,
    )
    ((sampled, _),) = calls
    assert sampled.L == 16


def test_uncopyable_bayesian_target_fails_the_file(monkeypatch):
    from rheojax.core.fit_check import FitCheckUnavailable

    calls = _spy_bayes(monkeypatch)
    model = Zener()

    def no_copy(_self):
        raise FitCheckUnavailable("model cannot be copied")

    monkeypatch.setattr(Zener, "_fit_check_clone", no_copy)
    with pytest.raises(RuntimeError, match="cannot be reconstructed"):
        _run_template(
            monkeypatch,
            [("fit_bayesian", model, {"num_samples": 10})],
            relaxation_data(),
        )
    assert calls == []


def test_batch_result_carries_the_verdict_of_an_abstained_strict_check(tmp_path):
    """Too few observations: the strict check abstains, the file succeeds, and
    its metrics say why it was not checked."""
    data = relaxation_data()
    small = RheoData(
        x=data.x[::4],
        y=data.y[::4],
        domain="time",
        initial_test_mode="relaxation",
        validate=False,
    )  # 8 distinct times for Zener's 3 sampled parameters (the gate needs 12)
    path = tmp_path / "small.csv"
    path.write_text(
        "t,G\n"
        + "\n".join(f"{a:.17g},{b:.17g}" for a, b in zip(small.x, small.y))
        + "\n"
    )
    template = (
        Pipeline(small)
        .fit("zener", test_mode="relaxation")
        .fit_bayesian(fit_check="raise", **KW)
    )
    batch = replay(template, [path])

    assert not batch.errors
    ((_, _, metrics),) = batch.results
    assert metrics["bayesian_completed"] is True
    assert metrics["fit_check_status"] == "not_checked"
    assert "at least 12" in metrics["fit_check_reason"]


# --- final review, round 2 ---------------------------------------------------


class _Reached(RuntimeError):
    """Raised where the EPM fit builds its objective, after the mode is chosen."""


def _epm_template(monkeypatch, fresh: bool):
    from rheojax.models import LatticeEPM

    def objective(*_a, **_k):
        raise _Reached("objective reached")

    monkeypatch.setattr(
        "rheojax.utils.optimization.create_least_squares_objective", objective
    )
    if fresh:
        model = LatticeEPM(L=8, dt=0.1)
    else:
        model = LatticeEPM(L=8, dt=0.1)
        # protocol left on the template by its previous (creep) file
        model._test_mode = "creep"
        model._cached_stress = 0.7
    model._last_fit_kwargs = {}  # no mode recorded for the step
    return model


def _ambiguous_time_data():
    t = np.linspace(0.5, 5.0, 4)
    return RheoData(x=t, y=0.5 + 0.1 * t, domain="time", validate=False)


@pytest.mark.parametrize(
    "recorded", [False, True], ids=["no-kwargs-mode", "kwargs-mode"]
)
@pytest.mark.parametrize("fresh", [False, True], ids=["fitted-template", "fresh"])
def test_replay_copy_does_not_inherit_the_templates_protocol(
    monkeypatch, fresh, recorded
):
    model = _epm_template(monkeypatch, fresh)
    if recorded:  # the template's last fit recorded its (previous file's) mode
        model._last_fit_kwargs = {"test_mode": "creep"}
    model.parameters.set_value("mu", 3.5)  # a fitted value: the replay's start
    started = []
    original = type(model).fit

    def spy(self, *a, **k):
        started.append(self.parameters.get_value("mu"))
        return original(self, *a, **k)

    monkeypatch.setattr(type(model), "fit", spy)
    steps = [("fit_bayesian", model, {"num_samples": 10})]

    tagged = _ambiguous_time_data()
    tagged.metadata["test_mode"] = "creep"
    with pytest.raises(_Reached):  # the file's own mode reaches the objective
        _run_template(monkeypatch, steps, tagged)

    with pytest.raises(ValueError, match="test_mode must be specified"):
        _run_template(monkeypatch, steps, _ambiguous_time_data())
    assert started == [3.5, 3.5]  # configuration and parameter values kept


_ABSENT = object()  # the caller passed no initial_values at all


@pytest.mark.parametrize(
    "given",
    [{"Ge": 7.0}, _ABSENT, None],
    ids=["partial", "absent", "explicit-none"],
)
def test_replay_keeps_explicit_initial_values(tmp_path, monkeypatch, given):
    (path,) = write_csvs(tmp_path, ["a"])
    calls = _spy_bayes(monkeypatch)
    extra = {} if given is _ABSENT else {"initial_values": given}

    def run(pipeline):
        return pipeline.fit("zener", test_mode="relaxation").fit_bayesian(
            warm_start=False, **extra, **KW
        )

    template = run(Pipeline(relaxation_data()))
    if isinstance(given, dict):
        given["Ge"] = -1.0  # the record is an independent copy
    calls.clear()
    replay(template, [path])
    replayed = calls[0][1]["initial_values"]

    calls.clear()
    if isinstance(given, dict):
        given["Ge"] = 7.0
    run(Pipeline().load(path, format="csv", x_col="t", y_col="G"))
    assert replayed == calls[0][1]["initial_values"]
    if isinstance(given, dict):
        assert replayed == {"Ge": 7.0}
    if given is None:  # an explicit None is not "absent": no midpoint start
        assert replayed is None


def test_bayesian_pipeline_replays_explicit_none_initial_values(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from rheojax.pipeline import BayesianPipeline

    (path,) = write_csvs(tmp_path, ["a"])
    calls = []

    def fake(self, _x, _y, **k):
        calls.append((self, k))
        return SimpleNamespace(diagnostics={})

    monkeypatch.setattr(Zener, "fit_bayesian", fake)
    pipeline = BayesianPipeline(relaxation_data()).fit_nlsq(
        "zener", test_mode="relaxation"
    )
    pipeline.fit_bayesian(initial_values=None, **KW)
    assert calls[0][1]["initial_values"] is None
    calls.clear()
    replay(pipeline, [path])
    assert calls[0][1]["initial_values"] is None


def test_bayesian_pipeline_records_explicit_initial_values(monkeypatch, strict_run):
    from rheojax.pipeline import BayesianPipeline

    _, error = strict_run
    pipeline = BayesianPipeline(relaxation_data())
    pipeline.fit_nlsq("zener", test_mode="relaxation")

    def fake(_self, _x, _y, **k):
        raise error

    monkeypatch.setattr(Zener, "fit_bayesian", fake)
    given = {"Ge": 7.0}
    with pytest.raises(FitCheckError):
        pipeline.fit_bayesian(
            initial_values=given,
            **{k: KW[k] for k in ("num_warmup", "num_samples", "num_chains")},
        )
    given["Ge"] = -1.0
    assert pipeline.steps[-1][2]["initial_values"] == {"Ge": 7.0}


# --- final review, round 3 ---------------------------------------------------


def _creep_data(**metadata):
    t = np.linspace(0.5, 5.0, 6)
    data = RheoData(x=t, y=0.1 * t, domain="time", validate=False)
    data.metadata["test_mode"] = "creep"
    data.metadata.update(metadata)
    return data


def _fluidity_template(**fit_kwargs):
    from rheojax.models import FluidityNonlocal

    model = FluidityNonlocal(N_y=8)
    model._last_fit_kwargs = {"test_mode": "creep", **fit_kwargs}
    return model


def test_implicit_replay_does_not_copy_the_templates_applied_stress(monkeypatch):
    """A template fitted at 7.5 Pa must not give an unconfigured creep file its
    stress: the file fails as a freshly built model does."""
    model = _fluidity_template(sigma_applied=7.5)
    steps = [("fit_bayesian", model, {"num_samples": 10})]
    with pytest.raises(ValueError, match="creep mode requires sigma_applied"):
        _run_template(monkeypatch, steps, _creep_data())
    with pytest.raises(ValueError, match="creep mode requires sigma_applied"):
        type(model)(N_y=8).fit(_creep_data().x, _creep_data().y, test_mode="creep")


def test_implicit_replay_keeps_solver_options_and_drops_protocol_inputs(monkeypatch):
    from rheojax.models import FluidityNonlocal

    model = _fluidity_template(
        sigma_applied=7.5,
        gamma_dot=1.0,
        omega=3.0,
        max_iter=17,
        use_log_residuals=False,
    )
    seen = {}

    def fit(self, _x, _y, **k):
        seen.update(k)
        raise _Reached("fit reached")

    monkeypatch.setattr(FluidityNonlocal, "fit", fit)
    steps = [("fit_bayesian", model, {"num_samples": 10})]
    with pytest.raises(_Reached):
        _run_template(monkeypatch, steps, _creep_data())
    assert seen == {"test_mode": "creep", "max_iter": 17, "use_log_residuals": False}


def test_explicit_fit_step_keeps_the_stress_it_recorded(monkeypatch):
    """An explicit fit step's own recorded inputs are what it replays."""
    from rheojax.models import FluidityNonlocal

    model = _fluidity_template(sigma_applied=7.5)
    seen = {}

    def fit(self, _x, _y, **k):
        seen.update(k)
        raise _Reached("fit reached")

    monkeypatch.setattr(FluidityNonlocal, "fit", fit)
    with pytest.raises(_Reached):
        _run_template(monkeypatch, [("fit", model)], _creep_data())
    assert seen["sigma_applied"] == 7.5


@pytest.mark.parametrize("step", ["fit", "fit_nlsq", "compare_models"])
def test_explicit_fit_step_replays_the_configured_model(monkeypatch, step):
    from rheojax.models import FluidityNonlocal

    model = _fluidity_template(sigma_applied=7.5)
    model._test_mode = "relaxation"  # the template's previous file's protocol
    seen = []

    def fit(self, _x, _y, **k):
        seen.append((self.N_y, getattr(self, "_test_mode", None), k.get("test_mode")))
        raise _Reached("fit reached")

    monkeypatch.setattr(FluidityNonlocal, "fit", fit)
    with pytest.raises(_Reached):
        _run_template(monkeypatch, [(step, model)], _creep_data())
    # constructor setting kept; the template's cached mode is not carried
    assert seen == [(8, None, "creep")]


def test_uncopyable_explicit_fit_step_fails_the_file(monkeypatch):
    from rheojax.core.fit_check import FitCheckUnavailable

    model = Zener()

    def no_copy(_self):
        raise FitCheckUnavailable("model cannot be copied")

    monkeypatch.setattr(Zener, "_fit_check_clone", no_copy)
    with pytest.raises(RuntimeError, match="cannot be reconstructed"):
        _run_template(monkeypatch, [("fit", model)], relaxation_data())


# --- final review, round 4: replay inputs come from the step -------------------


def _recording_fluidity(monkeypatch, stop_after=1):
    """Stub FluidityNonlocal.fit: record kwargs; raise ``_Reached`` after the
    first ``stop_after`` calls (the replay)."""
    from rheojax.models import FluidityNonlocal

    seen = []

    def fit(self, _x, _y, **k):
        seen.append((self.N_y, dict(k)))
        if len(seen) > stop_after:
            raise _Reached("replayed fit reached")
        self.fitted_ = True
        return self  # note: _last_fit_kwargs stays empty, as for a failed fit

    monkeypatch.setattr(FluidityNonlocal, "fit", fit)
    return seen


def test_fit_step_records_its_own_fit_arguments():
    model = Zener()
    pipeline = Pipeline(relaxation_data()).fit(
        model, test_mode="relaxation", max_iter=7
    )
    action, obj, options = pipeline.steps[-1]
    assert (action, obj) == ("fit", model)
    assert options == {"method": "auto", "test_mode": "relaxation", "max_iter": 7}
    model._last_fit_kwargs = {"max_iter": 99}  # a later call cannot rewrite the step
    assert pipeline.steps[-1][2]["max_iter"] == 7


def test_nlsq_and_compare_steps_record_their_fit_arguments():
    from rheojax.pipeline import BayesianPipeline

    pipeline = BayesianPipeline(relaxation_data()).fit_nlsq(
        "zener", test_mode="relaxation", max_iter=7
    )
    assert pipeline.steps[-1][2] == {
        "method": "nlsq",
        "test_mode": "relaxation",
        "max_iter": 7,
    }


def test_explicit_fit_step_replays_the_arguments_it_recorded(monkeypatch):
    """Public ``Pipeline.fit(..., gamma_0, omega)``: the step, not the model's
    ``_last_fit_kwargs``, carries the inputs (the model here keeps none)."""
    from rheojax.models import FluidityNonlocal

    seen = _recording_fluidity(monkeypatch)
    template = Pipeline(relaxation_data()).fit(
        FluidityNonlocal(N_y=8), test_mode="laos", gamma_0=0.2, omega=3.0
    )
    with pytest.raises(_Reached):
        # a file with no declared mode: the step's recorded mode fills the gap
        _run_template(monkeypatch, template.steps, _ambiguous_time_data())
    n_y, kwargs = seen[-1]
    assert n_y == 8
    assert (kwargs["test_mode"], kwargs["gamma_0"], kwargs["omega"]) == (
        "laos",
        0.2,
        3.0,
    )


def test_two_item_fit_steps_still_replay(monkeypatch):
    from rheojax.models import FluidityNonlocal

    seen = _recording_fluidity(monkeypatch, stop_after=0)
    model = FluidityNonlocal(N_y=8)
    model._last_fit_kwargs = {"test_mode": "laos", "gamma_0": 0.2, "omega": 3.0}
    with pytest.raises(_Reached):
        _run_template(monkeypatch, [("fit", model)], relaxation_data())
    assert seen[-1][1]["omega"] == 3.0


def _sampling_fluidity(monkeypatch):
    """Record fit and fit_bayesian kwargs of FluidityNonlocal; fits never fail."""
    from types import SimpleNamespace

    from rheojax.models import FluidityNonlocal

    fits, bayes = [], []

    def fit(self, _x, _y, **k):
        fits.append(dict(k))
        self.fitted_ = True
        return self

    def fit_bayesian(self, _x, _y, **k):
        bayes.append(dict(k))
        return SimpleNamespace(diagnostics={})

    monkeypatch.setattr(FluidityNonlocal, "fit", fit)
    monkeypatch.setattr(FluidityNonlocal, "fit_bayesian", fit_bayesian)
    monkeypatch.setattr(
        FluidityNonlocal, "predict", lambda _s, x, **_k: np.zeros(len(x))
    )
    return fits, bayes


@pytest.mark.parametrize("pipeline_cls", ["Pipeline", "BayesianPipeline"])
def test_explicit_stress_given_to_fit_bayesian_is_replayed(monkeypatch, pipeline_cls):
    """A caller's stress reaches both the implicit fit and the sampler on replay."""
    from rheojax.models import FluidityNonlocal
    from rheojax.pipeline import BayesianPipeline

    fits, bayes = _sampling_fluidity(monkeypatch)
    pipeline = {"Pipeline": Pipeline, "BayesianPipeline": BayesianPipeline}[
        pipeline_cls
    ](_creep_data())
    model = FluidityNonlocal(N_y=8)
    if pipeline_cls == "BayesianPipeline":
        pipeline.fit_nlsq(model, test_mode="creep", sigma_applied=9.0)
        pipeline.steps.pop(0)  # a Bayesian-only template: no recorded fit step
        pipeline.fit_bayesian(sigma_applied=9.0, num_samples=5, num_warmup=5)
    else:
        pipeline.fit_bayesian(model, sigma_applied=9.0, **KW)
    assert pipeline.steps[-1][2]["inputs"] == {"sigma_applied": 9.0}
    assert bayes[-1]["sigma_applied"] == 9.0  # the direct call
    fits.clear()
    bayes.clear()

    _run_template(monkeypatch, pipeline.steps, _creep_data())
    assert fits[-1]["sigma_applied"] == 9.0  # the implicit fit
    assert bayes[-1]["sigma_applied"] == 9.0  # and the replayed sampler


def test_explicit_bayesian_mode_after_a_fit_step_is_replayed(monkeypatch):
    calls = _spy_bayes(monkeypatch)
    pipeline = Pipeline(relaxation_data()).fit("zener", test_mode="relaxation")
    pipeline.fit_bayesian(test_mode="creep", **KW)
    assert calls[-1][1]["test_mode"] == "creep"  # the direct call
    calls.clear()
    _run_template(monkeypatch, pipeline.steps, relaxation_data())
    assert calls[-1][1]["test_mode"] == "creep"


def _implicit_fit_kwargs(monkeypatch, cls, saved, data):
    """Kwargs the implicit NLSQ fit of a Bayesian-only replay receives."""
    seen = {}

    def fit(self, _x, _y, **k):
        seen.update(k)
        raise _Reached("fit reached")

    monkeypatch.setattr(cls, "fit", fit)
    model = cls()
    model._last_fit_kwargs = dict(saved)
    with pytest.raises(_Reached):
        _run_template(monkeypatch, [("fit_bayesian", model, {"num_samples": 5})], data)
    return seen


@pytest.mark.parametrize("alias", ["sigma0", "sigma_target", "stress", "sigma_applied"])
def test_dmt_creep_alias_saved_on_the_template_does_not_reach_the_implicit_fit(
    monkeypatch, alias
):
    from rheojax.models import DMTLocal

    seen = _implicit_fit_kwargs(
        monkeypatch, DMTLocal, {"test_mode": "creep", alias: 7.5}, _creep_data()
    )
    assert seen == {"test_mode": "creep"}  # the model falls back to its own default


def test_implicit_fit_takes_solver_options_only_from_the_template(monkeypatch):
    saved = {
        "method": "nlsq",
        "max_iter": 17,
        "xtol": 1e-9,
        "use_log_residuals": False,
        "frobnicate": 1,  # unknown to the allowlist
        "gamma_0": 0.3,
    }
    seen = _implicit_fit_kwargs(monkeypatch, Zener, saved, relaxation_data())
    assert seen == {
        "method": "nlsq",
        "max_iter": 17,
        "xtol": 1e-9,
        "use_log_residuals": False,
        "test_mode": "relaxation",
    }


def test_file_metadata_stress_is_not_a_fit_input_for_a_fresh_fit_or_a_replay(
    monkeypatch,
):
    """Ruling: ``Pipeline.fit`` hands the model arrays, not metadata, so a stress
    a reader put in ``metadata["sigma_applied"]`` is ignored by a fresh fit; the
    replay behaves the same (no metadata-to-stress feature was added)."""
    from rheojax.models import FluidityNonlocal

    message = "creep mode requires sigma_applied"
    with pytest.raises(ValueError, match=message):
        Pipeline(_creep_data(sigma_applied=12.0)).fit(
            FluidityNonlocal(N_y=8), test_mode="creep"
        )
    model = FluidityNonlocal(N_y=8)
    with pytest.raises(ValueError, match=message):
        _run_template(
            monkeypatch,
            [("fit_bayesian", model, {"num_samples": 5})],
            _creep_data(sigma_applied=12.0),
        )


# --- final review, round 5 -----------------------------------------------------


class _LockedCallback:
    """A valid callback that cannot be deep-copied."""

    def __init__(self):
        import threading

        self.lock = threading.Lock()
        self.calls = 0

    def __call__(self, *_a, **_k):
        with self.lock:
            self.calls += 1


@pytest.mark.parametrize("route", ["fit", "fit_nlsq", "compare_models"])
def test_recording_a_fit_step_never_blocks_the_direct_call(monkeypatch, route):
    from rheojax.pipeline import BayesianPipeline

    seen = []
    original = Zener.fit

    def fit(self, x, y, **k):
        seen.append(k.get("callback"))
        k.pop("callback", None)  # the model here does not call it
        return original(self, x, y, **k)

    monkeypatch.setattr(Zener, "fit", fit)
    callback = _LockedCallback()
    weights = np.ones(30)
    if route == "fit_nlsq":
        pipeline = BayesianPipeline(relaxation_data()).fit_nlsq(
            "zener", test_mode="relaxation", callback=callback, weights=weights
        )
    elif route == "fit":
        pipeline = Pipeline(relaxation_data()).fit(
            "zener", test_mode="relaxation", callback=callback, weights=weights
        )
    else:
        monkeypatch.setattr(
            "rheojax.utils.model_selection.compare_models",
            lambda *_a, **k: (
                seen.append(k["callback"])
                or (_ for _ in ()).throw(_Reached("compare reached"))
            ),
        )
        with pytest.raises(_Reached):
            Pipeline(relaxation_data()).compare_models(
                ["zener"], test_mode="relaxation", callback=callback
            )
        assert seen == [callback]
        return
    assert seen == [callback]  # the direct call got the caller's own object
    options = pipeline.steps[-1][2]
    assert options["callback"] is callback  # by reference, not copied
    weights[:] = 0.0  # data-like options are independent snapshots
    assert options["weights"].sum() == 30.0


def test_recording_a_bayesian_step_never_blocks_the_direct_call(monkeypatch):
    calls = _spy_bayes(monkeypatch)
    callback = _LockedCallback()
    pipeline = Pipeline(relaxation_data()).fit("zener", test_mode="relaxation")
    pipeline.fit_bayesian(
        gamma_0=np.array([0.1, 0.2]), progress_callback=callback, **KW
    )
    assert calls[-1][1]["progress_callback"] is callback
    assert list(pipeline.steps[-1][2]["inputs"]["gamma_0"]) == [0.1, 0.2]


@pytest.mark.parametrize(
    "alias", ["stress", "sigma", "stress_0", "sigma_applied", "stress_target"]
)
def test_epm_stress_alias_gives_the_replay_the_direct_calls_stress(monkeypatch, alias):
    """EPM resolves the stress aliases itself, before core sees the kwargs; the
    step must record them or the replay falls back to the 1.0 default."""
    from types import SimpleNamespace

    from rheojax.core.base import BaseModel
    from rheojax.models import LatticeEPM

    sampler = []  # (kwargs, stress EPM resolved) at the sampler boundary

    def sample(self, _x, _y, **k):
        sampler.append((dict(k), self._cached_stress))
        return SimpleNamespace(diagnostics={})

    monkeypatch.setattr(BaseModel, "fit_bayesian", sample)
    pipeline = Pipeline(_creep_data()).fit_bayesian(
        LatticeEPM(L=8, dt=0.1), test_mode="creep", **{alias: 7.5}, **KW
    )
    assert sampler[-1][1] == 7.5  # the direct call
    sampler.clear()

    # replay, sampler: the implicit fit succeeds (stubbed), EPM then resolves
    monkeypatch.setattr(
        LatticeEPM, "fit", lambda self, *_a, **_k: setattr(self, "fitted_", True)
    )
    monkeypatch.setattr(LatticeEPM, "predict", lambda _s, x, **_k: np.zeros(len(x)))
    _run_template(monkeypatch, pipeline.steps, _creep_data())
    assert sampler[-1][1] == 7.5

    # replay, implicit fit: real input resolution up to the objective
    monkeypatch.undo()
    resolved = []
    original = LatticeEPM.fit

    def fit(self, *a, **k):
        resolved.append(self)
        return original(self, *a, **k)

    def objective(*_a, **_k):
        raise _Reached("objective reached")

    monkeypatch.setattr(LatticeEPM, "fit", fit)
    monkeypatch.setattr(
        "rheojax.utils.optimization.create_least_squares_objective", objective
    )
    with pytest.raises(_Reached):
        _run_template(monkeypatch, pipeline.steps, _creep_data())
    assert resolved[-1]._cached_stress == 7.5


def test_reused_implicit_fit_keeps_the_files_mode_for_every_bayesian_step(
    monkeypatch,
):
    """Two Bayesian-only steps on one model, each recorded as creep, on a
    relaxation file: the second reuses the first's implicit fit and must not
    switch to the recorded mode that the first one gave way to."""
    calls = _spy_bayes(monkeypatch)
    model = Zener()
    steps = [
        ("fit_bayesian", model, {"num_samples": 5, "test_mode": "creep"}),
        ("fit_bayesian", model, {"num_samples": 5, "test_mode": "creep"}),
    ]
    _run_template(monkeypatch, steps, relaxation_data())
    assert [k["test_mode"] for _, k in calls] == ["relaxation", "relaxation"]


def test_optimizer_options_saved_on_the_template_reach_the_implicit_fits_optimizer(
    monkeypatch,
):
    """The shared NLSQ path's own options (workflow, fallback, ...) are solver
    options, not experiment inputs: they survive; a stress does not."""
    seen = {}

    def optimizer(_objective, _parameters, **k):
        seen.update(k)
        raise _Reached("optimizer reached")

    monkeypatch.setattr("rheojax.utils.optimization.nlsq_optimize", optimizer)
    model = Zener()
    model._last_fit_kwargs = {
        "workflow": "auto_global",
        "fallback": True,
        "auto_bounds": True,
        "stability": "check",
        "compute_diagnostics": True,
        "compute_covariance": False,
        "gamma_0": 0.3,
    }
    steps = [("fit_bayesian", model, {"num_samples": 5})]
    with pytest.raises(_Reached):
        _run_template(monkeypatch, steps, relaxation_data())
    assert seen["workflow"] == "auto_global"
    assert seen["fallback"] is True
    assert seen["auto_bounds"] is True
    assert seen["stability"] == "check"
    assert seen["compute_diagnostics"] is True
    assert seen["compute_covariance"] is False
    assert "gamma_0" not in seen


# --- final review, round 6 -----------------------------------------------------


def _two_field_callable():
    from typing import NamedTuple

    class Hook(NamedTuple):  # a tuple subclass that cannot be rebuilt from one iterable
        label: str
        sink: list

        def __call__(self, *_a, **_k):
            self.sink.append(1)

    return Hook("progress", [])


def _self_containing_callable():
    class Hook(list):
        def __call__(self, *_a, **_k):
            self.append(1)

    hook = Hook()
    hook.append(hook)  # contains itself
    return hook


@pytest.mark.parametrize(
    "make", [_two_field_callable, _self_containing_callable], ids=["namedtuple", "self"]
)
def test_unusual_callables_still_reach_the_optimizer_through_pipeline_fit(
    monkeypatch, make
):
    """Recording a step must not reject a kwarg the direct call accepts."""
    seen = []
    original = Zener.fit

    def fit(self, x, y, **k):
        seen.append(k.get("callback"))
        k.pop("callback", None)
        return original(self, x, y, **k)

    monkeypatch.setattr(Zener, "fit", fit)
    hook = make()
    pipeline = Pipeline(relaxation_data()).fit(
        "zener", test_mode="relaxation", callback=hook, extra=[hook]
    )
    assert seen == [hook]  # the direct call gets the caller's own object
    assert "callback" in pipeline.steps[-1][2]  # recording did not reject it


def test_snapshot_falls_back_per_value_and_survives_a_cycle():
    from rheojax.pipeline.base import _snapshot

    cyclic: list = []
    cyclic.append(cyclic)  # not callable, contains itself
    out = _snapshot({"a": np.arange(3), "cycle": cyclic, "hook": _two_field_callable()})
    assert out["a"].tolist() == [0, 1, 2]
    assert out["cycle"] is not None


def test_generalized_maxwell_fit_controls_saved_on_the_template_reach_the_implicit_fit(
    monkeypatch,
):
    """``optimization_factor=None`` (keep every mode) is a solver control: dropping
    it would re-enable mode reduction at the 1.5 default. Same for the ITT-MCT
    ODE backend and the MLIKH warm-start switch; a stress still does not pass."""
    from rheojax.models import GeneralizedMaxwell

    saved = {
        "optimization_factor": None,
        "use_diffrax": False,
        "mikh_warmstart": True,
        "sigma_applied": 3.0,
    }
    seen = _implicit_fit_kwargs(
        monkeypatch, GeneralizedMaxwell, saved, relaxation_data()
    )
    assert seen == {
        "optimization_factor": None,
        "use_diffrax": False,
        "mikh_warmstart": True,
        "test_mode": "relaxation",
    }


# --- final review, round 7 -----------------------------------------------------


class _Interpolant(list):
    """A list of numeric samples that is also callable (interpolates them)."""

    def __call__(self, t):
        return float(np.interp(t, np.arange(len(self)), self))


def test_callable_container_of_samples_is_copied_not_kept_by_reference():
    from rheojax.pipeline.base import _fit_step_options

    strain = _Interpolant([0.002, 0.004, 0.006])
    options = _fit_step_options({"strain": strain})
    strain[0] = 7.0  # the caller edits its samples after the step was recorded
    assert list(options["strain"]) == [0.002, 0.004, 0.006]
    assert options["strain"] is not strain


class _RaisingDeepcopy:
    def __deepcopy__(self, _memo):
        raise RuntimeError("no copy")


def _odd_values():
    from collections import namedtuple

    Pair = namedtuple("Pair", "a b")
    cyclic: list = []
    cyclic.append(cyclic)
    return {
        "function": np.sin,
        "lambda": lambda x: x,
        "data list": [1.0, [2.0, 3.0]],
        "nested arrays": {"a": np.arange(3.0), "b": {"c": np.eye(2)}},
        "namedtuple": Pair(1, np.arange(2)),
        "callable list": _Interpolant([1.0, 2.0]),
        "cycle": cyclic,
        "raising deepcopy": _RaisingDeepcopy(),
        "lock inside": {"lock": _LockedCallback(), "x": np.arange(2)},
    }


@pytest.mark.parametrize("name", list(_odd_values()))
def test_snapshot_never_raises_and_equals_the_deepcopy_when_one_exists(name):
    import copy

    from rheojax.pipeline.base import _snapshot

    value = _odd_values()[name]
    out = _snapshot(value)  # never raises
    try:
        expected = copy.deepcopy(value)
    except Exception:  # noqa: BLE001 - no deepcopy: only "does not raise" applies
        return

    def same(a, b, seen=()):
        if id(a) in seen:
            return True
        seen = (*seen, id(a))
        if isinstance(a, np.ndarray):
            return isinstance(b, np.ndarray) and np.array_equal(a, b)
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(same(a[k], b[k], seen) for k in a)
        if isinstance(a, (list, tuple)):
            return len(a) == len(b) and all(same(x, y, seen) for x, y in zip(a, b))
        return a == b or type(a) is type(b)

    assert same(out, expected)


# --- PR review fixes -------------------------------------------------------


@pytest.mark.parametrize(
    "bad", [{"warm_start": "false"}, {"warm_start": 1}, {"fit_check": "bogus"}]
)
@pytest.mark.parametrize("cls_name", ["Pipeline", "BayesianPipeline"])
def test_pipelines_reject_bad_options_before_any_state(cls_name, bad, monkeypatch):
    from rheojax.pipeline import BayesianPipeline

    cls = {"Pipeline": Pipeline, "BayesianPipeline": BayesianPipeline}[cls_name]
    called = []
    monkeypatch.setattr(Zener, "fit_bayesian", lambda *a, **k: called.append(k))
    pipeline = cls(relaxation_data())
    if cls is BayesianPipeline:
        pipeline.fit_nlsq("zener")
        n_steps = len(pipeline.steps)
        with pytest.raises(ValueError, match="fit_check|warm_start"):
            pipeline.fit_bayesian(**bad, **KW)
    else:
        n_steps = 0
        with pytest.raises(ValueError, match="fit_check|warm_start"):
            pipeline.fit_bayesian(model="zener", **bad, **KW)
    assert called == []
    assert len(pipeline.steps) == n_steps


def test_yaml_bad_warm_start_is_rejected(in_tmp_yaml):
    from rheojax.cli._yaml_schema import load_config, validate_config

    with pytest.raises(ValueError, match="warm_start must be a bool"):
        validate_config(load_config(in_tmp_yaml))


@pytest.fixture
def in_tmp_yaml(tmp_path):
    import yaml

    cfg = {
        "version": "1",
        "name": "bad warm start",
        "steps": [
            {"type": "load", "file": "relax.csv", "x_col": "t", "y_col": "G"},
            {"type": "fit", "model": "zener"},
            {"type": "bayesian", "warm_start": "false"},
        ],
    }
    path = tmp_path / "pipeline.yaml"
    path.write_text(yaml.safe_dump(cfg))
    (tmp_path / "relax.csv").write_text("t,G\n1,1\n2,1\n")
    return path


def test_batch_failed_second_bayesian_step_leaves_no_stale_verdict(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    def fake(_self, _x, _y, **k):
        if k.get("likelihood_space") == "bogus":
            raise ValueError("bad likelihood_space")
        return SimpleNamespace(
            fit_check=SimpleNamespace(status="suspect", reason="far start")
        )

    monkeypatch.setattr(Zener, "fit_bayesian", fake)
    model = Zener()
    model._last_fit_kwargs = {"test_mode": "relaxation"}
    template = Pipeline(relaxation_data())
    template.steps = [
        ("fit", model),
        ("fit_bayesian", model, {"fit_check": "warn"}),
        ("fit_bayesian", model, {"likelihood_space": "bogus"}),
    ]
    clones = []
    clone = BatchPipeline._clone_pipeline
    monkeypatch.setattr(
        BatchPipeline,
        "_clone_pipeline",
        lambda self, p: clones.append(clone(self, p)) or clones[-1],
    )
    batch = replay(template, write_csvs(tmp_path, ["a"]))
    ((_, _, metrics),) = batch.results
    (pipeline,) = clones
    assert metrics["bayesian_replay_failed"] is True
    assert "bayesian_completed" not in metrics
    assert "fit_check_status" not in metrics
    assert pipeline._last_bayesian_result is None


def _check_error(label):
    return FitCheckError(label, object(), {})


def test_builder_attaches_held_fit_check_error_to_a_later_failure(monkeypatch):
    from rheojax.pipeline import PipelineBuilder

    def raising_fit_bayesian(_self, **_k):
        raise _check_error("first check failed")

    def failing_export(_self, *_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(Pipeline, "fit_bayesian", raising_fit_bayesian)
    monkeypatch.setattr(Pipeline, "export", failing_export)
    builder = PipelineBuilder()
    builder.steps = [
        ("bayesian", {"fit_check": "raise"}),
        ("export", {"output_path": "x"}),
    ]
    with pytest.raises(OSError, match="disk full") as info:
        builder._execute_steps(Pipeline())
    assert any("first check failed" in n for n in info.value.__notes__)


def test_builder_keeps_the_first_of_two_fit_check_errors(monkeypatch):
    from rheojax.pipeline import PipelineBuilder

    errors = iter([_check_error("first"), _check_error("second")])

    def raising_fit_bayesian(_self, **_k):
        raise next(errors)

    monkeypatch.setattr(Pipeline, "fit_bayesian", raising_fit_bayesian)
    builder = PipelineBuilder()
    builder.steps = [("bayesian", {}), ("bayesian", {})]
    with pytest.raises(FitCheckError, match="first") as info:
        builder._execute_steps(Pipeline())
    assert any("second" in n for n in info.value.__notes__)


class _WarmDefaultTrue(Zener):
    """A model whose own ``fit_bayesian`` default is ``warm_start=True``."""

    seen: list = []

    def fit_bayesian(self, X, y, warm_start=True, **kwargs):  # noqa: N803
        from types import SimpleNamespace

        type(self).seen.append(warm_start)
        return SimpleNamespace(diagnostics={}, num_samples=1, num_chains=1)


@pytest.mark.parametrize(
    ("given", "reaches_model", "recorded"),
    [
        (None, True, None),  # not chosen: the model's own default applies
        (True, True, True),
        (False, False, False),  # explicit False must not be lost
    ],
)
def test_bayesian_pipeline_warm_start_is_forwarded_as_given(
    given, reaches_model, recorded
):
    from rheojax.pipeline import BayesianPipeline

    _WarmDefaultTrue.seen = []
    pipeline = BayesianPipeline(relaxation_data())
    pipeline._last_model = _WarmDefaultTrue()
    kwargs = {} if given is None else {"warm_start": given}
    pipeline.fit_bayesian(num_samples=10, num_warmup=10, num_chains=1, **kwargs)
    assert _WarmDefaultTrue.seen == [reaches_model]
    options = pipeline.steps[-1][2]
    assert options.get("model_warm_start") is recorded
    assert "warm_start" not in options


def test_batch_replays_an_explicit_bayesian_pipeline_warm_start(tmp_path):
    _WarmDefaultTrue.seen = []
    model = _WarmDefaultTrue()
    model._last_fit_kwargs = {"test_mode": "relaxation"}
    template = Pipeline(relaxation_data())
    template.steps = [
        ("fit", model),
        ("fit_bayesian", model, {"model_warm_start": False}),
    ]
    replay(template, write_csvs(tmp_path, ["a"]))
    assert _WarmDefaultTrue.seen == [False]
