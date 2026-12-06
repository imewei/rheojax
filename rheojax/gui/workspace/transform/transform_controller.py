from __future__ import annotations

from PySide6.QtCore import QEventLoop, QThreadPool

from rheojax.core.registry import TransformRegistry
from rheojax.gui.foundation.invalidation import (
    _TRANSFORM_CASCADE,
    _TRANSFORM_CLEAR,
    register_step,
)
from rheojax.gui.foundation.state import AppState
from rheojax.gui.jobs.cancellation import CancellationToken
from rheojax.gui.jobs.transform_worker import TransformWorker
from rheojax.gui.workspace.controller import Step, TransformController
from rheojax.gui.workspace.transform.slots_spec import transform_slots
from rheojax.gui.workspace.transform.step1_pick import TransformPickStep
from rheojax.gui.workspace.transform.step2_slots import SlotsStep
from rheojax.gui.workspace.transform.step3_run import RunStep
from rheojax.gui.workspace.transform.step4_visualize import TransformVisualizeStep
from rheojax.gui.workspace.transform.step5_export import TransformExportStep

_DOMAIN_CHANGING = {"spectral", "decomposition"}


def _resolve_slot_data(library, transform_key, slots):
    """Resolve filled slot ids to RheoData payloads, in transform_slots() order.

    Single slot -> one RheoData. is_list slot -> list[RheoData]. Multiple
    (typed-pair) slots -> list[RheoData] in spec order (matches cox_merz's
    positional [oscillation, flow_curve] expectation).
    """
    specs = transform_slots(transform_key)
    if len(specs) == 1 and not specs[0].is_list:
        return library.load_payload(slots[specs[0].name])
    if len(specs) == 1 and specs[0].is_list:
        return [library.load_payload(i) for i in slots[specs[0].name]]
    return [library.load_payload(slots[s.name]) for s in specs]


def _is_same_domain(transform_key: str) -> bool:
    info = TransformRegistry.get_info(transform_key)
    if info is None:
        return True  # unrecognized key -> conservative default, preserve type
    category = str(info.transform_type).split(".")[-1].lower()
    return category not in _DOMAIN_CHANGING


def infer_output_protocol(library, transform_key, slots) -> str:
    """Same-domain transforms (superposition/processing/analysis) plausibly
    keep the input's protocol type; domain-changing transforms (spectral/
    decomposition), and any case where the input protocol can't be resolved,
    get "" (empty string, never None), matching the design spec's own
    documented fallback: such outputs are "stored but not offered to typed
    Fit slots" (design §7) -- `""` never equality-matches a real protocol
    string in `DatasetLibrary.datasets_of_type()`, so it's excluded from
    typed Fit slots while still being a valid, storable `DatasetRef`.
    Per-transform-exact output typing (e.g. does prony_conversion's spectrum
    count as "relaxation"?) is a refinement left for a follow-up once each of
    the 14 transforms' real output domain is confirmed -- this default only
    ever *under*-offers a derived dataset to Fit, never mis-tags one.
    """
    if not _is_same_domain(transform_key):
        return ""
    specs = transform_slots(transform_key)
    if not specs:
        return ""
    first = slots.get(specs[0].name)
    if isinstance(first, list):
        first = first[0] if first else None
    if not first:
        return ""
    try:
        return library.get(first).protocol_type
    except KeyError:
        # Input dataset removed while the run was in flight.
        return ""


_TRANSFORM_JOB_SUFFIX = ":transform"


def _input_job_keys(slots) -> list[str]:
    """active_jobs keys, one per input dataset id, as "<id>:transform" so
    window.py's delete guard (matches "<id>:" prefixes) sees the run."""
    ids: list[str] = []
    for v in slots.values():
        ids.extend(v if isinstance(v, list) else [v])
    return [f"{i}{_TRANSFORM_JOB_SUFFIX}" for i in ids if isinstance(i, str) and i]


def _make_run_fn(library, active_jobs=None):
    def _run(transform_key, slots, config):
        # Snapshot slots up front: the caller's dict is the live, mutable
        # FitState/TransformState.slots object, and loop.exec() below pumps
        # GUI events (including the Slots step, still interactive) while
        # this run is in flight. Reading the live dict again after the wait
        # (e.g. for protocol_type) could see a different selection than the
        # one `data` was actually resolved from.
        slots = dict(slots)
        # Same reasoning as the slots snapshot above: config is the live,
        # mutable TransformState.config dict, and step2_slots.py's
        # _on_params_changed() mutates it in place from the GUI thread while
        # loop.exec() below pumps events. Without a copy, TransformWorker
        # (and TransformService.apply_transform()'s multiple params.get()
        # reads + the later provenance record) can observe a dict changing
        # mid-run -- a single run silently computing with an inconsistent
        # mix of pre-/post-edit parameter values.
        config = dict(config)
        data = _resolve_slot_data(library, transform_key, slots)
        # A real, cancellable token registered in active_jobs -- mirrors
        # fit_controller.py's _make_fit_fn/_make_sample_fn. Without this,
        # window.py's _maybe_confirm_active_jobs (Close/New/Open) and
        # _blocked_by_active_jobs (Save) never see a Transform run as
        # "active" (active_jobs.by_id stayed empty for this mode), so they
        # would rebuild/replace the workspace's AppState -- discarding the
        # very `library`/TransformState this closure still writes into --
        # while the run is still in flight, or let Save race a torn
        # snapshot against it.
        job_keys = _input_job_keys(slots) or ["transform"]
        cancel_token = CancellationToken(job_id=job_keys[0])
        worker = TransformWorker(
            transform_key, data, params=config, cancel_token=cancel_token
        )
        if active_jobs is not None:
            for key in job_keys:
                active_jobs.by_id[key] = {
                    "status": "running",
                    "worker": cancel_token,
                }
        loop = QEventLoop()
        outcome: dict = {}

        def _on_completed(tr):
            outcome["result"] = tr
            loop.quit()

        def _on_failed(msg):
            outcome["error"] = msg
            loop.quit()

        def _on_cancelled():
            outcome["cancelled"] = True
            loop.quit()

        worker.signals.completed.connect(_on_completed)
        worker.signals.failed.connect(_on_failed)
        worker.signals.cancelled.connect(_on_cancelled)
        QThreadPool.globalInstance().start(worker)
        try:
            loop.exec()
        finally:
            if active_jobs is not None:
                for key in job_keys:
                    active_jobs.by_id.pop(key, None)

        if "error" in outcome:
            raise RuntimeError(outcome["error"])
        if outcome.get("cancelled"):
            raise RuntimeError("Transform cancelled")

        tr = outcome["result"]
        return {
            # step4_visualize.py's "Input vs output" overlay tab reads
            # payload["input"] via _xy() (tolerant of the list shape from
            # is_list/typed-pair slots -- it just returns None for those,
            # same as a missing key). `data` is already resolved above;
            # without this the Input trace was silently never plotted.
            "input": data,
            "output": tr.data,
            "result": tr.extras,
            "protocol_type": infer_output_protocol(library, transform_key, slots),
        }

    return _run


def build_transform_controller(app_state: AppState):
    st = app_state.transform
    bodies = [
        TransformPickStep(st),
        SlotsStep(st, app_state.library),
        RunStep(st, run_fn=_make_run_fn(app_state.library, app_state.active_jobs)),
        TransformVisualizeStep(st),
        TransformExportStep(st, app_state.library, app_state.active_jobs),
    ]
    validators = [
        lambda b=bodies[0]: b.is_ready(),
        lambda b=bodies[1]: b.is_ready(),
        lambda b=bodies[2]: b.is_ready(),
        lambda: True,  # Visualize is read-only
        lambda: True,  # Export just saves/writes
    ]
    steps = [
        Step(
            id=TransformController.STEP_IDS[i],
            title=TransformController.STEP_IDS[i],
            is_ready=getattr(bodies[i], "is_ready", lambda: True),
            validate=validators[i],
        )
        for i in range(len(bodies))
    ]
    ctl = TransformController(steps)

    pick_body, slots_body, run_body = bodies[0], bodies[1], bodies[2]

    # Downstream refresh that must observe cascaded/relocked state, not the
    # stale pre-edit state -- register_step connects cascade before this, in
    # that fixed order (mirrors fit_controller.py's identical guarantee).
    pick_downstream = [
        fn for fn in (getattr(slots_body, "refresh", None),) if fn is not None
    ]

    register_step(
        pick_body,
        "edited",
        lambda: ctl.on_edit(0),
        changed="transform_key",
        live_state=app_state.transform,
        cascade_table=_TRANSFORM_CASCADE,
        clear_table=_TRANSFORM_CLEAR,
        downstream=pick_downstream,
    )
    register_step(
        slots_body,
        "edited",
        lambda: ctl.on_edit(1),
        changed="slots",
        live_state=app_state.transform,
        cascade_table=_TRANSFORM_CASCADE,
        clear_table=_TRANSFORM_CLEAR,
    )
    register_step(run_body, "edited", lambda: ctl.on_edit(2))

    # Wire Run finish -> Visualize refresh so the tabs reflect the completed
    # transform_key/result instead of the construction-time (None) state
    # (mirrors fit_controller.py's NutsStep.finished -> VisualizeStep.refresh).
    run_body, visualize_body = bodies[2], bodies[3]
    if hasattr(run_body, "finished") and hasattr(visualize_body, "refresh"):
        run_body.finished.connect(visualize_body.refresh)

    return ctl, bodies
