from __future__ import annotations

import math
import time
from collections.abc import Callable

import numpy as np
from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from rheojax.gui.foundation.metrics import worst_chain_bfmi
from rheojax.gui.foundation.priors import (
    adapt_prior,
    drop_unedited_model_priors,
    map_centered_priors,
    numpyro_priors_for_editor,
)
from rheojax.gui.foundation.state import FitState
from rheojax.gui.jobs.cancellation import CancellationError
from rheojax.gui.utils.layout_helpers import set_panel_margins
from rheojax.gui.widgets.priors_editor import PriorsEditor
from rheojax.logging import get_logger

logger = get_logger(__name__)

_R_HAT_THRESHOLD = 1.05
_ESS_MIN = 400
_BFMI_MIN = 0.3


def _diagnostics_verdict(nuts_result: dict) -> dict:
    """Summarize NUTS convergence diagnostics into a pass/fail verdict.

    Per the design (Step 4), this never blocks progress -- callers only use
    it to flag a warning badge; NutsStep.is_ready() ignores it entirely.
    """
    reasons: list[str] = []
    num_chains = nuts_result.get("num_chains")
    single_chain = num_chains is not None and int(num_chains) < 2
    if single_chain:
        # Between-chain R-hat does not exist for one chain; this is not a
        # "too high" value, so report it as unavailable once.
        reasons.append("r_hat unavailable (single chain)")
    for name, r_hat in (nuts_result.get("r_hat") or {}).items():
        if r_hat is None or single_chain:
            continue
        # `nan > threshold` is always False in Python, so a degenerate chain
        # (e.g. zero-variance) whose az.rhat() legitimately returns NaN would
        # otherwise silently read as "converged" instead of "unverifiable".
        if isinstance(r_hat, float) and math.isnan(r_hat):
            reasons.append(f"r_hat unavailable for {name}")
        elif r_hat > _R_HAT_THRESHOLD:
            reasons.append(f"r_hat too high for {name}")
    for name, ess in (nuts_result.get("ess") or {}).items():
        if ess is None:
            continue
        if (isinstance(ess, float) and math.isnan(ess)) or ess < _ESS_MIN:
            reasons.append(f"ESS too low for {name}")
    sample_stats = nuts_result.get("sample_stats") or {}
    # Prefer run_bayesian_isolated's own worst-chain "bfmi"; only recompute
    # from the energy array (worst chain; a flat vector is split by
    # num_chains) when that top-level key is absent, e.g. in standalone/
    # unit-test callers.
    top_level_bfmi = nuts_result.get("bfmi")
    if top_level_bfmi is not None:
        if isinstance(top_level_bfmi, float) and math.isnan(top_level_bfmi):
            # subprocess_bayesian.run_bayesian_isolated() sets bfmi=nan when
            # the ArviZ InferenceData had no "energy" sample_stat to compute
            # it from -- that's a genuinely unverifiable diagnostic, not a
            # passing one; `nan < _BFMI_MIN` is always False in Python, which
            # would otherwise silently report "converged".
            reasons.append("BFMI unavailable (energy stat missing)")
        elif top_level_bfmi < _BFMI_MIN:
            reasons.append("BFMI too low")
    else:
        energy = sample_stats.get("energy")
        if energy is not None and len(energy) > 0:
            b = worst_chain_bfmi(energy, nuts_result.get("num_chains"))
            if math.isnan(b):
                reasons.append("BFMI unavailable (chain structure unknown)")
            elif b < _BFMI_MIN:
                reasons.append("BFMI too low")
    # Prefer run_bayesian_isolated's own top-level "divergences" count --
    # it comes straight from mcmc.get_extra_fields() (BayesianService's
    # get_diagnostics()), independent of ArviZ InferenceData conversion.
    # sample_stats["diverging"] only exists when result.to_inference_data()
    # succeeded (bayesian_service.py wraps that call in a try/except with a
    # None fallback); when it fails, sample_stats comes back {} and the
    # fallback path below would wrongly report zero divergences even though
    # the authoritative count is sitting unused right here.
    top_level_divergences = nuts_result.get("divergences")
    if top_level_divergences is not None:
        n_divergences = int(top_level_divergences)
    else:
        diverging = sample_stats.get("diverging")
        # diverging may be a flat list (test fixtures), or a real (num_chains,
        # num_samples) NumPy array from ArviZ sample_stats -- `sum(1 for d in
        # ... if d)` would iterate chain rows and raise ValueError on the
        # multi-element truthiness check. np.asarray(...).sum() counts True
        # entries correctly regardless of dimensionality.
        n_divergences = int(np.asarray(diverging).sum()) if diverging is not None else 0
    if n_divergences:
        reasons.append(f"{n_divergences} divergent transitions")
    if nuts_result.get("diagnostics_valid") is False and not reasons:
        # Core could not validate every diagnostic (or BFMI fell below its
        # threshold); never report that as converged.
        reasons.append("diagnostics could not be validated")
    return {
        "converged": not reasons,
        "reasons": reasons,
    }


def _default_sample_fn(priors, init, config):
    # NOTE: The real implementation must:
    # 1. Load RheoData from the library (pass library to NutsStep at build time)
    # 2. Construct BayesianWorker(model_name, data, priors=priors, warm_start=init,
    #    target_accept=config.get("target_accept", 0.8), ...) — see bayesian_worker.py
    # 3. Run via a QThread, not synchronously on the GUI thread.
    # Tests inject a fake lambda instead; wire the real default in build_fit_controller.
    raise NotImplementedError(
        "Wire _default_sample_fn via build_fit_controller; inject fake for tests"
    )


class NutsStep(QWidget):
    edited = Signal()
    # Prior/sampler-setting edits configure the NEXT run; they must mark the
    # project dirty (window.py's generic hasattr(body, "config_edited") wiring)
    # without `edited`'s nuts_result cascade -- see NlsqStep.config_edited.
    config_edited = Signal()
    finished = Signal()

    def __init__(
        self,
        state: FitState,
        sample_fn: Callable | None = None,
        active_jobs=None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._state = state
        self._sample_fn = sample_fn or _default_sample_fn
        self._active_jobs = active_jobs
        self._current_job_id: str | None = None
        self._skipped = False
        self._banner = QLabel("⚡ warm-started from NLSQ MAP", self)
        self._banner.setAccessibleName("Warm-started from NLSQ MAP")
        self._priors_editor = PriorsEditor(self)
        # state.nuts_config.priors holds only priors the user edited; an empty
        # dict means "use the NLSQ-MAP suggestion". Restore them on reopen.
        # With no stored edits but an NLSQ result (e.g. a reopened project),
        # show the suggestion in the editor; it is display-only here and is not
        # written to nuts_config.priors, so "no edits" stays distinguishable.
        # Applied rows (nuts_config.priors) overlay the suggestion rows.
        initial = {
            **(
                self.suggested_priors()
                if (self._state.nlsq_result or {}).get("params")
                else {}
            ),
            **self._state.nuts_config.priors,
        }
        self._seeded: dict[str, dict] = {}
        if initial:
            self._seed_editor(initial)
        self._priors_editor.prior_changed.connect(self._on_prior_changed)
        self._priors_editor.priors_reset.connect(self._on_priors_reset)

        # Sampler settings (previously hardcoded in fit_controller.py's
        # _make_sample_fn with no UI to change them). Initial values and
        # live edits both go through state.nuts_config -- previously a
        # fully-unused FitState field with its own copy of these same
        # defaults (num_warmup=500/num_samples=1000/num_chains=4/seed=0/
        # target_accept=0.8) that nothing ever read or wrote.
        nuts_cfg = self._state.nuts_config
        self._warmup = QSpinBox(self)
        self._warmup.setRange(50, 100_000)
        self._warmup.setValue(nuts_cfg.num_warmup)
        self._warmup.setAccessibleName("Warmup steps")
        self._samples = QSpinBox(self)
        self._samples.setRange(50, 100_000)
        self._samples.setValue(nuts_cfg.num_samples)
        self._samples.setAccessibleName("Number of samples")
        self._chains = QSpinBox(self)
        self._chains.setRange(1, 16)
        self._chains.setValue(nuts_cfg.num_chains)
        self._chains.setAccessibleName("Number of chains")
        settings_form = QFormLayout()
        settings_form.addRow("Warmup:", self._warmup)
        settings_form.addRow("Samples:", self._samples)
        settings_form.addRow("Chains:", self._chains)

        # Seed/target-accept/max-tree-depth are changed far less often than
        # warmup/samples/chains -- tucked behind a "⚙ Sampler Options" dialog,
        # mirroring step3_nlsq.py's identical "⚙ Fit Options" progressive-
        # disclosure pattern instead of showing all 6 settings flat. The
        # dialog and its widgets are built once up front (not lazily per
        # click, unlike FittingOptionsDialog) so self._seed/_target/
        # _max_tree_depth stay live, directly-settable attributes for
        # existing callers/tests that drive them without ever opening the
        # dialog.
        self._seed = QSpinBox(self)
        self._seed.setRange(0, 2**31 - 1)
        self._seed.setValue(nuts_cfg.seed)
        self._seed.setAccessibleName("Random seed")
        self._target = QDoubleSpinBox(self)
        self._target.setRange(0.5, 0.999)
        self._target.setValue(nuts_cfg.target_accept)
        self._target.setAccessibleName("Target acceptance rate")
        self._max_tree_depth = QSpinBox(self)
        # 0 means "unset" -- library default (10) applies; see run()/_make_sample_fn.
        self._max_tree_depth.setRange(0, 20)
        self._max_tree_depth.setValue(nuts_cfg.max_tree_depth or 0)
        self._max_tree_depth.setSpecialValueText("default")
        self._max_tree_depth.setAccessibleName("Max tree depth")
        self._sampler_dialog = QDialog(self)
        self._sampler_dialog.setWindowTitle("Sampler Options")
        dialog_form = QFormLayout()
        dialog_form.addRow("Seed:", self._seed)
        dialog_form.addRow("Target accept:", self._target)
        dialog_form.addRow("Max tree depth:", self._max_tree_depth)
        dialog_buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        dialog_buttons.rejected.connect(self._sampler_dialog.reject)
        dialog_buttons.accepted.connect(self._sampler_dialog.accept)
        dialog_layout = QVBoxLayout(self._sampler_dialog)
        dialog_layout.addLayout(dialog_form)
        dialog_layout.addWidget(dialog_buttons)
        self._options_btn = QPushButton("⚙ Sampler Options", self)
        self._options_btn.setAccessibleName("Sampler Options")
        self._options_btn.clicked.connect(self._sampler_dialog.exec)

        self._skip_btn = QPushButton("Skip NUTS", self)
        self._run_btn = QPushButton("▶ Sample", self)
        self._run_btn.setAccessibleName("Sample")
        # Only path to stop a running NUTS sample used to be Close/New/Open's
        # heavyweight "Jobs Running -- Cancel them and continue?" dialog.
        # This reuses the same active_jobs "worker" token + CancelWorkerRunnable
        # that dialog already dispatches, just from a direct per-step button.
        self._cancel_btn = QPushButton("Cancel", self)
        self._cancel_btn.setVisible(False)
        self._cancel_btn.clicked.connect(self._on_cancel_clicked)
        # NUTS is inherently slow (minutes, not seconds) and previously gave
        # no feedback beyond a disabled button -- run_bayesian_isolated has
        # no reliable per-iteration percent (NumPyro NUTS doesn't support a
        # progress callback the way NLSQ does), so indeterminate + elapsed
        # time is the honest fix rather than a fake percentage. In-body
        # feedback next to Cancel matters even more here than for NLSQ,
        # since NUTS runs are the app's longest.
        self._progress_bar = QProgressBar(self)
        self._progress_bar.setRange(0, 0)  # indeterminate/busy
        self._progress_bar.setVisible(False)
        self._elapsed_label = QLabel("", self)
        self._elapsed_label.setVisible(False)
        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(1000)
        self._elapsed_timer.timeout.connect(self._on_elapsed_tick)
        self._run_start_time = 0.0
        self._result = QLabel("", self)
        lay = QVBoxLayout(self)
        set_panel_margins(lay)
        lay.addWidget(self._banner)
        lay.addWidget(self._priors_editor)
        lay.addLayout(settings_form)
        lay.addWidget(self._options_btn)
        for w in (
            self._skip_btn,
            self._run_btn,
            self._cancel_btn,
            self._progress_bar,
            self._elapsed_label,
            self._result,
        ):
            lay.addWidget(w)
        lay.addStretch()  # see step1_protocol_model.py's addStretch() comment
        # Explicit tab order for the settings form. Qt's default (inferred
        # from construction order) already matches the visual layout above
        # today -- this pins that against silently drifting the next time
        # a field is added or reordered, rather than fixing a live bug.
        self.setTabOrder(self._warmup, self._samples)
        self.setTabOrder(self._samples, self._chains)
        self.setTabOrder(self._chains, self._options_btn)
        self.setTabOrder(self._options_btn, self._skip_btn)
        self.setTabOrder(self._skip_btn, self._run_btn)
        # _seed/_target/_max_tree_depth live in self._sampler_dialog (a
        # separate top-level window, since dialog_form was added to
        # dialog_layout), not in self -- setTabOrder requires both widgets
        # share a window, so these pairs can't cross into self's chain
        # above (the receiver below is cosmetic; Qt keys off the args).
        self._sampler_dialog.setTabOrder(self._seed, self._target)
        self._sampler_dialog.setTabOrder(self._target, self._max_tree_depth)
        self._skip_btn.clicked.connect(self.skip)
        self._run_btn.clicked.connect(self._on_sample_clicked)
        for spin in (
            self._warmup,
            self._samples,
            self._chains,
            self._seed,
            self._max_tree_depth,
        ):
            spin.valueChanged.connect(self._on_settings_changed)
        self._target.valueChanged.connect(self._on_settings_changed)

    def _on_elapsed_tick(self) -> None:
        elapsed = time.monotonic() - self._run_start_time
        self._elapsed_label.setText(f"Sampling... ({elapsed:.0f}s elapsed)")

    def _on_settings_changed(self, *_args: object) -> None:
        cfg = self._state.nuts_config
        cfg.num_warmup = self._warmup.value()
        cfg.num_samples = self._samples.value()
        cfg.num_chains = self._chains.value()
        cfg.seed = self._seed.value()
        cfg.target_accept = self._target.value()
        cfg.max_tree_depth = self._max_tree_depth.value() or None
        self.config_edited.emit()

    def _seed_editor(self, priors: dict) -> None:
        """Fill the editor with display rows and remember the row objects.

        The editor replaces a row's dict on every Apply and every ``set_prior``,
        so a row whose object is no longer the seeded one was set by the user,
        whatever its value.
        """
        self._priors_editor.load_numpyro_priors(numpyro_priors_for_editor(priors))
        self._seeded = dict(self._priors_editor.get_all_priors())

    def _applied_names(self) -> frozenset[str]:
        """Parameters whose prior the user set (stored, applied or set_prior)."""
        names = set(self._state.nuts_config.priors)
        for name, entry in self._priors_editor.get_all_priors().items():
            if self._seeded.get(name) is not entry:
                names.add(name)
        return frozenset(names)

    def _on_prior_changed(
        self, param: str, dist: str, params: dict, *_args: object
    ) -> None:
        # nuts_config.priors holds exactly the rows the user applied; rows that
        # were only seeded from the suggestion are never recorded here.
        self._state.nuts_config.priors[param] = adapt_prior(
            {"distribution": dist, "params": dict(params)}
        )
        self.config_edited.emit()

    def _on_priors_reset(self) -> None:
        # The editor's own reset puts generic defaults in every row; the
        # meaningful baseline here is the MAP-centred suggestion.
        suggested = self.suggested_priors()
        if suggested:
            self.load_suggested_priors()
        else:
            self._state.nuts_config.priors = self._priors_editor.to_numpyro_priors()
        self.config_edited.emit()

    def _on_cancel_clicked(self) -> None:
        if self._active_jobs is None or self._current_job_id is None:
            return
        # See NlsqStep._on_cancel_clicked's matching comment: uses the job_id
        # captured when THIS run started, not recomputed from live
        # state.data_ref, so a dataset switch mid-run can't make Cancel
        # silently miss the job it's actually trying to stop.
        job = self._active_jobs.by_id.get(self._current_job_id)
        worker = job.get("worker") if job else None
        if worker is None:
            logger.debug(
                "Cancel clicked with no live worker",
                job_id=self._current_job_id,
            )
            return
        from PySide6.QtCore import QThreadPool

        from rheojax.gui.workspace.pipeline.cancel_runnable import (
            CancelWorkerRunnable,
        )

        QThreadPool.globalInstance().start(CancelWorkerRunnable(worker))

    def priors_editor(self) -> PriorsEditor:
        return self._priors_editor

    def suggested_priors(self) -> dict:
        # nlsq_result is a normalized dict (see NlsqStep.run()); key is "params"
        params = (self._state.nlsq_result or {}).get("params", {})
        return map_centered_priors(
            params
        )  # safe: FitResult was normalized to dict in step 3

    def load_suggested_priors(self) -> None:
        """Seed the editable PriorsEditor from the NLSQ MAP estimate.

        A fresh suggestion supersedes earlier user edits, so the stored custom
        priors are cleared (empty means "use the suggestion").
        """
        self._seed_editor(self.suggested_priors())
        self._state.nuts_config.priors = {}

    def clear_priors(self) -> None:
        """Drop priors applied to a model or dataset that has since changed."""
        self._seed_editor({})
        self._state.nuts_config.priors = {}

    def set_target_accept(self, v: float) -> None:
        self._target.setValue(v)

    def skip(self) -> None:
        if not self._run_btn.isEnabled():
            # A run is in flight (see run()'s busy-guard) -- skipping now
            # would set nuts_result=None and emit finished immediately, then
            # the still-running sample_fn would later resume and overwrite
            # nuts_result with the real result plus a second finished
            # emission, silently un-skipping what the user believed was
            # skipped.
            return
        self._skipped = True
        self._state.nuts_result = None
        self.edited.emit()
        self.finished.emit()

    def _on_sample_clicked(self) -> None:
        """Button-only consent gate in front of run().

        NUTS is inherently slow regardless of the configured chains/samples,
        so this always confirms before starting -- kept as a separate
        handler (rather than inside run() itself) so direct/test callers of
        run() are unaffected. ponytail: always-confirm rather than a
        workload-size threshold -- the audit explicitly allows either, and
        there's no calibration data here to turn iteration counts into a
        wall-clock estimate.
        """
        from rheojax.gui.compat import QMessageBox

        warmup, samples, chains = (
            self._warmup.value(),
            self._samples.value(),
            self._chains.value(),
        )
        choice = QMessageBox.question(
            self,
            "Start NUTS sampling?",
            f"This will run {chains} chain(s) x {warmup + samples} "
            f"iterations ({chains * (warmup + samples)} total draws) and "
            "may take a while. Start sampling?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Yes,
        )
        if choice == QMessageBox.StandardButton.Yes:
            self.run()

    def run(self) -> None:
        self._skipped = False
        cfg = {
            "target_accept": self._target.value(),
            "num_warmup": self._warmup.value(),
            "num_samples": self._samples.value(),
            "num_chains": self._chains.value(),
            "seed": self._seed.value(),
            "max_tree_depth": self._max_tree_depth.value() or None,
        }
        warm_start = (self._state.nlsq_result or {}).get("params", {})
        # Build priors from the (possibly user-edited) PriorsEditor; if the editor
        # was never seeded via load_suggested_priors(), it's empty and we fall back
        # to the raw suggested_priors(), matching pre-Task-7 behavior exactly.
        applied = self._state.nuts_config.priors
        # The editor shows what the user sees, so its rows win over the stored copy.
        editor = self._priors_editor.to_numpyro_priors()
        priors = (
            {**applied, **editor}
            if editor
            else {
                **self.suggested_priors(),
                **applied,
            }
        )
        # Rows the user never applied must not override the model's own priors.
        priors = drop_unedited_model_priors(
            priors,
            self._applied_names(),
            self._state.model_key,
            self._state.model_config,
        )
        # Guard against re-entrant clicks: _sample_fn pumps a nested event
        # loop (see fit_controller._run_on_thread) while staying responsive,
        # so both buttons must be disabled for the duration -- otherwise a
        # second Sample click (or a Skip click) mid-run collides with this
        # run on the same active_jobs tracking entry and/or silently
        # overwrites/un-skips nuts_result once one of the two calls
        # completes. Mirrors NlsqStep.run()'s identical guard.
        self._run_btn.setEnabled(False)
        self._skip_btn.setEnabled(False)
        # job_id mirrors fit_controller._make_sample_fn's own
        # f"{data_ref}:nuts" exactly -- see NlsqStep.run()'s matching comment.
        self._current_job_id = f"{self._state.data_ref}:nuts"
        self._cancel_btn.setVisible(self._active_jobs is not None)
        self._run_start_time = time.monotonic()
        self._progress_bar.setVisible(True)
        self._elapsed_label.setVisible(True)
        self._elapsed_label.setText("Sampling... (0s elapsed)")
        self._elapsed_timer.start()
        # See NlsqStep.run()'s matching comment: discard a result that no
        # longer corresponds to the current selection if state moved on
        # while this run was in flight.
        revision_at_start = self._state.revision
        try:
            try:
                result = self._sample_fn(priors, warm_start, cfg)
            except NotImplementedError:
                # ponytail: stale-by-construction guard -- fit_controller._make_sample_fn
                # is real and build_fit_controller() always injects it, so this only
                # fires if NutsStep is ever constructed without a sample_fn (skipping
                # build_fit_controller). Delete this branch if that direct-construction
                # path is ever made structurally impossible (e.g. sample_fn required).
                self._result.setText("NUTS sampler is not wired up yet.")
                if self._state.revision == revision_at_start:
                    self._state.nuts_result = None
                    self.edited.emit()
                return
            except CancellationError:
                # A user-initiated cancel is not a sampling failure -- show
                # a clean cancelled state and leave a stale successful
                # nuts_result untouched (mirrors NlsqStep.run()'s identical
                # branch).
                self._result.setText("Cancelled.")
                return
            except Exception as exc:
                self._result.setText(f"NUTS failed: {exc}")
                # A prior successful nuts_result must not survive a failed
                # re-run -- is_ready() reads nuts_result live, so leaving
                # the old result in place would misrepresent this run as
                # having succeeded.
                if self._state.revision == revision_at_start:
                    self._state.nuts_result = None
                    self.edited.emit()
                return
            if self._state.revision != revision_at_start:
                return
            verdict = _diagnostics_verdict(result)
            result["verdict"] = verdict
            self._state.nuts_result = result
            status = (
                "✓ converged"
                if verdict["converged"]
                else "⚠ " + "; ".join(verdict["reasons"])
            )
            self._result.setText(status)
            self.edited.emit()
            self.finished.emit()
        finally:
            self._run_btn.setEnabled(True)
            self._skip_btn.setEnabled(True)
            self._cancel_btn.setVisible(False)
            self._current_job_id = None
            self._elapsed_timer.stop()
            self._progress_bar.setVisible(False)
            self._elapsed_label.setVisible(False)

    def is_ready(self) -> bool:
        return self._skipped or self._state.nuts_result is not None

    def reset_skip(self) -> None:
        """Clear a stale skip decision when an upstream NLSQ re-run invalidates
        nuts_result (see _FIT_CASCADE["nlsq_result"] in invalidation.py)."""
        self._skipped = False
        self._result.setText("")
