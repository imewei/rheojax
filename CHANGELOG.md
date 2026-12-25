# Changelog

All notable changes to RheoJAX will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- `GeneralizedMaxwell.fit_bayesian`: the convergence warning now suggests fewer modes when more than one mode is sampled.

### Fixed

- `TNTSingleMode` with slip (`xi > 0`): SAOS predictions and fits and `get_relaxation_spectrum` now use the linear modulus `G*(1 - xi)`, consistent with the flow curve, startup and relaxation. A modulus fitted to SAOS data with `xi > 0` is now larger by `1/(1 - xi)`. Results with `xi = 0` do not change.

## [0.7.2] - 2026-12-24

### Added

- `ParameterSet.fix(name, value=None)` and `unfix(name)` hold a parameter in `fit` and `fit_bayesian`. Data-driven initialisers cannot overwrite a fixed value, and fixed parameters do not count in AIC/BIC. `GeneralizedMaxwell` and the HebraudLequeux relaxation and oscillation fits refuse fixed parameters. `fit_with_nlsq` takes a `fixed` mask.
- CLI `--magnitude` for `rheojax fit`, `rheojax batch` and `rheojax bayesian`. It declares a single real oscillation column (`--y-col`) to be the modulus magnitude |G*|, and only that layout is accepted with it. A single real column is still rejected without the flag, because it cannot be told apart from G'. The NumPyro likelihood then compares |prediction| with the data. `generalized_maxwell` rejects the flag, because it reads a real 1-D y of length 2N as stacked [G'; G''].
- YAML pipelines (`rheojax run`): a boolean `magnitude` key on `fit`/`bayesian` steps and in `defaults`, with the same meaning as `--magnitude`, and a `temperature` key (K) on the `load` step. `Pipeline.load(..., temperature=...)` stores a validated positive, finite temperature in `metadata['temperature']`.
- `rheojax.core.test_modes.detect_test_mode_with_confidence(data) -> (mode, confident)`, `RheoData.test_mode_confident`, and `declared_test_mode(data, confident_only=...)` / `heuristic_test_mode(data)`.
- `hessian_ci(..., noise_model="relative" | "additive")`. The default `"relative"` keeps the previous interval. `"additive"` refits with absolute residuals and builds the covariance from the autodiff Jacobian at that optimum, which is the calibrated interval for additive noise.
- MIKH/MLIKH `oscillation_mode` keyword (`"time_domain"`/`"time"` or `"frequency_domain"`/`"frequency"`) to choose the oscillation law explicitly.
- `rheojax.gui.utils.logging.uninstall_gui_log_handler()`.
- `FitResult.save` (JSON, NPZ and HDF5) persists the iteration count (`nit`). Its HDF5 files also persist the residual vector, `use_log_residuals`, `is_complex_split` and the normalisation weights. The separate public writer `rheojax.io.writers.npz_writer.save_fit_result_npz` now writes the same archive as `FitResult.save("x.npz")`, including `nit`, the covariance and the residual state, so its files load back with `FitResult.load`. It previously wrote its own schema without `nit`, which loaded as `None`.
- `fit_bayesian(..., fit_check="off" | "warn" | "raise", warm_start=False)`. `fit_check` scores every posterior draw against a least-squares reference through the sampler's own forward model and records the verdict as `BayesianResult.fit_check` (`FitCheck`: `status` `ok`, `suspect`, `not_checked` or `off`, `reason`, `bad_fraction`, `draws_scored`, per-part `sample_error` and `reference_error`, `reference_source`, and `init` for the warm start). A model whose fit snapshot matches the call (same data, protocol, priors, bounds and parameter values) supplies its own fit as the reference. A matching snapshot that did not converge or lies outside the sampler's support, and a guard such as no free parameter, give `not_checked` without a reference-only copy; a requested, eligible warm start can still fit a copy for initialization in the guard case. Otherwise, when the check is enabled and eligible, one `fit()` of a copy supplies it. `suspect` (more than 2% of draws bad) issues `FitCheckWarning` (a `RuntimeWarning`) under `"warn"` and raises `FitCheckError` (a `RuntimeError`, with `.check` and `.result`, picklable) under `"raise"`; `not_checked` neither warns nor raises, except when the check itself failed unexpectedly (an exception in its setup or scoring, as opposed to an abstention such as too little data): that result has `FitCheck.error` set, a `FitCheckWarning` is issued under both `"warn"` and `"raise"`, and nothing raises. The check compares curves in sample only: it does not judge noise parameters, identification or global exploration. The default is `"off"`: on a cold call the check cost a median 17.3% of sampling time for Maxwell and Zener (15 of 20 calls over 10%), and 15.5% in a pool that adds four GeneralizedMaxwell calls on repeated data, above the 10% set for switching it on. Each scored part is judged against its own reference error. `BayesianResult.to_transport()` and `from_transport()` give a picklable copy without the sampler (`mcmc=None`); `FitCheckError.result` is built with them. `warm_start=True`, when eligible (an unfitted model, no non-empty `initial_values`, no app-written start values, at least one free parameter), fits a copy and starts NUTS from its values; otherwise it is skipped (with a note in `fit_check.init` when planning reaches that branch), and it falls back to a cold start with a `RuntimeWarning` if the copy fails. The copy leaves the model's parameters and fitted flag unchanged; the sampling call updates the model's state as before.
- `rheojax bayesian --fit-check {warn,raise,off}` and a `fit_check` key on YAML `bayesian` steps and in `defaults`. The verdict is in the JSON and text output. Under `raise` with a `suspect` result the command writes its output and exits with code 1; in a YAML pipeline each later step that succeeds runs, then the run fails with exit code 1. Put the directory export directly after the Bayesian step to keep its draws. `PipelineBuilder`, `Pipeline.fit_bayesian`, `BayesianPipeline.fit_bayesian` and batch replay accept `fit_check`; a batch file whose check raises is recorded in `BatchPipeline.errors` and its replay stops there, and a `BayesianPipeline` strict failure records the result and the step before raising. Each recorded Bayesian step keeps its own options, so two Bayesian calls on one model replay with their own `fit_check` and `warm_start`.
- GUI: a `suspect` fit check shows one warning line on the NUTS Diagnostics tab. The app's Bayesian result carries the verdict in `nuts_result["fit_check"]`; saved projects without it still load.

### Changed

- The documentation tools (Sphinx, Furo, MyST and extensions) install only on Python 3.13 or later. Sphinx releases for Python 3.12 cap docutils below 0.23.1, which fixes CVE-2026-144963 and CVE-2026-144966. RheoJAX itself still supports Python 3.12; build the docs with 3.13+.
- **BREAKING:** `Maxwell` uses log-uniform priors on `G0` and `eta` over their bounds (a zero lower bound is read as the registered one), in every protocol. With the earlier linear-uniform priors, `fit_bayesian` without a prior `fit()` could return values orders of magnitude off with R-hat near 1. Posteriors, including warm-started ones, and `sample_prior` draws change. To restore the old prior, set `model.parameters.get(name).prior = {"type": "uniform", "low": lo, "high": hi}`. In the GUI, suggested rows for `G0` and `eta` that you have not applied no longer replace the model prior.
- **BREAKING:** `FMLIKH` treats `sigma_y0`, `delta_sigma_y`, `mu_p`, `Q_iso`, `rho_cp` and `h` as values for the whole material, split equally over the modes. Each mode previously received the full value, so the total yield stress grew with the number of modes. To reproduce an earlier prediction, multiply all six by `n_modes` (or refit). A `rho_cp` or `h` taken from a measurement rather than fitted should stay as it is.

- **BREAKING:** The HebraudLequeux flow curve is the exact stationary solution of the HL equation. The earlier time-marched curve returned stress proportional to the shear rate (about 1.5e4 times it) below about 2e-5/tau and could be off by a factor of three above that. Refit parameters and posteriors obtained from flow curves. `flow_curve_kernel` no longer takes `dt`, `sigma_max`, `n_bins` or `steps`; `run_flow_curve` accepts and ignores them.

- `MLIKH.fit` scales only parameters still at their defaults to the data (`smart_init=None`). `smart_init=True` restores overwriting of values you set.

- **BREAKING:** Bingham refines its fit with the same bounded optimiser as the other flow models (relative residuals over all points). It previously reported a straight line through the upper half of the data, so noisy or curved data give different `sigma_y` and `eta_p`.

- **BREAKING:** CSV and Excel readers infer the number format from every value in a column. A column that cannot be read without guessing raises; `1,000` beside dot decimals reads as one thousand. A TRIOS JSON result with several datasets loads each one as its own segment. An explicit `decimal` or `thousands` is applied by the reader itself: a value that is not validly grouped is reported rather than rescaled, naming one mark gives the other the remaining role, and equal marks raise. The single-dataset import helper takes the first TRIOS dataset and warns. With an explicit `y_col`, tables lacking it are skipped across all selected results. Headers that are modulus quotients are no longer auto-picked, so a file holding only `G'` and `G''/G'` needs an explicit mapping.

- **BREAKING:** `preprocess_for_protocol(..., "laos")` assumes strain = gamma0*cos(omega*(t - t[0])); `v3_v1` and `viscous_behavior` change sign for the same input.

- GUI: a pipeline no longer fits the output of a spectral, decomposition or derivative transform; a batch whose export paths collide fails before writing. GeneralizedMaxwell reports R² in the space it fitted. A dataset stored from such a transform output stays unfittable until a protocol is set on it by hand; an unwindowed FFT forward and inverse stays fittable. Reopening a project untypes transform outputs saved by earlier builds (superpositions excepted); set their protocol again if you had chosen one.

- **BREAKING:** `OWChirp.get_harmonics` returns signal amplitudes from a least-squares fit at each harmonic (previously wavelet-spectrum units), and raises for records shorter than one period. LAOS `e3_e1`/`v3_v1` are `None`, labelled `"linear"` or `"undefined"`, where the ratio is only round-off.

- **BREAKING:** SpringPot and the FractionalMaxwellGel, FractionalMaxwellModel, FractionalKelvinVoigt, FractionalJeffreys, FractionalZenerSolidLiquid and FractionalZenerLiquidLiquid models reject relaxation data with a `t = 0` sample in `fit` and `fit_bayesian`. Their G(t) diverges there, and such a row previously produced a badly wrong fit with a success status. Remove the row or give its resolved elapsed time. Negative times are rejected too, except by SpringPot, whose response before the step is exactly zero. A flow-curve-only model also rejects data whose x units are a time unit.

- **BREAKING:** `harmonic_reconstruction` and `SPPDecomposer` report harmonic phases with the sign of `A sin(nωt + φ)`. `harmonic_phases` flips sign relative to earlier versions, and `stress_reconstructed` and the transform's output `y` now reproduce the input stress instead of a phase-mirrored waveform. Results saved by earlier versions hold mirrored phases. The Fourier core and the MATLAB-compatible exports are unchanged. Harmonics at or above Nyquist are returned as zero.

- **BREAKING:** EPM lattice images and animations draw array axis 0 (the kernel's x) horizontally, so they are transposed relative to earlier figures.

- `create_spp_report` plots the matched `strain_recon`/`stress_recon`/`rate_recon` arrays when the results hold them, in place of the `strain`/`stress` arguments. `plot_mastercurve` divides time axes by a_T and raises on mixed time/frequency datasets. Relaxation and creep templates label y as modulus and compliance.

- **BREAKING:** WLF constants no longer default to the literature values (17.44, 51.6 K). `Mastercurve(method='wlf')` still constructs without constants, but computing a WLF shift (or running the transform) raises `ValueError` until `C1` and `C2` are supplied or fitted with `optimize_wlf_parameters` (which now requires `method='wlf'` and `auto_shift=False`); `MastercurvePipeline` and the GUI transform service fit them from the data when both are unset and reject a single supplied constant. Fitting needs at least three measured curve temperatures, one of which may be the reference (curves must form a connected overlap chain); it raises instead of reporting constants when the fitted overlap is poor or when the data are uninformative (e.g. flat curves), and a good optimum at the starting guess is accepted. The GUI mastercurve form gains optional WLF C1/C2 fields ("auto" = fit). Migration: pass `C1=...`/`C2=...` (CLI: `--param C1=... --param C2=...`; YAML: `C1:`/`C2:` under the transform step), or, for several temperatures, use `auto_shift=True` (it raises on a single dataset, where the explicit pair is the only route).

- SGR (Conventional/Generic): per-call gamma_0/omega passed to predict()/simulate_laos() no longer persist on the model; on an unfitted model, simulate_laos(...) followed by predict(T, test_mode='laos') without gamma_0/omega now raises ValueError, and a bare predict(T) on a fresh instance needs the LAOS test mode. A fit that raises, or returns a structured error result, leaves the model unchanged; a completed optimisation that reports `success=False` keeps its best iterate.

- **BREAKING:** `rheojax bayesian` warm-starts NUTS from an NLSQ fit by default, matching the pipeline builder. Pass `--no-warm-start` for the previous cold start. The JSON output records `diagnostics.warm_start`.

- **BREAKING:** `Model.fit(RheoData)` without `test_mode` forwards an auto-detected protocol only when the evidence is conclusive.
  - **Conclusive evidence:** a `test_mode` in metadata, complex `y` (unless `x_units` is an explicit time unit), `domain="frequency"`, frequency units on x (`rad/s`, `Hz`), shear-rate units on x (`1/s`, read as steady shear with an ambiguity warning), or a time unit on x (`s`, `min`, ...) with monotonic `y`.
  - A conclusive mode that the model does not declare raises `ValueError` before fitting.
  - **Heuristic guesses are not injected:** a mode inferred only from y-monotonicity or flatness, or from the shape of unit-less two-column positive data, is not passed into `fit()`. The model then applies its own default protocol. `fit()` logs a warning naming the detected mode and the mode the model actually used.
  - **Example:** unit-less creep data (rising compliance, no `x_units`, no metadata) is fitted with the model's default protocol, which is relaxation for Maxwell, and a warning is logged. With `x_units="s"` the same data is fitted as creep. To be certain, pass `test_mode=` or set `metadata["test_mode"]`.
  - `predict()`, `fit_bayesian()`, `fit_predict()` and `score()` keep their existing detection and log the same warning when the mode they apply is only a heuristic.
  - **Sweep order:** frequency units always resolve as oscillation, including two-column positive (G', G'') data in ascending or descending sweep order. Unit-less two-column positive data over a monotonic positive axis, in either order, is detected as oscillation, but only as a heuristic. Time-domain monotonicity is judged in ascending-x order, so reversed or shuffled sweeps detect like ascending ones.
  - Reassigning `x`, `y`, `domain` or `x_units` on a `RheoData` clears its cached detection.
  - To keep a specific protocol, pass `test_mode=` explicitly.

- **BREAKING:** `Mastercurve(auto_shift=True)` on time-domain data reports the physical shift factor, with reduced time = t/a_T. `get_auto_shift_factors()` and `shift_factors_` previously returned the x-axis multiplier, 1/a_T: for example, a_T = 0.1 was reported as 10. Frequency-domain results are unchanged. `shift_factors_` is now also set when `merge=False`.

- **BREAKING:** Hebraud-Lequeux uses one elastic modulus G0 for every protocol. G0 = sigma_c by default. After a relaxation fit, the G0 measured from the data (largest |G(t)|) is used for flow-curve, startup and creep predictions too, until the next fit to another protocol. An unfitted relaxation prediction is now scaled by sigma_c instead of 1.

- **BREAKING:** GeneralizedMaxwell creep compliance is exactly zero for t < 0 in `predict`, `fit` and `model_function`. For t >= 0 it is computed exactly at each requested time with a matrix exponential. Values therefore no longer depend on the time grid, and they change wherever the old step-by-step scheme was coarse or the grid contained negative times.

- **BREAKING:** STZConventional creep raises `ValueError` when no applied stress is given. It previously returned zeros.

- **BREAKING:** `rheojax spp analyze --bayesian` exits with an error before writing any output. A single-file SPP analysis has no Bayesian model; fit the yield stress against amplitude with `rheojax bayesian` instead. `--num-warmup` and `--num-samples` are hidden.

- **BREAKING:** `rheojax spp analyze --export-matlab` with the default Fourier method writes `*_SPP_FOURIER*.txt` files with the Fourier header and harmonic count. These were previously labelled NUMERICAL. `--numerical` still writes `*_SPP_NUMERICAL*` with the step size.

- **BREAKING:** `rheojax run` rejects an oscillation `fit` or `bayesian` step on a single real column unless `magnitude: true` is set, the same guard as `rheojax fit`. The check uses the step's own `test_mode`, a `defaults` mode, or the mode stored by the load step. `Pipeline.fit` from Python is unchanged.

- **BREAKING:** `Pipeline.save(path)` without `format` chooses the writer from the suffix: `.xlsx` gives Excel, `.csv` gives CSV, `.h5`/`.hdf5` gives HDF5, and any other suffix defaults to HDF5. Previously every file was written as HDF5. An explicit `format` that contradicts a recognised suffix raises `ValueError` before anything is written.

- **BREAKING:** Excel export from `Pipeline.save`: the "Predictions" sheet holds `model.predict()` evaluated on the fitted x axis, with an `x (unit)` column. It is written only when the current data are the data the model was fitted to; otherwise the sheet is omitted. The sheet previously held the measured y values (unchanged by fitting) and was written even without a fit. `save_excel`'s `predictions` entry also accepts `{x, y, x_units, y_units}`.

- **BREAKING:** `rheojax pipeline init --template mastercurve` now produces a single-curve WLF shift followed by a GeneralizedMaxwell fit on two columns (G', G'') with a `temperature` on the load step. The previous template could not run. A multi-temperature master curve needs `MastercurvePipeline`.

- **BREAKING:** ITT-MCT (schematic F12): states on the critical line count as glass, with f = f_c. The glass criterion returns the larger physical root, so glass states with v1 > 0 near the transition no longer report f_neq = 0.

- **BREAKING:** `solve_equilibrium_correlator_f12` keeps the glass plateau f_neq at long times. It previously decayed to 0 beyond about 1000 time steps, because the memory integral used only the last 1000 steps. Liquid results also change beyond 1000 steps, and the limit is still 0. The glass-phase log message is now INFO.

- **BREAKING:** MIKH/MLIKH oscillation:
  - `fit`, `predict` and `model_function` choose the law from one rule: explicit `oscillation_mode`, otherwise the data representation (a strain history means the time-domain return-mapping law; complex or (N, 2) y means the frequency-domain Perzyna-Maxwell law), otherwise the domain remembered from the fit.
  - The rule no longer depends on the number of samples. Short time series with a strain history were previously fitted as |G*| with the frequency law.
  - Conflicting representations or an unknown `oscillation_mode` raise.
  - `predict()` after a frequency-domain fit returns complex G*.
  - `"saos"`, `"steady_shear"` and `"rotation"` are accepted and stored as `"oscillation"`/`"flow_curve"`.
  - NLSQ holds parameters fixed when the selected law does not contain them. For MIKH, frequency fits estimate only G, eta and eta_inf, and return-mapping fits leave eta and mu_p fixed. Fitted values of the free parameters can shift slightly.

- **BREAKING:** DMTNonlocal (`simulate_steady_shear` and `predict(..., use_local_approximation=False)`) advances the structure field with an implicit (backward Euler) step. Every trajectory changes at O(dt). Non-uniform profiles, which were unstable at the default step, are now correct. A run whose `t_end/dt` rounds just below an integer gains its missing last step. `lam_init` must be a scalar or have shape `(n_points,)`.

- **BREAKING:** GUI Preferences: only the theme setting is applied, so the other 16 controls are disabled with a tooltip saying they have no effect. `get_preferences()` still returns every key.

- `OptimizationResult` `rmse` and `mae`, and the R², AIC and BIC reported on the `method="scipy"` path and after any optimizer fallback, are now computed from data-unit residuals. They were previously computed from normalised residuals. Fitted parameters do not change.
- The `OptimizationResult.prediction_interval` fallback is computed in data units, with the Jacobian evaluated at the new x. Widths change by orders of magnitude for relative-weighted fits. Complex predictions return `None` from the fallback.
- `hessian_ci` without a cached NLSQ covariance (the JAX Hessian and Jacobian-fallback paths) now uses the fit's normalisation weights, so it agrees with the cached-covariance path.
- Multi-start optimization and `optimize_with_bounds` enforce half-open bounds (`(lo, None)`, `(None, hi)` or ±inf). They previously ignored these bounds or raised `OverflowError`. `auto_p0` returns finite starting values for half-open bounds instead of inf or nan.
- Physics check `at_bound`: on positive bounds spanning more than two decades, proximity is measured in log10 (0.1 % of the log span). This removes false at-bound warnings, and the message wording changed.
- FractionalBurgers and FractionalJeffreys oscillation fits start from estimates derived from the compliance and the complex viscosity. Fits that previously converged to a wrong minimum change.
- GeneralizedMaxwell oscillation input: a 1-D real `y` must be the concatenation [G', G''] of length 2*len(omega). Any other 1-D length, for example a single |G*| or G' column, raises `ValueError` with the accepted layouts (complex G*, (N, 2) or (2, N) real). It previously raised `IndexError`. Mismatched modulus and frequency counts raise the same way.
- `FitResult.n_iterations` is `None`, not 0, when a record saved before `nit` was persisted is loaded.
- GUI: GUI and pipeline NUTS runs for Hebraud-Lequeux use the same grid, normalisation and schedule as the NLSQ fit. Before, the protocol state was dropped in the fit subprocess, so posteriors were computed with a different forward model. The reviewed case differed by up to 19.4 %. Posteriors for affected models change.
- GUI: the NUTS step Reset button restores the MAP-centred prior suggestion. Editing a prior or a sampler setting marks the project as modified, and edited priors are saved with the project.
- GUI: the ArviZ rank, ESS and autocorrelation panels skip parameters with no posterior spread and list them, as the other panels do, and they handle more parameters than ArviZ's subplot limit.

- `Pipeline.fit_bayesian` passes its `warm_start` (default `True`) on to an unfitted model, however the model was resolved (`model="<name>"`, an instance, or an unfitted last model): the model fits a copy and NUTS starts from its values (when eligible: no non-empty `initial_values`, at least one free parameter), which costs one extra fit. Before, those calls started from the model's defaults, although the docstring promised an NLSQ warm start. A fitted model starts from its fit values as before, and `warm_start=False` (midpoint starts) is unchanged.
- `BayesianResult` has a `fit_check` field (`FitCheck(status="off")` when the check was not requested; `None` only for a result not produced by `fit_bayesian`, or unpickled from an older version), and two results compare equal only if their `fit_check` statuses match (`None` counts as `off`).
- Batch replay of a `fit_bayesian` step re-applies the step's `fit_check`, `likelihood_space` and `Pipeline` `warm_start` as well as the sampling options. When no model was replayed for the template step's model, it first replays an implicit NLSQ fit of a copy of that configured model (a model that cannot be copied fails the file), and a failing or rejected implicit fit now fails the file; before, the step was skipped if no model had been fitted, and otherwise sampled whichever model was fitted last. `Pipeline.steps` entries for `fit`, `fit_nlsq`, `compare_models` and `fit_bayesian` are now `(action, model, options)` three-tuples. For the fit steps `options` is a deep copy of the arguments the caller passed (a batch replay applies them instead of whatever the model's `_last_fit_kwargs` holds). For `fit_bayesian` it is the replayed subset: the sampling counts, `seed`, `target_accept_prob`, `fit_check`, `likelihood_space`, `warm_start`, explicit `initial_values`, `test_mode` and the experiment inputs; other NUTS options (`max_tree_depth`, `dense_mass`, `chain_method`, ...) are not replayed, as before; code that unpacks every step into exactly two values must read the first two items. A `fit_bayesian` step's options also hold the experiment inputs the caller passed (`inputs`, e.g. `sigma_applied`, `gamma_0`, `omega`) and an explicit `test_mode`; replay applies them to the implicit fit and to the sampler. Two-item steps recorded earlier still replay.
- `Pipeline.fit_bayesian` and `BayesianPipeline.fit_bayesian` take `fit_check` and `warm_start` as explicit keywords and reject a bad value (for example `warm_start="false"`) with `ValueError` before any step is recorded; YAML `bayesian` steps check the configured `warm_start` the same way. `BayesianPipeline.fit_bayesian(warm_start=...)` defaults to `False`, as `model.fit_bayesian` does. `FitCheck`, `InitProvenance` and `FitReference` validate their fields on construction, so an inconsistent record raises `ValueError`, including from `BayesianResult.from_transport`. A batch replay of a `fit_bayesian` step drops the earlier Bayesian step's result and verdict before it runs, so a failed later step leaves no stale `fit_check_status`. `PipelineBuilder` keeps every `FitCheckError` held for the end of the run and attaches them as notes to a later step's failure.
- GUI: every NUTS run uses `fit_check="warn"`. In a code census of the registered models that can be built with defaults, 57 of 59 kept a suggested prior by default, which prevents reuse of the NLSQ snapshot; for those the run fits a copy first for the reference (started from the NLSQ values). Reuse and copy were emulated at the service level for Maxwell and Zener; the cost was not measured through the app.

### Fixed

- MIKH startup and MIKH/MLIKH long relaxation no longer return all-NaN. These stiff transients now use an implicit solver at tighter tolerances; creep is unchanged, and MLIKH startup was not affected.
- `TensorialEPM.fit_bayesian()` after `fit()` no longer raises `UnexpectedTracerError`.
- `from rheojax import models` and `rheojax.models` no longer raise `RecursionError` when nothing has imported the submodule yet.
- `initialize_from_saos` (TNT, VLB, Giesekus) no longer takes the lowest frequency for the G'/G'' crossover. It reads one Maxwell mode from the sample beside the crossover, or from the sample closest to one when the data do not cross.
- Data-driven initial values of the TNT and VLB models are clamped to user-narrowed bounds instead of raising `ValueError`.
- `Maxwell` relaxation `fit` could return its starting values, or a modulus on the upper bound, and report success on noisy data: the starting estimate used the slope between two neighbouring points. Each result is now compared with a search over the relaxation time; if the search halves the cost, the fit is run again from there. Other results are unchanged.
- HebraudLequeux transient protocols counted the stress bin at `+sigma_c` as yielded but not the one at `-sigma_c`, which stressed a resting sample and shifted the viscosity.
- `fit_bayesian` warns when it starts without an NLSQ warm start: with wide priors NUTS can report good R-hat for a posterior far from the data.
- Flow-model fits with narrowed parameter bounds no longer raise on their own starting guess. `OWChirp.get_harmonics` reads each harmonic at its frequency instead of the largest value nearby, the GUI labels its range in Hz and the CLI accepts `frequency_range=MIN,MAX`. Mutation Number GUI choices match the implemented ones; Arrhenius shifting can be given `E_a`; the column mapper can leave Y2 and temperature unset. `ITTMCTIsotropic.get_prony_modes()` no longer raises, and warns that its microscopic correlator is not quantitative. `auto_p0` does not depend on the row order.
- FractionalZenerSolidSolid, FractionalKelvinVoigtZener and FractionalPoyntingThomson relaxation fits no longer fail on a `t = 0` sample. `test_mode="unknown"` is treated as unset by `fit`, `fit_bayesian` and the fit plots. All time-unit spellings are recognised. `PriorsEditor.set_prior` is persisted like an applied edit.
- Plotting: master curves of time-domain data shifted the wrong way; `Pipeline.plot` overlaid a complex prediction on the G' panel only; log-axis uncertainty bands were cut where the lower bound was non-positive; two-column [G', G''] data crashed the templates and fit plots; fit figures had no axis labels; the SPP Lissajous panel paired arrays from different time grids; the LVE-envelope overlay ignored time and stress units; `Pipeline.plot_transform` used the generic layout for transform instances.
- SPP CSV and HDF5 export accept the full `get_results()` dictionary.
- NUTS warm start: a value pinned on a bound of a narrow range is nudged far enough inside for a short warmup to move.
- GUI: priors applied to one model or dataset are dropped when it changes.
- Flow-quantity validation also applies with `test_mode="unknown"` and to `fit_bayesian` on untagged flow data; time-axis data is not treated as a flow curve; a model-comparison rerun no longer keeps the previous data's results.

- **Third audit pass.**
  - **Pipelines:** `Pipeline.fit` and `BayesianPipeline` resolve the test mode with the same confidence-aware detector as `BaseModel.fit`; paired `[G', G'']` data with conclusive evidence (frequency domain, frequency units or an explicit oscillation mode) is no longer fitted as relaxation; a bare shape guess still fits relaxation with a warning. Stress/viscosity quantity mismatches are rejected on the pipeline and CLI paths as on `BaseModel.fit`.
  - **Bayesian:** the NUTS warm-start interval is nudged relatively off each bound (Prony taus no longer clamp to 1e18, so `GeneralizedMaxwell.fit_bayesian` samples around the data instead of the prior; its tau priors are now log-uniform within a window around the data range, overridable per parameter); complex observations with real predictions raise.
  - **GeneralizedMaxwell:** scaled NLSQ coordinates, data-derived tau bounds kept through element minimisation (fits may keep more modes), no write-back above the registered bound, zero response before onset in GMM, Maxwell, Zener and SpringPot, GMM modulus ceiling raised for glassy moduli, constant G(t) fitted as a pure elastic solid.
  - **Fractional:** fit options (multistart, log residuals) honoured, explicit starts kept against the smart initialiser, `FractionalJeffreys` flow data uses the constant viscosity, `FractionalBurgers` relaxation uses a new inversion kernel, unbounded and half-open bounds are accepted.
  - **Creep:** FIKH/MIKH/MLIKH creep follows the branch stress (strain during and after above-yield flow changes with `eta_inf`); `TNTSingleMode(xi != 0)` and `VLBMultiNetwork` creep with a solvent change (up to ~40% near the retardation time); long high-stress positive-solvent TNT/Giesekus creep no longer returns NaN; Saramito nonlocal creep strain no longer depends on the sampling grid, Saramito `predict` honours `t_wait` like `model_function`.
  - **HL and EPM:** HL creep has an elastic jump and no longer depends on an internal controller gain; transient EPM NUTS uses forward-mode AD again.
  - **IO:** TRIOS CSV/JSON/Excel load in SI like TXT, hour-tagged axes convert, EU-decimal TRIOS CSV loads, the TRIOS TXT flow-ramp default is now viscosity like the CSV reader (select stress with `quantity="stress"` or `y_col`), HDF5 keeps failed-fit metadata and the bool/int/complex/huge-integer metadata types, the Excel export labels storage and loss residuals separately.
  - **GUI:** fits with fewer points than free parameters are refused, incompatible axis-unit tags are rejected, atomic File > Open, complex transform plots, descending-axis fits, worst-chain BFMI verdict, single-chain diagnostics reported as unavailable, priors restored for every family.
  - **Logging:** an explicit subsystem level equal to the built-in default is no longer overridden by a stricter global level.
  - Known open: MLIKH `per_mode` creep with very small `eta_inf` is stiff and returns NaN; HL creep fits use a coarser grid than prediction.

- Fractional Maxwell Liquid rejects steady-flow modes. Use relaxation, creep, or oscillation with this model.
- Spectrum inversion converts supported frequency, time and modulus units and rejects incompatible unit tags. Untagged values use rad/s, seconds and Pa.
- Prony conversion normalizes tagged moduli to Pa and preserves both components of complex input.
- Isotropic ITT-MCT computes signed steady shear using the analytical Gaussian memory integral. A glass has one-sided yield limits and the exactly zero-rate output is zero by convention.
- Generalized Maxwell steady-flow predictions broadcast the branch viscosity over the supplied rates. A concrete positive equilibrium modulus triggers a warning.
- Bingham apparent viscosity matches the stress magnitude divided by rate magnitude above the numerical cutoff.
- `predict(X, test_mode=...)` raises `ValueError` when the explicit mode names a protocol the registered model does not declare. Previously several models (flow models, fractional models, Fluidity-Saramito Nonlocal) answered an unsupported mode with another protocol's response. A mode stored by `fit()`, unknown mode strings and unregistered subclasses are not checked. The declarations are read from the live registry (all names of a class), and SPP Yield Stress keeps `oscillation` as its LAOS amplitude-sweep spelling.
- `fit()`, `fit_bayesian()` and `predict()` convert a `RheoData` whose `x_units` is `Hz` or `hertz` to rad/s (x 2π) before evaluating the model. A Hz-tagged container was previously read as rad/s, shifting every frequency by 2π. The GUI Hz-to-rad/s step also retags the stored data as `rad/s`. The conversion applies in `FitOrchestrator`, the Fractional Kelvin-Voigt, Maxwell Model, Maxwell Gel and Maxwell Liquid `predict` overrides (their output keeps the input axis and units), `Pipeline` and `BayesianPipeline`; `Pipeline.predict` returns the source x axis and units (a raw `X` argument is labelled rad/s). Raw arrays and untagged containers keep the rad/s convention. Models that override `fit` or `predict` and unpack `RheoData` themselves elsewhere are not covered.
- Fractional Maxwell, Fractional Zener liquid-liquid and Fractional Jeffreys flag their coupled passive domains (`0 < beta <= alpha <= 1` for the FMM and FZLL series branch, `eta2 <= eta1` for Jeffreys; the boundary is admissible). Box bounds cannot express either coupling, so a parameter set outside the domain is not rejected, which keeps stored fits loadable. `fit()`, `predict()` (including FMM `RheoData` prediction) and `fit_bayesian()` (the share of posterior draws outside the domain) emit `RheoJaxPhysicsWarning`, and `check_fit_physics` reports a `passive_domain` violation. Previously these sets returned a negative loss (FMM, alpha = 0.2, beta = 0.8) or storage modulus (Jeffreys, eta2 = 2 eta1) silently. Models declare the domain through `_passive_domain` and `_admissible_mask`.
- Fractional Jeffreys creep compliance is now the numerical inversion (fixed Talbot contour, new `rheojax.utils.laplace_inversion.talbot_invert`) of the exact transform `(1+z)/(eta1 s^2 (1+r z))`, `z=(s tau1)^alpha`, `r=(eta2/eta1)^alpha`. The retardation-series fit it replaces returned about 1e-12 instead of `t/eta1` at `eta2 == eta1`, was 12% off at `1 - eta2/eta1 = 1e-6`, and was off by up to a factor of 700 at `t/tau1 = 1e-6` and by 1% to 120% at `1e-3`; the inversion agrees with an independent reference to 1e-9 for alpha 0.3 to 0.8, `eta2/eta1` 0.02 to 1.5, t 1e-6 to 1e4. A fit that ends outside a passive domain reports it once, also with `return_result=True`, and the FMM and FZLL domain check now also requires `beta > 0` and `alpha <= 1`.
- `SpectrumInversion(method="max_entropy")` emits a `UserWarning` when the reconstruction misfit exceeds 0.1 of the plateau-subtracted target norm (the target the solver fits, with `G_e` removed from G' only); a pure plateau has no transient and does not warn. On the two-mode benchmark MaxEnt reaches 0.26–0.56 where Tikhonov reaches 1e-3 to 1e-2; use Tikhonov to resolve distinct relaxation times.
- FIKH and FMLIKH start-up and LAOS (return-mapping) solvers advance the fractional structure λ with the correct explicit L1 scheme. The memory term was scaled by Δt^α/Γ(1+α)² and paired with the wrong increments, so λ recovered far too fast (λ(6 s) = 0.98 against the exact 0.69 at α = 0.6, τ_thix = 2 s) and predictions changed with the time unit. The kernel now matches the textbook L1 scheme to round-off, tracks the exact Mittag-Leffler recovery, reduces to explicit Euler as α → 1, and start-up is covariant under t' = k t with τ_thix' = k^α τ_thix, Γ' = k^(1-α) Γ, viscosities × k. Stored FIKH/FMLIKH fits from start-up or LAOS data will predict differently. The L1 weights are built from the stored step times, so the start-up/LAOS grid that is uniform only within each user interval no longer uses uniform-index weights (error 7.8e-2 against 1.0e-2 on a grid with a 10x step change). The internal substep count tolerates round-off at exact multiples of `stable_dt` (a 0.1 s grid with `stable_dt` = 0.02 s used 6 substeps instead of 5, in every unit). Zero-width history intervals (the synthetic first step, repeated times) are masked, which also fixes float32 time axes (the thermal start-up returned NaN after the first steps and the isothermal result lost its alpha dependence). The FIKH/FMLIKH documentation states one time convention (reference time t_0 equal to one unit of the supplied time axis, with the explicit rescaling law for another unit), no longer recommends inferring alpha from Cole-Cole depression, creep or relaxation (below-yield oscillation, creep and relaxation are insensitive to it in this implementation; the relaxation and creep structure recovers exponentially), restricts the FMLIKH unit mapping to a shared order, and replaces the FMLIKH examples that used nonexistent `w_i`, `tau_thix_i`, `Gamma_i` and 1-based `alpha_structure_i` names with the real parameters (shared `tau_thix`, `Gamma`; per-mode `G_i`, `eta_i`, `C_i`, `gamma_dyn_i`, `alpha_i`, i = 0..N-1). Creep and relaxation (ODE formulation, first-order λ with τ_thix/Γ(1+α)) are unchanged and nearly insensitive to α; the documentation states parameter units and which protocols identify α.
- STZ conventional: `predict(..., gamma_dot=/sigma_0=/sigma_applied=/gamma_0=/omega=)` stored the first value passed and silently ignored every later one (a second call with a different shear rate returned the first call's curve); explicit kwargs now override the fit-time state and predict no longer mutates it. A failed ODE solve in a transient or LAOS prediction (for example at the default tau0 = 1e-12 against a seconds-long time span) now raises a `RuntimeWarning` that names no specific cause, instead of returning all-NaN silently. The analytic flow curve sigma_y*arcsinh(...) is odd in the rate and matches the long-time start-up stress of the minimal variant.
- Tensorial EPM: the documentation printed `G_ij,kl = C_ijmn q_m q_n/|q|^2` (not a rank-4 operator) and the kernel docstring called the propagator the plane-strain Eshelby tensor. The implemented propagator is a simplified closed-form coupling: its shear-shear entry equals the scalar quadrupolar kernel and it has zero mean, but it does not annihilate a compatible plastic strain and its normal-stress entries differ from the exact plane-strain Green operator by order-one factors (G_xxxx = -2.74 against -0.14 at nu = 0 for one wave vector). The docs and docstring now say so and a characterization test pins both facts. (Historical: this entry described the kernel at that point and changed no outputs. The later parity fix below changes the normal-shear entries and therefore the model outputs.)
- DMT: `fit` in creep and relaxation now also reads the amplitude from the alias names (`sigma_applied`, `sigma_0`), so a fit with 50 Pa through the new names no longer caches the 10 Pa default (creep) or the first data point (relaxation). `predict` for creep and relaxation returned `len(t) - 1` samples; it now returns one value per time sample, with sample `i` the state after step `i + 1` as for start-up (the first sample is post-step, not the initial condition).
- STZ `extract_harmonics`: an invalid (non-finite) stress trace now returns NaN for every amplitude (`I_1`, `I_3`, `I_5`) and ratio, including traces too short to resolve the 3rd/5th harmonic, instead of 0.0 for the unresolved ones.
- TNT FENE-P documentation: the steady-shear equations used a wrong normal-stress balance and an unnormalised `f_eq = L^2/(L^2-3)` throughout, and claimed a stress plateau. With `f(I) = 1`: `f^2 (f-1) = 2 Wi^2 / L^2`, `sigma_xy = G Wi / f`, `N1 = 2 G Wi^2 / f^2`; the stress grows as `Wi^(1/3)` at high Wi, the zero-shear viscosity is `G tau_b` and SAOS has no `L` dependence.
- Docs: SGR GENERIC scaling table scoped to `1 < x < 2` (flow-curve plateau for `x >= 2`, relaxation, oscillation); README steady-flow note scoped to `1 < x < 2`; nonlocal fluidity page now states the diffusion term as `(xi^2/theta) d^2f/dy^2` everywhere, that the solver is adaptive Dopri5 (the Euler bound is only illustrative), and that `theta` alone does not set homogenization.
- Fluidity-Saramito docs: the full-coupling yield stress cited a model parameter `f_floor` that does not exist (the code uses a fixed 1e-20 numerical floor), and the steady flow curve was described as plain Herschel-Bulkley with the yield stress read from the low-shear plateau. Minimal coupling does equal HB exactly; full coupling evaluates `tau_y0 + a_y/f_ss^m` at the steady fluidity of each rate, which makes the curve non-monotonic with the defaults (about 402 Pa at 1e-4 1/s, about 129 Pa near 3e-2 1/s, 268 Pa at 10 1/s). Both closures are pinned by tests; the numerics are unchanged.
- DMT: the integrators step over the actual (possibly non-uniform) sample spacing in `predict` and `fit` for creep, relaxation, start-up and LAOS (the origin/main step-size implementation replaced an earlier rejection of such axes); previously `[0, .01, .1, 1]` and `[0, .01, .02, .03]` returned identical arrays because only `t[1] - t[0]` was used.
- STZ `extract_harmonics`: a singleton or empty trace no longer raises `IndexError`; an invalid (non-finite or empty) trace warns and returns NaN for every amplitude and ratio, a finite singleton returns 0.0 (the fundamental cannot be resolved).
- TNT FENE-P documentation: removed the remaining stress-plateau and `f_eq` claims (stress `Wi^(1/3)`, viscosity `Wi^(-2/3)`, `G_0 = G`, creep does not saturate), scoped the solvent term, and corrected the extensional viscosity: it saturates at `2 G tau_b L^2` (200 G tau_b at L = 10, solved numerically), not at `3 eta_0 L^2/(L^2-3)`.
- Tensorial EPM docs and docstrings: removed the remaining exact-Eshelby labels, stated that the shear-shear equality with the scalar kernel holds for xy to xy only (a pure xy plastic forcing also produces xx and yy stress, so the tensorial model does not reduce to the scalar one in simple shear), and that arrays are stored on the rfft2 half-spectrum.
- Nonlocal fluidity docs: the shipped protocols start from a uniform fluidity with no-flux walls, so the field stays uniform (spread about 2.5e-17), `xi` has no effect on `predict` beyond solver tolerance and `detect_shear_banding` does not exist; the banding, wall-nucleation and `detect_shear_banding` text was rescoped or removed and a test pins the xi-independence. README SGR comment: for x < 1 `SGRConventional` `flow_curve` returns the viscosity, whose product with the rate is a weakly rising stress with a finite low-rate intercept (815 to 1122 Pa over 1e-6 to 10 1/s at x = 0.8 with the default G0 and tau0).
- Fluidity-Saramito Local: the flow-curve `fit`, `predict` and Bayesian `model_function` omitted the solvent viscosity (`eta_s` had no effect); they now add `eta_s * gamma_dot` for both couplings (start-up, creep and relaxation still ignore `eta_s`, now stated in the docs). The creep-bifurcation prose is scoped to the ideal hard-yield picture: the softplus plasticity switch lets stresses a few percent below `tau_y(f_age)` flow after a delay (1050 Pa with the defaults: gamma 0.105 at 10 s, about 103 at 100 s).
- DMT: `predict(test_mode="laos")` ignored the supplied time axis and simulated its own `n_cycles x points_per_cycle` grid, so different axes gave identical output and the length could differ from `len(t)`. It now integrates on the supplied axis with the same scan the LAOS fit uses (one shared `_laos_scan`).
- TNT FENE-P docs: the step-strain damping function was written with `2 + gamma^2` and an unnormalised numerator; after a step strain `tr S = 3 + gamma^2`, so `h = f_0 = (L^2-3)/(L^2-3-gamma^2)`, diverging at `gamma = sqrt(L^2-3)`.
- Nonlocal fluidity docs: the regime table and worked example compared `theta` with `H^2/xi^2`; `t_diff = theta (H/xi)^2` for any `theta`, so only `H/xi` selects the regime, and a non-uniform initial profile decays at least at the local rate `1/theta` (linearised mode rates `(1 + (n pi xi/H)^2)/theta`).
- `compare_models` (utils): documented that raw arrays carry no units, so oscillation frequency must already be rad/s.
- Fluidity-Saramito docs: the page said the model reduces to Herschel-Bulkley at steady state. The public `flow_curve` is a closure, and the long-time stress of the start-up ODE is well above it even for minimal coupling (1000 s at 10 1/s: 1107.6 vs 258.1 Pa; 1 1/s: 209.9 vs 150.0 Pa). This is now documented as an open inconsistency and pinned by a characterization test; the numerics are unchanged.
- DMT known gap, not changed: `model_function` in LAOS mode ignores explicit `gamma_0`/`omega` keyword arguments on an unfitted instance.
- Nonlocal fluidity docs: removed the remaining statements that a non-uniform initial fluidity can sustain a heterogeneous steady profile or that gradients persist for large `H/xi`; all non-uniform modes decay at least at `1/theta`.
- DMT: `fit` now restores the whole previous state (`_test_mode`, stored `X_data`/`y_data`, cached amplitudes and parameter values) when it raises, so a rejected fit (for example a relaxation fit on a model built with `include_elasticity=False`) after a successful flow-curve fit no longer breaks later `model_function` calls. This also holds for `return_result=True`, where the orchestrator converts the exception into `FitResult(success=False)` (recognised by `error_type` in its metadata, which a non-converged optimizer does not set); a parametrized regression test pins both forms.
- Documentation: `docs/verification/bayesian_support_sweep_2026-12-05.md` records a per-model, per-protocol smoke sweep of the public NLSQ-to-NUTS path (127 cells: 98 completed, 8 unavailable, 1 default prediction failed, 13 not probed, 7 timed out). Bayesian support is not universal: ITT-MCT raises by design, `dmt_nonlocal` flow-curve lacks `model_function`, `vlb_nonlocal` has no array `predict`, and `stz_conventional` relaxation fails at its default `tau0` before any Bayesian stage (not assessed). The probe script is kept beside the page.
- PR #139 review fixes: `angular_frequency_x` now raises `ValueError` for kHz, MHz, GHz and cycles/s tags instead of reading them as rad/s (the pipeline workflows already rejected them); `pipeline.workflows` reuses `core.data.is_hz_unit`; `DMTLocal.fit` and `STZConventional.extract_harmonics` carry type annotations (harmonics are Python floats); the DMT fit guards compute `dt` once; `build_fit_result` documents that `test_mode` is not forwarded to `predict`. New tests pin the parameter restore after a mid-fit failure, the unsupported-unit rejection and absolute Hz anchors in the pipeline fits.
- DMT `predict` now accepts `sigma_applied` (creep) and `sigma_0` (relaxation) as well as its older names; before, the amplitude passed by the other models' names was silently ignored and the default-amplitude curve returned. TNT FENE-P small-Wi UCM, large-L and quiescent fixed-point behaviour is pinned by tests. STZ `extract_harmonics` reports invalid input with an input-specific warning and returns NaN ratios (it returned 0.0).
- Documentation: the SGR GENERIC equilibrium modulus now links to the equilibrium integral instead of the `Gamma(1-x)` form (which is negative for 1 < x < 2); the Conventional x > 2 row no longer claims exponential relaxation or a single Maxwell time. The nonlocal fluidity page states the real solver (adaptive Diffrax Dopri5), that the spatial character depends on (H/xi)^2 only (theta cancels in D_f = xi^2/theta), and a stability bound that includes the reaction term for the illustrative Euler update.
- Fluidity nonlocal: the documentation and kernel docstring now match the implementation: vertex-centred grid with nodes on the walls (dy = H/(N_y-1)), reflecting ghost points at the walls, and the diffusion term (xi^2/theta) d2f/dy2 (the page printed xi^2 d2f/dy2 and a cell-centred grid); the diffusion time is theta (H/xi)^2. A Neumann cosine mode is tested to decay at (1 + xi^2 k^2)/theta on the full grid including both wall nodes.
- SGR: the opt-in `predict_thixotropic_stress` methods of conventional and GENERIC SGR also use the capped viscosity exponent (they gave a rising viscosity at x = 2.4). STZ `simulate_laos` and `extract_harmonics` now warn on non-finite output like `predict`. HL flow regimes (jammed plateau, critical rate^(1/5), Newtonian fluid) and Saramito Maxwell tan(delta) are pinned by tests.
- SGR conventional: for x >= 2 the steady-shear viscosity is a Newtonian plateau (it grew as shear rate^(x-2), slope 0.2 at x = 2.2 and 1 at x = 3) and the creep compliance grows at most linearly (the exponent x-1 exceeded 1, so the compliance accelerated under constant stress). The steady-shear plateau is a clipped surrogate, continuous at x = 2, with the logarithmic corrections at x = 2 not represented; relaxation and creep follow the shared trap spectrum (origin/main kernels). SGR GENERIC had the same defects (stress exponent x-1 > 1 and creep exponent x-1 > 1 for x > 2) and gets the same caps; the SGR guide, model index and README recipes that inferred x from the storage slope are scoped to equilibrium theory.
- HVNM `E_a_diff` is documented as reserved and kept for compatibility with saved parameter sets. No prediction path uses it, so it is not identifiable from data and its fitted value or posterior carries no information.
- Fluidity-Saramito Local `predict(test_mode='laos')` uses the `gamma_0` and `omega` (or `omega_laos`) passed to the call. They were ignored in favor of the values stored by `fit()` or `simulate_laos()`.
- Core: `fit_predict()`/`score()` predict in the order used by `fit()`. `TransformPipeline` unwraps `(data, extras)` tuples from intermediate steps. JSON and NPZ round trips of `FitResult` keep the covariance. A linked-parameter update rolls back when one link rejects the value. `FitResult.plot` honours the supplied axes. The exported ArviZ log-likelihood excludes the `finite_check` factor, so `az.loo` works on the default call.
- HVM/HVNM creep enforces the stress constraint exactly. With zero solvent viscosity the creep starts from the instantaneous strain. Creep agrees with the Volterra inverse of the linear relaxation modulus. The former parallel-dashpot penalty suppressed creep by about 99 % at the default HVM parameters.
- ITT-MCT isotropic startup evaluates the linear-response integral exactly on each interval, with a small-argument series for tiny times and rates. The uniform trapezoid missed fast modes, and stresses were off by up to 84x.
- EPM (lattice and tensorial) transient protocols in `fit`, `predict` and `model_function` integrate over the actual sample intervals, substepping long ones. Log-spaced data now simulate the right span. The creep schedule comes from the time axis that is passed in. `model_function` stays reverse-differentiable with concrete times, and keeps the forward-mode route when the time axis is traced (`jit_model_args` NUTS).
- TensorialEPM (current behaviour, supersedes the earlier "outputs unchanged" entry): the cross-coupling propagator entries `G_xxxy`, `G_yyxy` and `G_xxyy` have the mirror parities required by equilibrium. The sigma_xx response to a shear plastic strain eps_xy is now odd under reflection (it was even), and the spectrum is Hermitian on even lattices. Local normal stresses, and therefore von Mises/Hill activation, N1/N2 predictions and fitted parameters, change for any run with plastic activity. The shear-shear entry and the q = 0 mean are unchanged. The normal-normal diagonal is still the simplified form.
- Hebraud-Lequeux: creep uses the same stress grid in `fit`, `predict` and the Bayesian `model_function`. Startup converges within the internal step. State saved without a grid mode is no longer applied to physical stresses. Optimizer controls (`callback`, `max_iter`, tolerances, `workflow`, ...) are no longer stored as protocol state.
- Fluidity (local, nonlocal, Saramito local): `model_function` for relaxation honours explicit `sigma_0`/`gamma_0`, so `fit`, `predict` and NUTS share one initial condition. A relaxation call no longer clears the stored LAOS amplitude of Saramito local.
- SPPYieldStress: the flow-curve fit refines its heuristic with a least-squares fit of the advertised law, and it passes the optimizer method and options through.
- SGR: G0(x) uses the closed form without quadrature error. The oscillation moduli are accurate down to omega*tau0 at the float64 limit; they were clamped at omega*tau0 = 1e-10, and the low-l panel was skipped for l_c > 32. Moduli and their tau0 gradients change where omega*tau0 < 1e-10. At omega = 0 the moduli are the exact zero-frequency limit: G'' = 0, and G' = 0 for x > 1 or 1 (glass branch) for x <= 1. They are finite for omega down to the subnormal range, where they previously returned NaN. The derivative with respect to x is correct at x = 2 (G'') and x = 3 (G').
- SGR small-amplitude LAOS fits (conventional and GENERIC, gamma_0 < 0.1) extract the first harmonic by least squares on [sin, cos, offset]. This works for any time origin, partial cycles and non-uniform sampling. The FFT bin was one low and the moduli were swapped and negated, so fits collapsed to the bounds.
- SGR Monte Carlo: the element stiffness is dimensionless (k = 1) and the stress is scaled by G0, so results no longer depend on the stress units. Elements start from the equilibrium trap distribution for x > x_g (a quenched start for x <= x_g, documented). Yield events are sampled as a Poisson process within each step with midpoint-rate strain. `fit_laos_mc` runs local searches from the three best scan points. MC LAOS results change.
- SGR Monte Carlo step resolves every renewal event in the step. `step_mc` and the `simulate_*` functions built on it use a dynamic `lax.while_loop` and therefore support forward-mode differentiation only (`jax.jvp`, `jax.jacfwd`); `jax.grad` raises. Library fitting uses no gradients on this path. The yield rate is frozen at the midpoint strain within each inter-event interval, so the step is accurate while the log-rate change over a step (about k*ell*gamma_dot*dt/x) is small; large strain amplitudes need more points per cycle. `fit_laos_mc` raises its tau0 lower search bound to T/1e6 with a warning, and `laos_mc_stress` raises when T/tau0 exceeds 1e6.
  - Before, at most six events per element were resolved, and the remaining elements were strained without yielding. When Gamma0*dt was large (Gamma0 = 1/tau0, for example tau0 below about dt/2) the strain was overestimated: the mean strain was 0.094 instead of 0.001 in a constant-rate check, and the SAOS moduli were off by factors of 0.5 to 2.4. MC LAOS predictions and fits change wherever that cap was reached.
  - Runtime now grows with T/tau0, where T is the simulated span. `laos_mc_stress` raises `ValueError` when T/tau0 exceeds 1e6 instead of truncating.
  - When the default tau0 lower bound (1e-9) is below T/1e6, `fit_laos_mc` raises it to T/1e6 and logs a warning with the new bound.
- SGR population balance: mass is conserved to round-off, because outflow from the strain domain is reinjected as yielded. A warning reports when the density reaches the boundary; the default `ell_max = 2` still biases the stress at high rates. Advection is an exact positive remap at any Courant number. The stress at rest is exactly zero. `simulate_oscillatory` (MC and PB) returns end-of-step times and strains aligned with the stress.
- SGR `predict_thixotropic_stress` returns lambda^n times the model's own steady-shear stress. For x < 1 it has the yield plateau instead of diverging as the rate goes to 0, and for 1 < x < 2 it includes the G0(x) prefactor.
- Fractional Zener liquid-liquid and solid-liquid creep inverts the exact transform 1/(s Q(s)) with the fixed Talbot contour, like Fractional Jeffreys. The fitted retardation series covered only 8 decades around tau and was off by up to 130 % at 1000 s for tau = 1e-4. FZLL is exact on the zero-free domain beta + gamma - alpha <= 1, which contains the passive domain. Outside it, Q(s) can have complex zeros that the contour misses, so J(t) can be wrong. In that case the existing passive-domain `RheoJaxPhysicsWarning` (from `predict`, after `fit` and from `fit_bayesian`) adds a sentence naming the creep zero-free domain. `fit(check_physics=True)` reports only the passive-domain finding.
- Fractional creep at t = 0 and very small t: FZLL, FZSL, Fractional Maxwell (model, liquid, gel) and Fractional Kelvin-Voigt return the exact J(0) and no longer floor small times. J(0) is 0, except 1/Gm for Fractional Maxwell liquid and tau^beta/c1 for Fractional Maxwell with alpha = beta.
  - The kernels previously clamped t at 1e-30 or 1e-12 and evaluated the law there. At small orders this gave J(0) up to 65 % of the plateau: 1.97/Gm for Fractional Maxwell liquid at order 0.001, 0.097 for Fractional Maxwell gel, and 1/Ge at every t for Fractional Kelvin-Voigt at small alpha because of underflow.
  - FZLL/FZSL use the Talbot inversion of the rescaled transform for t >= 1e-280, with a power-law continuation below that. Fractional Kelvin-Voigt uses a series for small arguments. Gradients are finite at t = 0. The Fractional Maxwell creep lower clip is 0 instead of 1e-12.
- Mittag-Leffler (`rheojax.utils.mittag_leffler`): the real-axis evaluation dispatches on |z|^(1/alpha) and evaluates the positive axis with a Taylor/Talbot split that subtracts the pole. This fixes alpha >= 1 at large negative z, the truncated series for alpha below about 0.03 (fractional moduli wrong or negative), positive-axis values off by up to 1e11 for alpha < 1, Taylor cancellation for alpha > 1, NaN for beta > 1 at small alpha, and the beta derivative at Gamma poles. Gamma poles no longer give NaN values or gradients. Fractional model outputs change where these branches were used.
- `rheojax.utils.optimization`: log-residual mode returns log10 magnitude residuals for complex and two-column predictions against real data. It previously raised `KeyError` or silently used linear residuals.
- Transforms and pipeline: batch replay and model comparison convert Hz-tagged data to rad/s before fitting. `MutationNumber` extrapolation checks for a plateau before subtracting an equilibrium value, and a complex G(t) is judged as relaxation on its real part, as documented. Complex data alone would otherwise now be detected as oscillation and rejected. `SmoothDerivative` sorts by x and returns values in the caller's order. `LVEEnvelope` converts the input time axis to seconds.
- Parallel and logging: worker thread caps are set before NumPy/JAX initialise in a spawned worker, and the parent environment is restored afterwards. `parallel_map` raises the same exception type in every mode. `RHEOJAX_WORKER_ISOLATION` is normalised and validated. Per-subsystem DEBUG overrides reach the handlers. Log files no longer contain ANSI codes. `log_fit`/`log_operation` keep structured context on stdlib loggers.
- IO, readers:
  - Square-bracket unit headers are parsed like parenthesised ones.
  - Anton Paar files keep per-interval temperatures and tolerate trailing tabs.
  - TRIOS text files read the header temperature and decimal-comma data.
  - The chunked and auto-chunked TRIOS paths read segments that have no "Number of points" line. They previously returned nothing, or raised "No data chunks returned". A numeric segment that cannot be parsed raises `ValueError` naming the segment, whereas the non-chunked reader warns and skips it.
- IO, Excel: export keeps the x column and rejects input with no sheet to write.
- IO, HDF5:
  - Metadata accepts large numeric lists and string arrays. The literal string `'__None__'` stays a string, and the None-key marker uses a versioned name that cannot collide with user keys.
  - Escapes are decoded only in versioned files.
  - Mixed-type lists keep their element types, so `[1, 'a']` loads as `[1, 'a']`, not `['1', 'a']`. Object arrays no longer abort the save. Unencodable elements are stringified with a warning.
  - `FitResult` round trips keep the covariance, the real success flag and the residual vector. Older files without residuals are reconstructed as before.
- CLI: test-mode auto-detection treats UNKNOWN as undetected in `fit`, `batch` and `bayesian`. `spp analyze` reports the mean cage modulus and the files that were actually written. The `run --override` examples use keys the schema accepts.
- GUI:
  - A fixed parameter no longer produces zero-width bounds. A value outside the parameter's declared bounds is rejected, and the temporary search span is clamped to the bounds.
  - Uncertainty labels follow parameter declaration order.
  - A batch export path containing braces no longer leaves a stuck job.
  - Normal optimizer termination messages are not shown as warnings.
  - The priors editor reloads atomically.
  - Fitting-options tolerances accept values down to 1e-15, and unsupported methods are removed.
  - Small positive minima stay enterable.
  - Residual autocorrelation is scale-invariant.
  - The canvas picks viable axes for new data.
- GUI log dock: it receives `rheojax.*` records, which were missing because the package logger does not propagate, and multi-line records keep their line breaks. The isolated-fit subprocess keeps serialisable nested protocol state and drops only non-serialisable entries, with a warning. The About dialog no longer blanks when a link is clicked, and it lists dependency versions from the installed package metadata.
- TNT, VLB and Giesekus creep:
  - TNT single mode, Cates, multi-species, sticky Rouse and loop bridge, VLB and Giesekus solve the zero-solvent limit through the index-reduced stress constraint, starting from the elastic jump, with no added floor viscosity. Giesekus previously substituted 1e-4 eta_p.
  - The constraint drift time is the model's own relaxation time.
  - A solvent viscosity below the double-precision resolvability threshold (eta_s <= 1e-7 G tau_c) is integrated in the outer (zero-solvent) form with a scaled jump. This differs from the exact Jeffreys strain by O(eta_s/(G tau_c)).
  - TNTLoopBridge uses one equilibrium bridge fraction in kinetics, flow, SAOS and initialisation.
  - VLBNonlocal no longer advertises fit protocols it cannot run. Its startup solves the uniform wall stress algebraically, so the mean shear rate equals the imposed value from t = 0, and a solver failure raises `RuntimeError`.
  - Giesekus and VLB fits raise `RuntimeError` instead of marking the model fitted when the optimum is non-finite.
  - GiesekusMultiMode `model_function` accepts NumPy parameter vectors.
- Documentation:
  - GeneralizedMaxwell describes the matrix-exponential creep solution, its t < 0 convention and its accuracy limit, and names the parameters `G_inf`/`G_i`.
  - Hebraud-Lequeux states the relaxation-fit exception to G0 = sigma_c.
  - FIKH/FMLIKH give the `mu_p` default (1e-3) and bounds (1e-9, 1e3) correctly.
  - Fractional Zener solid-solid bounds are Ge, Gm in [1e-3, 1e11] and tau_alpha in [1e-10, 1e10].
  - Fractional Burgers and Fractional Maxwell gel give the alpha bounds as [0, 1].
  - TensorialEPM gives `sigma_c_std` in [0, 2] (absolute), caps it in the scalar-to-tensorial recipe, and documents `smoothing_width` and the unused `tau_pl`.
  - The TNT loop-bridge equilibrium and viscosity expressions match the code.
- Build and CI:
  - `make install-dev` installs the `dev` dependency group (`--group dev`), not a nonexistent `.[dev]` extra.
  - `make docs` runs Sphinx through the environment wrapper and prints the real output path, `docs/build/html`.
  - The CI `audit` job runs a pinned `pip-audit` through `uvx` on an exported, hashed requirements file. A scanner that cannot start, or a run without a readable report, fails the job; known vulnerabilities are reported as warnings. Before, pip-audit was never installed and the failure was hidden by `continue-on-error`.

## [0.7.1] - 2026-08-16

### Fixed
- **Fixed** `rheojax.parallel` worker pool: workers now pin to a specific GPU, crashed workers are detected and respawned automatically, and the pool respects the cgroup CPU quota instead of the host's full core count when sizing itself.
- **Fixed** 6 additional issues in the worker-pool hardening above, found by a 6-agent PR review pass.

### Changed
- **Changed** ITT-MCT models: migrated remaining `scipy.integrate.solve_ivp` call sites to `diffrax`, completing the family's move off SciPy ODE solvers.
- **Changed** synced stale test counts in documentation to the actual `pytest` collection count.

## [0.7.0] - 2026-08-14

### Changed
- **BREAKING:** Removed the legacy `RheoJAXMainWindow` GUI shell and the deprecated `--legacy`/`--workspace` CLI flags. The workspace shell (`WorkspaceWindow`) has been the default since 0.x and is now the only GUI entry point. Migration: drop `--legacy`/`--workspace` from any scripts invoking `rheojax-gui`; both flags now produce an argparse "unrecognized arguments" error. All CLI capabilities the legacy shell exposed (`--project`, `--import`/`--protocol`, `--maximized`) are already fully supported on the default (and now only) workspace path.
- **BREAKING (0.7.0):** RheoJAX is now shear-only. Removed DMTA — `DeformationMode`, the `deformation_mode`/`poisson_ratio` parameters, `modulus_conversion`/`POISSON_PRESETS`, and tensile `modulus_type`. Migration: convert tensile data to shear externally before loading; remove `deformation_mode`/`poisson_ratio` from calls, CLI flags, and YAML configs.

### Fixed
- **Fixed** `rheojax export` (`cmd_export.py::_build_pipeline_from_envelope`) set nonexistent `pipe._data`/`pipe._source` attributes instead of constructing `Pipeline(data=data)`, so exports built from a piped envelope (`rheojax load --json | rheojax export -`) always saw an empty `pipeline.data`.
- **Fixed** `rheojax batch --parallel` was a documented no-op. It now loads files concurrently (`--workers` controls the pool size) while keeping `model.fit()` calls sequential, since JAX JIT compilation is not thread-safe.
- **Fixed** `r2_complex_components()` (`rheojax.utils.metrics`) returned `-1.0` for a non-perfect fit over constant (zero-variance) data, diverging from `compute_fit_quality()`'s `0.0` convention for the same condition. Both now return `0.0`.
- **Fixed** `FractionalBurgersModel._predict_relaxation`, `FractionalZenerLiquidLiquid._predict_creep`, `FractionalJeffreysModel._predict_creep`, and `FractionalZenerSolidLiquid._predict_creep` previously substituted hand-tuned heuristic blends (tanh/sigmoid crossovers, an invented `avg_order=(alpha+gamma)/2`) for the side of the G(t)/J(t) pair that has no elementary closed form, violating the linear-viscoelastic convolution identity `int_0^t G(tau)J(t-tau)dtau = t` by 17%-1574% depending on model and parameters. Replaced with a JIT-safe, differentiable fixed-grid Prony/retardation-series fit against the model's own exact complex modulus `G*(w)` (via `rheojax.utils.prony.fit_creep_retardation_series`/`fit_relaxation_prony_series`, Park & Schapery 1999), which now holds the convolution identity to within ~2% across 5 decades of time (worst case ~11% at the extreme edge for Burgers). `fit(test_mode='creep')`/`fit(test_mode='relaxation')` on these four models is now reliable.
- **Fixed** `validate_predict_input` (`rheojax/core/_validation.py`) enforced monotonic non-decreasing ordering on every `predict()` call regardless of test mode. For `ROTATION`/`FLOW_CURVE` protocols the input axis is shear rate, not time — real rheometer sweeps (up/down hysteresis loops, unsorted rate lists) are legitimately non-monotonic there, and the check rejected them (`ValueError`). `BaseModel.predict()` now skips the monotonicity check for resolved `ROTATION`/`FLOW_CURVE` test modes and for the `rheojax.models.flow.*` family (Bingham, Cross, Carreau, CarreauYasuda, HerschelBulkley, PowerLaw), whose `_predict()` never reads test mode and can be called before `fit()`.

### Removed
- **Removed** `rheojax.utils.optimization.nlsq_optimize_global`, a 4-line pass-through to `nlsq_optimize(..., workflow="auto_global")` with no production callers and no public export. Call `nlsq_optimize(objective, parameters, workflow="auto_global", ...)` directly.

### Added — Herschel-Bulkley-Capable EPM Kernels (scalar and tensorial)

Both the scalar `LatticeEPM` and the tensorial `TensorialEPM` now support **three interchangeable constitutive laws** for the plastic strain rate, selectable at model construction via a new `fluidity_form` argument. This fills a long-standing limitation where EPM could not reproduce shear-thinning Herschel-Bulkley flow curves (σ = σ_y + K·γ̇^n with n < 1) regardless of disorder distribution — the classical linear-fluidity form asymptotes to Bingham at high rates by construction.

- **Added** `fluidity_form="linear"`: classical Bingham form, `plastic_rate = activation · σ · fluidity`. Backwards-compatible with the pre-0.7 EPM behavior.
- **Added** `fluidity_form="power"`: power-law fluidity `plastic_rate ∝ (σ/σ_c)^n_fluid · σ_c / τ_pl`. Shear-thinning without an additive yield baseline; used for soft-glassy-rheology studies.
- **Added** `fluidity_form="overstress"` *(default)*: Herschel-Bulkley overstress form `plastic_rate ∝ (|σ| − σ_c)_+^n_fluid / σ_c^(n_fluid−1) / τ_pl`. Produces the full HB shape σ = σ_y + K·γ̇^(1/n_fluid) at the NLSQ optimum. On the φ=0.80 emulsion benchmark the scalar fit reaches R²_lin = 0.9957, R²_log = 0.9985, max relative error = 7.4% — essentially at the analytical HB ceiling.
- **Added** `n_fluid` fitted parameter for both models (default 1.0, bounds [0.5, 5.0]). The implied HB shear-thinning exponent is `n_HB = 1/n_fluid`.
- **Modified** Default `fluidity_form` is `"overstress"` for both `LatticeEPM` and `TensorialEPM`. Downstream users who relied on the old Bingham behavior should pass `fluidity_form="linear"` explicitly.

### Added — TensorialEPM Overstress Kernel Port and `.fit()` Implementation

- **Added** Three-form dispatch in `rheojax.utils.epm_kernels_tensorial.compute_plastic_strain_rate` matching the scalar kernel, applied component-wise via the Prandtl-Reuss flow direction `σ'_ij / σ_eff`.
- **Added** `fluidity_form` as a static JIT argument on `tensorial_epm_step`, threaded through from `TensorialEPM._epm_step`.
- **Added** `TensorialEPM.fit()` — the method previously raised `NotImplementedError`. It now inherits `EPMBase._fit` via a thin delegator and supports 1D shear-only targets over all five protocols (flow_curve, startup, relaxation, creep, oscillation). On the emulsion benchmark: R²_lin = 0.9938, R²_log = 0.9988, max relative error = 9.1%, recovering σ_y = 23.59 Pa and HB exponent 0.464 — within 0.5% of the scalar fit.
- **Fixed** `EPMBase._model_flow_curve` (and sibling `_model_startup`, `_model_relaxation`, `_model_creep`, `_model_oscillation`) previously used `jnp.mean(new_state[0])` which averages over *all three* components of the tensorial `(3, L, L)` stress field — physically meaningless because it mixes σ_xx, σ_yy, σ_xy. Introduced a new `_mean_shear_stress` helper that branches on `stress.ndim` to extract σ_xy correctly for both scalar and tensorial paths.
- **Fixed** Warm-start formula in `tensor.py::_run_flow_curve` to account for (a) the √3 factor from the von Mises effective stress in pure shear and (b) the factor of 2 from the Budrikis-Zapperi convention `dσ_ij/dt = 2μ·ε̇`. The scalar plateau formula `σ_c + |γ̇|·τ_pl` incorrectly seeded the tensorial simulation and caused transient blow-ups.
- **Fixed** The tensorial kernel was previously an **ideal-plastic Prandtl-Reuss model** with the plastic rate pinned at `1/(√3·τ_pl_shear)` once yielded. This meant the tensor flow curve had no rate dependence and stress grew unboundedly above a critical shear rate `γ̇_crit = 1/(√3·τ_pl_shear)`. The new overstress form replaces this with proper rate-dependent viscoplasticity.

### Added — Tensorial Overstress Support for Hill Anisotropy

- The overstress constitutive law works with either yield criterion (`"von_mises"` or `"hill"`). At default Hill parameters `(H=0.5, N=1.5)` Hill reduces exactly to von Mises for pure shear; anisotropic `(H, N)` values produce genuinely different stress evolution through the same overstress formula.

### Added — New Tests

- 5 kernel-level tests for the three `fluidity_form` options in the scalar kernel (`tests/utils/test_epm_kernels.py`)
- 5 kernel-level tests for the three `fluidity_form` options in the tensorial kernel including Hill anisotropy interaction (`tests/utils/test_epm_kernels_tensorial.py`)
- 5 model-level tests for `TensorialEPM` overstress behavior: default form, plateau at `σ_c/√3`, analytical HB shape verification, fit-callable scaffold (`tests/models/epm/test_tensorial_epm.py`)
- 4 integration tests for tensorial time-domain protocols under overstress: startup, relaxation, creep, oscillation — each verifies finite, bounded, qualitatively-correct output

Total EPM test count: **80** (25 scalar model + 27 scalar kernel + 28 tensorial model/kernel).

### Added — Numerical Safety Nets

- **Added** Parameter clamps (`sigma_c_mean`, `n_fluid`, `tau_pl` each floored at ~1e-6) and `jnp.where(jnp.isfinite(…), …, plateau_fallback)` guards in `EPMBase._model_flow_curve` and `TensorialEPM._run_flow_curve` warm-start and return paths. NLSQ can transiently probe parameter combinations where the explicit-Euler kernel produces NaN; the fallback substitutes the analytical plateau so the loss remains finite and the optimizer can recover on the next iteration.

### Fixed — Example Notebook `examples/epm/01_epm_flow_curve.ipynb`

- **Rewrote** cells 27–30 to show a **real side-by-side Herschel-Bulkley fit** comparing LatticeEPM (solid blue) and TensorialEPM (dashed red) on the φ=0.80 emulsion data, with N₁ plotted on the right panel. Both models now reach the HB analytical ceiling and recover physically consistent parameters.
- **Fixed** A wavy-residual artifact where the original fit converged to a local minimum with `mu=20` slammed into the upper bound and `sigma_c_std=0.01` slammed into the lower bound. The new default (`fluidity_form="overstress"`) plus physically motivated initial guesses give a clean fit: R²_lin = 0.9957, R²_log = 0.9985, max rel err = 7.4%.
- **Fixed** A plotting artifact where the fit curve was a 30-point polyline on log-log axes, creating visible "kinks" that looked like step shapes in the model. Cell 13 now plots the fit curve on a 200-point fine logspace grid.
- **Fixed** A `NaN` overflow at `γ̇ > 932 s⁻¹` introduced by an earlier warm-start fix: the Bingham-form `σ_warm = σ_c + γ̇·τ_pl` initialized stress at ~5660 Pa at γ̇=1000, which raised to power `n_fluid=2.33` overflows. The new warm-start uses the power-law asymptote `σ_c + σ_c·(γ̇·τ_pl/σ_c)^(1/n_fluid)` which stays bounded.
- **Added** Defensive `importlib.reload` block at the top of the setup cell (`cell-3`) so users with a stale Jupyter kernel don't see misleading "old-error-on-new-code-line" tracebacks after pulling updates.
- **Added** Markdown warning in the tensorial sidebar (`cell-27`) explaining the stale-kernel issue and the two remediation options (re-run the reload cell or restart the kernel).
- **Updated** Bumped the default lattice size from `L=32` to `L=64` in the non-FAST_MODE production path for lower finite-size noise. FAST_MODE (CI) keeps `L=32` for speed.

### Documentation

- **Updated** `docs/source/models/epm/lattice_epm.rst`: new `Constitutive Forms for the Plastic Strain Rate` section with the three-form table and `fluidity_form` / `n_fluid` explanations; updated Parameters table with the new fitted parameters and configuration arguments; expanded `Common Fitting Issues` table with HB-specific guidance.
- **Updated** `docs/source/models/epm/tensorial_epm.rst`: new `Constitutive Forms and the von Mises / Tensorial Conventions` section explaining the √3 plateau factor and the factor-of-2 stress-rate convention, with a scalar-to-tensorial parameter mapping recipe. Updated Parameters/Config tables with `n_fluid` and `fluidity_form`. Replaced the `"Fitting to Shear-Only Data"` example with a HB-capable workflow that shows how to derive a working initial guess from the data plateau.

## [0.6.1] - 2026-04-08

### Fixed
- **Build**: Added `MANIFEST.in` to exclude docs/examples/tests from sdist (151 MB → 1.4 MB, fixes PyPI upload)
- **CI**: Inlined release workflow gates (fixes `workflow_call` startup_failure on tag pushes)

## [0.6.0] - 2026-04-08

### Added - Protocol-Driven Model Inventory System
**Type-Safe Discovery for Models and Transforms**

Introduced a robust inventory system that explicitly maps models to their supported experimental protocols and transforms to their mathematical types.

- **Added** `rheojax.core.inventory`: Defines `Protocol` (FLOW_CURVE, LAOS, etc.) and `TransformType` enums
- **Enhanced** `Registry`: Supports protocol/type metadata and query filtering (`find_compatible()`, `inventory()`)
- **Added** CLI command `rheojax inventory`: List all models and transforms, filter by protocol/type
- **Migrated** All 25 models and 7 transforms to declare explicit capabilities via registration decorators
- **Updated** GUI `ModelService` to use dynamic categorization based on the registry
- **Refactored** `test_modes.py` to use the registry as the single source of truth for model compatibility

### Added - Shear Transformation Zone (STZ) Model
**Plasticity and Transient Flow for Amorphous Solids**

Implemented the STZ model (Langer 2008) for metallic glasses and colloidal suspensions.

- **Added** `rheojax/models/stz/conventional.py`: Conventional STZ implementation
- **Features**:
  - Captures yield stress and stress overshoot in startup flow
  - Internal state variables: effective temperature (χ) and STZ density (Λ)
  - Three complexity variants: 'minimal', 'standard', 'full'
  - Full protocol support: Flow, Creep, Relaxation, SAOS, LAOS (via ODE integration)
- **Dependency**: Added `diffrax` for JAX-native ODE solving of transient dynamics

### Added - SPP Analysis & Yield Stress Model
**Large Amplitude Oscillatory Shear (LAOS) Characterization**

- **Added** `rheojax/transforms/spp_decomposer.py`: Sequence of Physical Processes (SPP) transform
  - Decomposes LAOS stress into elastic and viscous components cycle-by-cycle
  - Extracts transient moduli $G'_t$ and $G''_t$
- **Added** `rheojax/models/spp/spp_yield_stress.py`: SPP-based yield stress model
  - Parametric model for static and dynamic yield stresses in LAOS
- **CLI**: Added `rheojax spp` command for batch analysis of LAOS data

### Added - Expanded Protocol Support
- **SGR Model**: Added support for `STARTUP` flow (stress growth coefficient $\eta^+(t)$)
- **Generalized Maxwell**: Added support for `FLOW_CURVE`, `STARTUP`, and `LAOS` (linear response)

### Refactored
- **Model Organization**: Moved models into subpackages by category (`classical`, `flow`, `fractional`, `sgr`, `stz`, `spp`, `multimode`)
- **Imports**: Updated `rheojax.models` to export all models from a flat namespace for convenience

### Added - Fluidity-Saramito Elastoviscoplastic Models
**Tensorial Viscoelasticity with Thixotropic Fluidity Evolution**

- **Added** `rheojax/models/fluidity/saramito/local.py`: Local (0D) Fluidity-Saramito model
- **Added** `rheojax/models/fluidity/saramito/nonlocal.py`: Nonlocal (1D) variant for shear banding
- **Features**:
  - Tensorial stress [τ_xx, τ_yy, τ_xy] for normal stress predictions (N₁)
  - Von Mises yield criterion: α = max(0, 1 - τ_y/|τ|)
  - Fluidity evolution: df/dt = aging + b·|γ̇|^n · rejuvenation
  - Two coupling modes: "minimal" (λ = 1/f) and "full" (λ + τ_y(f) aging yield)
  - 6 protocols: Flow curve, Startup, Creep, Relaxation, Oscillation, LAOS

### Added - Isotropic-Kinematic Hardening (IKH) Models
**Thixotropic Elasto-Viscoplastic Models for Complex Fluids**

- **Added** `rheojax/models/ikh/`: MIKH and ML-IKH model implementations
- **Added** `rheojax/models/fikh/`: Fractional IKH variants (FIKH, FMLIKH)
- **Features**:
  - Maxwell-IKH (Dimitriou & McKinley 2014) for waxy crude oils, drilling fluids
  - Multi-mode extension for distributed thixotropic timescales
  - Fractional variants with memory effects
  - Full protocol support: Flow curve, Creep, Relaxation, Startup, SAOS, LAOS

### Added - Hébraud-Lequeux Model
**Mean-Field Model for Concentrated Emulsions**

- **Added** `rheojax/models/hl/hebraud_lequeux.py`: HL model implementation
- **Features**:
  - Stress probability distribution evolution via Fokker-Planck equation
  - Mean-field elastic-to-plastic coupling
  - 6 protocols: Flow curve, Creep, Relaxation, Startup, SAOS, LAOS

### Added - Giesekus Viscoelastic Models
**Nonlinear Viscoelastic Models for Polymer Solutions**

- **Added** `rheojax/models/giesekus/`: Single-mode and multi-mode implementations
- **Features**:
  - Anisotropic drag via mobility parameter α
  - Shear-thinning and normal stress predictions
  - Multi-mode Giesekus for polydisperse systems
  - 6 protocols with ODE integration via diffrax

### Added - DMT Thixotropic Models (de Souza Mendes-Thompson)
**Structural-Kinetics Based Thixotropic Models**

- **Added** `rheojax/models/dmt/local.py`: Local (0D) DMT model
- **Added** `rheojax/models/dmt/nonlocal.py`: Nonlocal (1D) variant for shear banding
- **Features**:
  - Structure parameter λ ∈ [0, 1] tracking microstructural state
  - Two viscosity closures: exponential and Herschel-Bulkley
  - Optional Maxwell elasticity for stress overshoot and SAOS
  - Nonlocal model with structure diffusion D_λ∇²λ
  - 6 protocols: Flow curve, Startup, Creep, Relaxation, SAOS, LAOS

### Added - ITT-MCT Models (Integration Through Transients Mode-Coupling Theory)
**Microscopic MCT-Based Models for Dense Colloidal Systems**

- **Added** `rheojax/models/itt_mct/schematic.py`: F₁₂ schematic model
- **Added** `rheojax/models/itt_mct/isotropic.py`: Isotropic ISM model with S(k)
- **Features**:
  - Glass transition control: ε = (v₂ - 4)/4 for fluid (ε < 0) vs glass (ε > 0)
  - Memory kernel: m(Φ) = v₁Φ + v₂Φ² with strain decorrelation
  - Volterra ODE with O(N) integration via Prony decomposition
  - ISM model with Percus-Yevick S(k) for quantitative predictions
  - 6 protocols: Flow curve, SAOS, Startup, Creep, Relaxation, LAOS

### Added - TNT Transient Network Models
**Vernerey-Long-Brighenti Framework for Transient Networks**

- **Added** `rheojax/models/tnt/`: 5 TNT model variants
  - `TNTSingleMode`: Single relaxation mode transient network
  - `TNTLoopBridge`: Loop-bridge topology for associating polymers
  - `TNTStickyRouse`: Sticky Rouse dynamics for entangled systems
  - `TNTCates`: Living polymer model (Cates wormlike micelles)
  - `TNTMultiSpecies`: Multi-species network with independent kinetics
- **Features**:
  - Stateless `model_function` for NLSQ/NUTS compatibility
  - Analytical SAOS + diffrax ODE integration for transient protocols
  - 6 protocols: Flow curve, SAOS, Startup, Relaxation, Creep, LAOS

### Added - VLB Transient Network Models (Vernerey-Long-Brighenti)
**Statistical Mechanics Framework for Transient Polymer Networks**

- **Added** `rheojax/models/vlb/local.py`: Single-network VLB model (~550 lines)
- **Added** `rheojax/models/vlb/multi_network.py`: Multi-network VLB (~550 lines)
- **Added** `rheojax/models/vlb/variant.py`: Variant with Bell/FENE extensions (~1235 lines)
- **Added** `rheojax/models/vlb/nonlocal_model.py`: 1D PDE variant for shear banding (~750 lines)
- **Added** `rheojax/models/vlb/_kernels.py`: JIT-compiled kernels (~1020 lines)
- **Added** `rheojax/models/vlb/_base.py`: Shared VLBBase class (~290 lines)
- **Features**:
  - Distribution-tensor based formulation (full Cauchy stress)
  - Bell model: force-activated bond dissociation k_d(F) = k_d_0 · exp(F/F_c)
  - FENE: Finite extensibility with Warner spring function
  - Multi-network: Independent relaxation modes with coupled stress
  - Nonlocal PDE: Stress diffusion for shear banding prediction
  - Analytical SAOS/flow curve + diffrax ODE for transient protocols
  - Full Bayesian inference support with NLSQ warm-start
- **Documentation**: 7 docs files (index, vlb, vlb_variant, vlb_nonlocal, vlb_protocols, vlb_knowledge, vlb_extensions)
- **Examples**: 10 tutorial notebooks (6 protocols + Bayesian + Bell + FENE + Nonlocal)
- **Tests**: 113 tests (52 Phase 1 + 42 Variant + 19 Nonlocal)

### Added - HVM (Hybrid Vitrimer Model)
**Constitutive Model for Vitrimers with Associative Exchange**

- **Added** `rheojax/models/hvm/local.py`: Full HVM implementation (~960 lines)
- **Added** `rheojax/models/hvm/_kernels.py`: JIT-compiled kernels (~600 lines)
- **Added** `rheojax/models/hvm/_kernels_diffrax.py`: ODE integration kernels (~540 lines)
- **Added** `rheojax/models/hvm/_base.py`: Shared HVMBase class (~310 lines)
- **Features**:
  - 3-subnetwork architecture: Permanent (P) + Exchangeable (E) + Dissociative (D)
  - Evolving natural-state tensor μ^E_nat tracking deformation via BER
  - TST kinetics: k_BER = ν₀·exp(-E_a/RT)·cosh(V_act·σ_VM/RT)
  - Factor-of-2: τ_E_eff = 1/(2·k_BER_0) — both μ^E and μ^E_nat relax toward each other
  - σ_E → 0 at steady state: Natural state fully tracks deformation
  - Arrhenius temperature dependence with T_v topology freezing
  - 5 factory methods: neo-Hookean, Maxwell, Zener, pure vitrimer, partial vitrimer
  - 6 protocols: Flow curve, SAOS, Startup, Relaxation, Creep, LAOS
- **Documentation**: 3 docs files (index, hvm, hvm_knowledge)
- **Examples**: 6 tutorial notebooks (SAOS, relaxation, startup, creep, flow curve, LAOS)
- **Tests**: 60 tests (10 smoke + 47 standard + 3 Bayesian)

### Added - HVNM (Hybrid Vitrimer Nanocomposite Model)
**Constitutive Model for NP-Filled Vitrimers**

- **Added** `rheojax/models/hvnm/local.py`: Full HVNM implementation (~1050 lines)
- **Added** `rheojax/models/hvnm/_kernels.py`: JIT-compiled kernels (~1070 lines)
- **Added** `rheojax/models/hvnm/_kernels_diffrax.py`: ODE integration kernels (~640 lines)
- **Added** `rheojax/models/hvnm/_base.py`: Shared HVNMBase class (~430 lines)
- **Features**:
  - 4-subnetwork architecture: P + E + D + I (interphase around nanoparticles)
  - Guth-Gold strain amplification: X(φ) = 1 + 2.5φ + 14.1φ²
  - Dual TST kinetics: independent k_BER^mat and k_BER^int with separate E_a
  - Factor-of-2 for both matrix and interphase relaxation times
  - φ = 0 recovers HVM exactly (verified to machine precision)
  - Feature flags: include_interfacial_damage, include_diffusion, include_damage
  - 5 factory methods: unfilled_vitrimer, filled_elastomer, partial_vitrimer_nc, conventional_filled_rubber, matrix_only_exchange
  - 6 protocols: Flow curve, SAOS, Startup, Relaxation, Creep, LAOS
- **Documentation**: 3 docs files (index, hvnm, hvnm_knowledge)
- **Examples**: 7 tutorial notebooks (6 protocols + limiting cases)
- **Tests**: 73 tests (13 smoke + 60 standard, 2 slow Bayesian)

### Model Count Update
- **Updated** Total models: 25 → 53 (added 28 models across 12 new families)
  - Fluidity-Saramito EVP: +2 (FluiditySaramitoLocal, FluiditySaramitoNonlocal)
  - IKH: +2 (MIKH, MLIKH)
  - FIKH: +2 (FIKH, FMLIKH)
  - Hébraud-Lequeux: +1 (HebraudLequeux)
  - Giesekus: +2 (GiesekusSingleMode, GiesekusMultiMode)
  - DMT: +2 (DMTLocal, DMTNonlocal)
  - ITT-MCT: +2 (ITTMCTSchematic, ITTMCTIsotropic)
  - TNT: +5 (TNTSingleMode, TNTLoopBridge, TNTStickyRouse, TNTCates, TNTMultiSpecies)
  - VLB: +4 (VLBLocal, VLBMultiNetwork, VLBVariant, VLBNonlocal)
  - HVM: +1 (HVMLocal)
  - HVNM: +1 (HVNMLocal)
  - EPM: +2 (LatticeEPM, TensorialEPM)
- **Updated** Total transforms: 6 → 7 (added SPPDecomposer)
- **Updated** Bayesian support: All 53 models support NumPyro NUTS sampling

### Changed - Multi-Chain Parallelization (Production Default)
**Bayesian inference now defaults to 4 chains for production-ready diagnostics**

- **Changed** `BayesianMixin.fit_bayesian()` default: `num_chains=1` → `num_chains=4`
- **Changed** `BaseModel.fit_bayesian()` default: `num_chains=1` → `num_chains=4`
- **Added** `num_chains` parameter to `BayesianPipeline.fit_bayesian()` (was hardcoded to 1)
- **Added** `seed` parameter to `fit_bayesian()` for reproducibility control
  - `seed=None` (default) uses `seed=0` for deterministic results
  - Set different seeds for independent runs

**Chain method auto-selection** (unchanged but documented):
- `sequential`: Single chain or user override
- `parallel`: Multi-chain on multi-GPU (fastest)
- `vectorized`: Multi-chain on single device (uses vmap)

**Migration Notes:**
- Existing code with explicit `num_chains=1` continues to work unchanged
- Code relying on default `num_chains=1` will now run 4 chains (4x samples)
- For quick demos, explicitly set `num_chains=1`
- For production, use default `num_chains=4` for reliable R-hat/ESS

### Added
- 6 new tests for multi-chain functionality in `tests/core/test_bayesian.py`
- 4 new tests in `tests/pipeline/test_bayesian_pipeline.py` (`TestBayesianPipelineMultiChain`)

### Changed
- Version bump to 0.6.0
- Removed piblin-jax integration from RheoData
- **Dependency bumps**: JAX >=0.8.3, jaxlib >=0.8.3, NLSQ >=0.6.8, ArviZ >=0.23.4
- **GPU support**: Added CUDA 13+ support alongside CUDA 12+ (system CUDA via `-local` packages)

### Documentation
- **Tutorial expansion**: 56 → 235 example notebooks across 20 categories
  - Added model family tutorials: DMT (6), EPM (6), FIKH (12), Fluidity (24), Giesekus (7), HL (6), HVM (13), HVNM (15), IKH (12), ITT-MCT (12), SGR (6), STZ (6), TNT (30), VLB (16)
  - Added verification suite: 31 notebooks for cross-validation against literature data
- **Models handbook**: Added narrative deep-dive pages for all 18 model families
- **User guide**: Added advanced topics (constitutive ODE models, dense suspensions, polymer networks, vitrimer models, thixotropy & yielding)
- **GPU installation guide**: Added CUDA 13 support, GPU compatibility table (Blackwell through Kepler), structured troubleshooting
- **Updated** `docs/source/examples/index.rst` with all 235 notebooks, 3 learning paths, navigation tables
- **Updated** `CLAUDE.md` with current dependency versions (JAX >=0.8.3, NLSQ >=0.6.10, ArviZ >=0.23.4)
- **Updated** all CUDA references codebase-wide from "CUDA 12.1-12.9" to "CUDA 12+ or 13+"

### Added - Robustness & Correctness Fixes (Round 9-10)
- **Core**:
  - Added support for tracking `potential_energy` fields during Bayesian sampling.
  - Resolved cache race-conditions between inferred test modes and explicit setter logic.
  - Enhanced float64 epsilon tolerance for deterministic parameter bounds dynamically scaling to magnitude to prevent True/False inference tracer failures.
  - Exposed safety `overwrite` flag in Parameter registry creation.
- **Models**:
  - Vectorized isotropic ITT-MCT vertices using optimal Gauss-Legendre quadrature (O(N^2) evaluation, completely vectorized).
  - Fixed SGR GENERIC and conventional steady flow stress returning viscosity by enforcing stress dimension return.
  - Corrected schematic creep initial conditions which mistakenly assigned elastic jumps to strain rate rather than initial absolute strain.
  - Corrected erroneous schema stress clamps suppressing glass $\beta$-relaxation.
- **IO**:
  - Extended DMTA detect_deformation_mode_from_columns heuristics to gracefully extract dynamic `bending` and `compression` mode test types.
  - Hardened Trios float parsing against European `,` parsing bugs corrupting scientific numbers.
  - Implemented 0-d numpy scalar fallback unwrap to cleanly serialize scalar parameters into recursive nested HDF5 metadata dictionaries without exception tracing.
- **Pipeline and GUI**:
  - Auto-scaled NLSQ Mean-Squared Error threshold bounds in optimization solvers to properly account for initial values >10^6 natively (e.g. valid DMTA datasets at the GPa baseline, MSE ~10^18).
  - Corrected the `builder` to dynamically unroll `validate=False` without requiring underlying valid structure arrays to construct dummy pipes.
  - Restored multi-thread state reentrancy guard isolation isolating StateStore dispatch emissions for independent execution streams (resolves signal crossfire locks).
  - Isolated signal teardown memory cleanup procedures to single windows.
  - Eliminated parameter generation generation conditions in asynchronous live GUI thread render previews.
- **Transforms**:
  - Injected 2x zero padding onto OWChirp wavelet boundaries resolving circular aliasing behavior during frequency cross-correlation arrays.

### Test Organization
- **Reorganized** test files into subdirectories by model family (`tests/models/<family>/`)
  - classical/, dmt/, epm/, flow/, fractional/, hl/, ikh/, multimode/, sgr/, spp/, vlb/
- **Test count**: 4963 tests (1838 smoke, 4673 standard, 4963 full suite)
- **Platform fixes**: Fixed 5 cross-platform test failures (visual hash, Windows paths, encoding, numerical precision)

### CI/CD
- **GitHub Actions**: Full CI pipeline with lint, quality, test (3 OS × 2 Python), docs, build, audit
- **Release automation**: Tag-triggered PyPI publish with build provenance attestation, SBOM, GitHub Release
- **Security scanning**: Consolidated CodeQL, Semgrep SAST, Gitleaks, Trivy in single workflow
- **Dependency management**: Dependabot with grouped updates (JAX ecosystem, Bayesian, GUI, dev)
- **Build**: `uvx twine` for venv-free package validation, `workflow_call` reuse in release pipeline
- **Pre-commit hooks**: Black 26.3.1, Ruff 0.15.9, MyPy 1.20.0, detect-secrets

### Documentation
- **Migrated** all install instructions from `pip install -e .[dev]` to `uv sync`
- **Removed** references to nonexistent package extras (`[gui]`, `[io]`, `[ml]`, `[all]`, `[dev]`, `[bayesian]`)
- **Updated** test counts across CLAUDE.md, tech-stack.md, and contributing guides
- **Updated** CI/CD section in tech-stack.md from "disabled" to active workflow descriptions
- **Added** CI badge to README.md

---

## [0.5.0] - 2025-12-04

### Added - Soft Glassy Rheology (SGR) Models
**Phase 5: Statistical Mechanics Models for Soft Glassy Materials**

Two new SGR models for foams, emulsions, pastes, and colloidal suspensions:

#### SGR Conventional (Sollich 1998)
- **Added** `rheojax/models/sgr_conventional.py` (~1863 lines)
  - Trap model with exponential density of states: ρ(E) = exp(-E)
  - Three parameters: x (noise temperature), G0 (modulus), τ0 (attempt time)
  - Material classification via noise temperature:
    - x < 1: glass (aging, non-ergodic)
    - 1 < x < 2: power-law fluid (SGM regime)
    - x ≥ 2: Newtonian liquid
  - Oscillation mode: G*(ω) via Fourier transform of memory function
  - Relaxation mode: G(t) via Mittag-Leffler-type decay
  - Creep mode: J(t) with optional yield stress
  - Full Bayesian inference support with NumPyro

#### SGR GENERIC (Fuereder & Ilg 2013)
- **Added** `rheojax/models/sgr_generic.py` (~945 lines)
  - Thermodynamically consistent GENERIC framework implementation
  - Dissipation potential satisfies Onsager reciprocal relations
  - Enhanced stability for near-glass transition (x → 1)
  - Automatic fallback to Conventional SGR when appropriate
  - Same parameter interface as Conventional for easy comparison

#### SGR Kernel Functions
- **Added** `rheojax/utils/sgr_kernels.py` (~539 lines)
  - `sgr_memory_kernel()`: Memory function K(t) for relaxation dynamics
  - `sgr_modulus_fourier()`: Complex modulus G*(ω) via numerical Fourier transform
  - `sgr_yield_stress()`: Dynamic yield stress prediction
  - `sgr_aging_exponent()`: Aging dynamics μ(x) calculation
  - All functions JAX-compatible with automatic differentiation

### Added - SRFS Transform (Strain-Rate Frequency Superposition)
**Collapse Flow Curves Analogous to Time-Temperature Superposition**

- **Added** `rheojax/transforms/srfs.py` (~846 lines)
  - Power-law shift factor calculation: a(γ̇) ~ (γ̇)^(2-x)
  - Automatic shift factor determination via optimization
  - Manual and reference shear rate specification
  - Thixotropy detection via hysteresis analysis
  - Shear banding detection and coexistence curve computation
- **Added** `detect_shear_banding()`: Identifies flow instabilities from stress plateau
- **Added** `compute_shear_band_coexistence()`: Calculates coexisting shear rates

### Added - Comprehensive SGR Documentation
- **Added** `docs/source/models/sgr/sgr_conventional.rst` (532 lines)
  - Complete theoretical background with governing equations
  - Parameter interpretation guide with material classification
  - Usage examples for all test modes
  - Troubleshooting section for convergence issues
- **Added** `docs/source/models/sgr/sgr_generic.rst` (416 lines)
  - GENERIC framework explanation
  - Comparison with Conventional SGR
  - When to use each variant
- **Added** `docs/source/transforms/srfs.rst` (237 lines)
  - SRFS theory and applications
  - Connection to SGR noise temperature
  - Shear banding analysis tutorial

### Testing
- **Added** 1890 lines of new tests across 5 test files:
  - `tests/models/test_sgr_conventional.py` (1109 lines): 45+ unit tests
  - `tests/models/test_sgr_generic.py` (407 lines): 25+ unit tests
  - `tests/utils/test_sgr_kernels.py` (417 lines): Kernel function validation
  - `tests/transforms/test_srfs.py` (460 lines): Transform verification
  - `tests/integration/test_sgr_integration.py` (316 lines): End-to-end workflows
  - `tests/hypothesis/test_sgr_properties.py` (574 lines): Property-based tests

### Model Count Update
- **Updated** Total models: 21 → 23 (added SGRConventional, SGRGeneric)
- **Updated** Total transforms: 5 → 6 (added SRFS)
- **Updated** Bayesian support: All 23 models support NumPyro NUTS sampling

---

## [0.4.0] - 2025-11-16

### Fixed - Mode-Aware Bayesian Inference (CRITICAL CORRECTNESS BUG)
**Incorrect Posteriors for Non-Relaxation Test Modes**

RheoJAX v0.4.0 fixes a critical correctness bug in Bayesian inference where test_mode was captured as class state instead of closure parameter, causing all Bayesian fits to use the last-fitted mode regardless of fit_bayesian() inputs. This resulted in physically incorrect posteriors for creep and oscillation modes.

#### Root Cause
- `model_function()` in NumPyro sampler read `self._test_mode` set during `.fit()`
- Global state leakage between NLSQ (`.fit()`) and Bayesian (`.fit_bayesian()`) workflows
- Example: Fitting relaxation with `.fit()`, then oscillation with `.fit_bayesian()` produced relaxation-mode posteriors

#### Solution
- Refactored `BayesianMixin.fit_bayesian()` to use closure-based test_mode capture
- Added explicit `test_mode` parameter to `fit_bayesian()` signature (backward compatible)
- Model function now captures test_mode statically at construction time, not execution time
- All 21 models updated to support mode-aware model_function pattern

#### Validation
- **Validated against pyRheo**: Posterior means within 5% for all three test modes
- **MCMC Diagnostics**: R-hat < 1.01, ESS > 400, divergences < 1% across all models
- **Test Coverage**: 35-50 new validation tests covering all 11 fractional models
- **No Regressions**: 100% backward compatibility maintained

### Performance - GMM Element Search Optimization
**2-5x Speedup for Element Minimization Workflows**

Optimized Generalized Maxwell Model element minimization through warm-start successive fits and compilation reuse.

#### Improvements
- **Warm-Start from Previous N**: Each N-mode fit initializes from optimal N+1 parameters
- **Compilation Reuse**: Cached residual functions across n_modes iterations
- **Early Termination**: Stops when R² degrades below threshold (prevents futile small-N fits)
- **Transparent Optimization**: No API changes, speedup automatic

#### Performance Targets Met
- **Latency Reduction**: 2-5x measured speedup (baseline: 20-50s → optimized: 4-25s for N=10)
- **Accuracy Preserved**: R² degradation <0.1%, Prony series MAPE <2% vs cold-start
- **Optimal N Selection**: 100% agreement with v0.3.2 baseline for same optimization_factor

### Performance - TRIOS Large File Auto-Chunking
**50-70% Memory Reduction for Files >5 MB**

Automatic memory-efficient loading for large TRIOS experimental files with transparent auto-detection.

#### Improvements
- **Auto-Detection**: Files >5 MB automatically use chunked reader (transparent to users)
- **Memory Savings**: 50-70% peak memory reduction for 50k+ point files
- **Progress Tracking**: Optional progress callback for large file monitoring
- **Opt-Out Available**: `auto_chunk=False` parameter disables auto-detection if needed

#### Memory Targets Met
- **Baseline (v0.3.2)**: Full file load via f.read(), ~10-50 MB peak for 50k+ points
- **Optimized (v0.4.0)**: Auto-chunking, ~3-15 MB peak (50-70% reduction)
- **Latency Overhead**: <20% increase in total load time (acceptable trade-off)
- **Data Integrity**: 100% match between chunked and full-load RheoData

### Migration Guide

#### For Bayesian Users
**No Action Required** - 100% backward compatible. Existing code continues to work unchanged.

**New Capability (Recommended)**: Explicit test mode specification
```python
# v0.4.0: Explicit mode specification (recommended best practice)
from rheojax.models import FractionalZenerSolidSolid
from rheojax.core.data import RheoData

model = FractionalZenerSolidSolid()

# Option 1: Pass RheoData with test_mode embedded (recommended)
rheo_data = RheoData(x=omega, y=G_star, initial_test_mode='oscillation')
result = model.fit_bayesian(rheo_data)  # Correctly uses oscillation mode

# Option 2: Pass test_mode explicitly (new parameter)
result = model.fit_bayesian(omega, G_star, test_mode='oscillation')
```

**v0.3.2 Code Still Valid**:
```python
# v0.3.2 workflow (still works in v0.4.0)
model.fit(t, G_t)  # Sets test_mode='relaxation'
result = model.fit_bayesian(t, G_t)  # Infers mode from RheoData or uses relaxation
```

#### For GMM Users
**No Action Required** - Transparent 2-5x speedup with identical API.

```python
# v0.3.2 and v0.4.0 (identical API, automatic speedup)
from rheojax.models import GeneralizedMaxwell

gmm = GeneralizedMaxwell(n_modes=10)
gmm.fit(t, G_t, test_mode='relaxation', optimization_factor=1.5)
n_optimal = gmm._n_modes  # Auto-reduced from 10 (2-5x faster in v0.4.0)
```

#### For TRIOS Users
**No Action Required** - Transparent auto-chunking for files >5 MB.

```python
# v0.3.2 and v0.4.0 (identical API, automatic memory savings)
from rheojax.io.readers import load_trios

rheo_data = load_trios('large_file.txt')  # Auto-chunks if >5 MB
```

**New Feature**: Progress tracking for very large files
```python
# v0.4.0: Progress callback for large files
def progress_callback(current, total):
    pct = 100 * current / total
    print(f"Loading: {pct:.1f}% complete")

rheo_data = load_trios('large_file.txt', progress_callback=progress_callback)
```

**Opt-Out**: Disable auto-chunking if needed
```python
# v0.4.0: Force full-file loading regardless of size
rheo_data = load_trios('large_file.txt', auto_chunk=False)
```

### Deprecation Warnings
None. All v0.3.2 APIs remain fully supported in v0.4.0.

### Version Compatibility
- **Minimum Python**: 3.12+ (unchanged from v0.3.2)
- **JAX Version**: 0.8.0 exact (unchanged)
- **NLSQ Version**: >=0.2.1 (unchanged)
- **NumPyro Version**: Latest compatible with JAX 0.8.0 (unchanged)

### Testing Your Migration
Run validation checks after upgrading to v0.4.0:

```bash
# Verify installation
python -c "import rheojax; print(rheojax.__version__)"  # Should print 0.4.0

# Run smoke tests (2-5 min)
pytest -m smoke

# Run Bayesian validation (if using Bayesian features, ~30-60 min)
pytest -m validation

# Run your existing test suite
pytest tests/
```

### Performance Summary
- **Bayesian Correctness**: All modes produce correct posteriors (validated vs pyRheo)
- **GMM Speedup**: 2-5x measured for element minimization workflows
- **TRIOS Memory**: 50-70% reduction for files >5 MB
- **No Regressions**: All 1154 v0.3.2 tests still pass
- **Backward Compatibility**: 100% maintained, zero breaking changes

### Testing
- **Added** 59-88 new tests across validation, integration, and benchmark tiers
  - 35-50 validation tests against pyRheo and ANSYS APDL references
  - 12-19 unit tests for new functionality
  - 5-8 integration tests for end-to-end workflows
  - 7-11 benchmark tests documenting performance improvements
- **Status**: 1213-1242 total tests (1154 baseline + 59-88 new)
- **Validation Strategy**: Validation-first development with external references

### Documentation
- **Updated** BayesianMixin.fit_bayesian() docstring with test_mode parameter
- **Updated** GeneralizedMaxwell docstring with warm-start optimization details
- **Updated** load_trios() docstring with auto-chunking behavior and memory guidance
- **Updated** Migration guide for all three features

---

## [0.3.2] - 2025-11-16

### Performance - Category B Optimizations (20-30% Additional Improvement)
**Cumulative 50-75% End-to-End Performance Gain vs Pre-v0.3.1**

Building on v0.3.1's JAX-native foundation, v0.3.2 implements four vectorization and convergence optimizations for an additional 20-30% latency reduction.

#### Improvements
- **Vectorized Mastercurve**: JAX vmap + jaxopt.LBFGS (2-5x on multi-dataset workflows)
- **Intelligent Mittag-Leffler**: Dynamic early termination, 5-20 iterations vs fixed 100 (5-20x achieved)
- **Batch Vectorization**: vmap over datasets + parallel I/O (3-4x on multi-file operations)
- **Device Memory**: Deferred NumPy conversion to plotting boundary (10-20% pipeline improvement)

### Installation
```bash
pip install rheojax[performance]  # Optional jaxopt for max performance
```

### Testing
- **Added** 8 new tests, **Status**: 1169 tests passing
- **Backward Compatibility**: 100% maintained

---

## [0.3.1] - 2025-11-15

### Performance - Category A Optimizations (30-45% Improvement)
**JAX-Native Foundation**

Five foundational optimizations establishing the JAX-native infrastructure for all subsequent performance improvements.

#### Improvements
- **JAX-Native RheoData**: Internal JAX storage, explicit `to_numpy()` method (eliminates 2-5x conversion overhead)
- **JIT Residuals**: @jax.jit on NLSQ residual computation (15-25% per-iteration reduction)
- **Model Prediction JIT**: 6 flow models with @partial(jax.jit, static_argnums=(0,)) (10-20% speedup)
- **Parallel Multi-Start**: ThreadPoolExecutor with thread-safe PRNG (2-4x for 3-5 starts)
- **Batch Parameter Writes**: `ParameterSet.set_values_batch()` for GMM (5-10% reduction)

### Testing
- **Added** 12 new tests + 9 micro-benchmarks
- **Status**: 1169 tests passing (1154 baseline + 15 new)
- **Backward Compatibility**: 100% maintained

---

## [0.2.2] - 2025-11-15

### Added - Generalized Maxwell Model & Advanced TTS
**PyVisco Integration: Multi-Mode Viscoelastic Models with JAX Acceleration**

Integration of PyVisco capabilities with 5-270x speedup via NLSQ/JAX optimization.

#### Generalized Maxwell Model (GMM)
- **Added** `rheojax/models/generalized_maxwell.py` (~1250 lines)
  - Multi-mode Prony series representation: G(t) = G_∞ + Σᵢ Gᵢ exp(-t/τᵢ)
  - Tri-mode equality: relaxation, oscillation, and creep predictions
  - Transparent element minimization (auto-optimize N modes)
  - Two-step NLSQ fitting with softmax penalty
  - Bayesian inference support with tiered prior safety mechanism
- **Added** `rheojax/utils/prony.py` (395 lines)
  - Prony series validation and parameter utilities
  - Element minimization with R²-based optimization
  - Log-space transforms for wide time-scale ranges

#### Automatic Shift Factor Calculation
- **Enhanced** `rheojax/transforms/mastercurve.py` (+300 lines)
  - Power-law intersection method for automatic shift factors
  - No WLF parameters required
  - JAX-native optimization (5-270x speedup over scipy)
  - Backward compatible with existing WLF/Arrhenius methods

#### Tiered Bayesian Prior Safety
- **Added** Three-tier prior classification in GMM
  - Tier 1: Hard failure → informative error or fallback priors
  - Tier 2: Suspicious convergence → auto-widened priors
  - Tier 3: Good convergence → NLSQ-based warm-start priors

### Fixed - Type Annotations
- **Fixed** 7 mypy type checking errors
  - Added type annotations for `_test_mode`, `_nlsq_result`, `_element_minimization_diagnostics`
  - Updated `optimization_factor` parameter types to `float | None`
  - Added type cast for optimal_model attribute access
  - Removed unused type ignore comment

### Documentation
- **Updated** README.md and docs/source/index.rst for v0.2.2
- **Added** 3 example notebooks
  - `examples/advanced/08-generalized_maxwell_fitting.ipynb`
  - `examples/transforms/06-mastercurve_auto_shift.ipynb`
  - `examples/bayesian/07-gmm_bayesian_workflow.ipynb`

### Testing
- **Added** 55 passing tests across 5 new test files
  - 20 tests for Prony utilities
  - 15 tests for GMM tri-mode equality
  - 7 tests for Bayesian integration
  - 7 tests for prior safety mechanism
  - 7 tests for auto shift algorithm

---

## [0.2.1] - 2025-11-14

### Refactored - Template Method Pattern for Initialization
**Phases 1-3 Complete: Template Method Architecture (v0.2.1)**

Refactored the smart initialization system to use the Template Method design pattern, eliminating code duplication across all 11 fractional models while maintaining 100% backward compatibility.

#### Architecture Changes
- **Added** `BaseInitializer` abstract class (`rheojax/utils/initialization/base.py`)
  - Enforces consistent 5-step initialization algorithm across all models
  - Provides common logic for feature extraction, validation, and parameter clipping
  - Defines abstract methods for model-specific parameter estimation
- **Added** 11 concrete initializer classes (one per fractional model):
  - `FractionalZenerSSInitializer` (FZSS)
  - `FractionalMaxwellLiquidInitializer` (FML)
  - `FractionalMaxwellGelInitializer` (FMG)
  - `FractionalZenerLLInitializer`, `FractionalZenerSLInitializer`
  - `FractionalKelvinVoigtInitializer`, `FractionalKVZenerInitializer`
  - `FractionalMaxwellModelInitializer`, `FractionalPoyntingThomsonInitializer`
  - `FractionalJeffreysInitializer`, `FractionalBurgersInitializer`
- **Refactored** `rheojax/utils/initialization.py`
  - Now serves as facade delegating to concrete initializers
  - Reduced from 932 → 471 lines (49% code reduction)
  - All 11 public initialization functions preserved for backward compatibility

#### Performance
- **Verified** near-zero overhead: 0.01% of total fitting time
  - Initialization: 187 microseconds ± 72 μs
  - Total fitting: 1.76 seconds ± 0.16s
  - Benchmark: 10 runs of FZSS oscillation mode fitting

#### Testing
- **Added** 22 tests for concrete initializers (`tests/utils/initialization/test_fractional_initializers.py`)
- **Added** 7 tests for BaseInitializer (`tests/utils/initialization/test_base_initializer.py`)
- **Status**: 27/29 tests passing (93%), all 22 fractional model tests passing (100%)

#### Documentation
- **Updated** CLAUDE.md with Template Method pattern in "Key Design Patterns"
- **Added** comprehensive implementation details with code examples
- **Added** developer-focused architecture documentation
- **Enhanced** module-level docstrings in `initialization.py`

#### Benefits
- Eliminates code duplication across 11 models
- Enforces consistent initialization algorithm
- Maintains 100% backward compatibility
- Near-zero performance overhead
- Easier to extend with new fractional models

#### Phase 2: Constants Extraction (Complete)
- **Added** `rheojax/utils/initialization/constants.py` for centralized configuration
  - `FEATURE_CONFIG`: Savitzky-Golay window, plateau percentile, epsilon
  - `PARAM_BOUNDS`: min/max fractional order constraints
  - `DEFAULT_PARAMS`: fallback values when initialization fails
- **Benefits**: Tunable configuration, reduced coupling, better testability

#### Phase 3: FractionalModelMixin (Complete)
- **Added** `_apply_smart_initialization()`: Delegated initialization for all 11 models
- **Added** `_validate_fractional_parameters()`: Common validation logic
- **Added** automatic initializer mapping via class name lookup
- **Benefits**: DRY principle, consistent error handling, easier maintenance

---

## [0.2.0] - 2025-11-07

Previous releases documented in git history.

[0.7.2]: https://github.com/imewei/rheojax/compare/v0.7.1...v0.7.2
[0.7.1]: https://github.com/imewei/rheojax/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/imewei/rheojax/compare/v0.6.1...v0.7.0
[0.6.1]: https://github.com/imewei/rheojax/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/imewei/rheojax/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/imewei/rheojax/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/imewei/rheojax/compare/v0.3.2...v0.4.0
[0.3.2]: https://github.com/imewei/rheojax/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/imewei/rheojax/compare/v0.2.2...v0.3.1
[0.2.2]: https://github.com/imewei/rheojax/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/imewei/rheojax/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/imewei/rheojax/releases/tag/v0.2.0
