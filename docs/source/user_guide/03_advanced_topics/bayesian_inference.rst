==================
Bayesian Inference
==================

This guide covers RheoJAX's comprehensive Bayesian inference capabilities, including NLSQ -> NUTS workflow,
ArviZ diagnostic visualization, and best practices for MCMC analysis.

Overview
========

RheoJAX implements a state-of-the-art Bayesian workflow that combines:

1. **NLSQ Optimization**: Fast GPU-accelerated point estimation (5-270x speedup)
2. **NumPyro NUTS**: Bayesian inference with automatic warm-start from NLSQ
3. **ArviZ Diagnostics**: Comprehensive MCMC quality assessment tools (all 6 diagnostic plots)

This workflow provides 2-5x faster convergence compared to cold-start MCMC while maintaining
full Bayesian uncertainty quantification.

**Implementation Status**: [done] **FULLY IMPLEMENTED** (v0.2.0, enhanced v0.4.0)

Most models expose Bayesian inference. Check the model handbook for protocol and solver support. The ITT-MCT models (Schematic and Isotropic) support deterministic fitting only.

**v0.4.0 Enhancement**: Mode-aware Bayesian inference ensures correct posteriors for all test modes (relaxation, creep, oscillation).
Previously, test_mode was captured as class state, causing all Bayesian fits to use the last-fitted mode.
Now, test_mode is captured as a closure parameter, guaranteeing physically correct posteriors regardless of prior `.fit()` calls.

When to Use Bayesian Inference
==============================

Use Bayesian When You Need
--------------------------

[done] **Parameter uncertainty quantification** - "How well-constrained are my parameters?"

[done] **Credible intervals** - "95% probability the parameter is in this range"

[done] **Parameter correlations** - "Are :math:`G_0` and :math:`\eta` identifiable with my data?"

[done] **Prediction uncertainty** - "Error bands on model predictions"

[done] **Model comparison** - "Which model best explains my data? (WAIC, LOO)"

Skip Bayesian When
------------------

- Avoid Bayesian inference for quick screening with high signal-to-noise data.

- Avoid when real-time analysis speed is critical.

- Avoid when parameters are already well-constrained and uncertainty is not important.

Quick Start
===========

Basic Bayesian Workflow
-----------------------

.. code-block:: python

   from rheojax.models import Maxwell
   import numpy as np

   # 1. Prepare data
   t = np.linspace(0.1, 10, 50)
   G_data = 1e5 * np.exp(-t / 0.01) + np.random.normal(0, 1e3, size=t.shape)

   # 2. NLSQ point estimation (fast)
   model = Maxwell()
   model.fit(t, G_data)
   print(f"NLSQ: G0={model.parameters.get_value('G0'):.3e}")

   # 3. Bayesian inference (warm-start from NLSQ)
   result = model.fit_bayesian(
       t, G_data,
       num_warmup=1000,
       num_samples=2000,
       num_chains=1
   )

   # 4. Check convergence
   print(f"R-hat: {result.diagnostics['r_hat']}")
   print(f"ESS: {result.diagnostics['ess']}")

Using BayesianPipeline
----------------------

For complex workflows, use the fluent API:

.. code-block:: python

   from rheojax.pipeline.bayesian import BayesianPipeline

   pipeline = (BayesianPipeline()
       .load('data.csv', x_col='time', y_col='stress')
       .fit_nlsq('maxwell')
       .fit_bayesian(num_samples=2000, num_warmup=1000)
       .plot_posterior()
       .plot_trace()
       .save('results.hdf5'))

   # Access results
   summary = pipeline.get_posterior_summary()
   diagnostics = pipeline.get_diagnostics()

NLSQ + NUTS Workflow
====================

Step 1: NLSQ Point Estimation
-----------------------------

NLSQ provides fast, GPU-accelerated optimization:

.. code-block:: python

   from rheojax.models import Maxwell

   model = Maxwell()
   model.fit(t, G_data, method='nlsq')

   # Access fitted parameters
   G0 = model.parameters.get_value('G0')
   eta = model.parameters.get_value('eta')

**Advantages:**
- 5-270x faster than scipy optimization
- GPU acceleration available
- Robust convergence with JAX gradients
- Perfect for warm-starting MCMC

Step 2: Bayesian Inference with Warm-Start
------------------------------------------

Use NLSQ point estimates to initialize NUTS:

.. code-block:: python

   # Extract initial values from NLSQ fit
   initial_values = {
       'G0': model.parameters.get_value('G0'),
       'eta': model.parameters.get_value('eta')
   }

   # Run NUTS with warm-start
   result = model.fit_bayesian(
       t, G_data,
       num_warmup=1000,
       num_samples=2000,
       initial_values=initial_values  # Warm-start
   )

**Benefits of Warm-Start:**
- 2-5x faster convergence
- Fewer divergent transitions
- Better exploration of posterior
- Reduced warmup time needed

Understanding Results
=====================

Posterior Samples
-----------------

Access posterior samples for each parameter:

.. code-block:: python

   posterior_G0 = result.posterior_samples['G0']
   posterior_eta = result.posterior_samples['eta']

   # Compute statistics
   G0_mean = np.mean(posterior_G0)
   G0_std = np.std(posterior_G0)

Summary Statistics
------------------

Get comprehensive summary for all parameters:

.. code-block:: python

   summary = result.summary
   print(summary['G0'])
   # {'mean': 1.02e5, 'std': 2.1e3, 'median': 1.01e5,
   #  'q05': 9.8e4, 'q25': 1.00e5, 'q75': 1.03e5, 'q95': 1.05e5}

Credible Intervals
------------------

Compute highest density intervals (HDI):

.. code-block:: python

   # 95% credible intervals
   intervals_95 = model.get_credible_intervals(
       result.posterior_samples,
       credibility=0.95
   )
   print(f"G0 95% CI: {intervals_95['G0']}")

   # 68% credible intervals (1 sigma)
   intervals_68 = model.get_credible_intervals(
       result.posterior_samples,
       credibility=0.68
   )

ArviZ Diagnostic Plots
======================

RheoJAX integrates ArviZ for comprehensive MCMC diagnostics. All plotting methods support
the fluent API pattern with ``show`` parameter and ``.save_figure()`` chaining.

1. Pair Plot (Parameter Correlations)
-------------------------------------

Visualize pairwise parameter relationships to identify correlations and non-identifiability:

.. code-block:: python

   pipeline.plot_pair(
       var_names=['G0', 'eta'],    # Specific parameters (or None for all)
       kind='scatter',              # 'scatter', 'kde', or 'hexbin'
       divergences=True             # Highlight problematic regions
   )

   # Save without displaying
   pipeline.plot_pair(show=False).save_figure('pair.pdf')

**Use Cases:**
- Detect strong parameter correlations (indicates non-identifiability)
- Identify funnel geometry (divergences concentrated in narrow regions)
- Diagnose multimodal posteriors (multiple clusters visible)

**Interpretation:**
- Diagonal pattern: Strong correlation (consider reparameterization)
- Scattered cloud: Good, independent parameters
- Red points (divergences): Problematic posterior geometry

2. Forest Plot (Credible Intervals)
-----------------------------------

Compare parameter estimates with uncertainty visualization:

.. code-block:: python

   pipeline.plot_forest(
       hdi_prob=0.95,              # 0.68 (1 sigma), 0.95 (2 sigma), 0.997 (3 sigma)
       combined=True                # Combine multiple chains
   )

   # Different credibility levels
   pipeline.plot_forest(hdi_prob=0.68)  # 68% CI (1 sigma)

**Use Cases:**
- Quick comparison of parameter magnitudes
- Assess parameter uncertainty at a glance
- Identify poorly estimated parameters (wide intervals)

**Interpretation:**
- Point: Posterior mean or median
- Error bars: Credible interval (HDI)
- Narrow bars: Well-constrained parameter
- Wide bars: High uncertainty

3. Energy Plot (NUTS Diagnostic)
--------------------------------

NUTS-specific diagnostic for posterior geometry:

.. code-block:: python

   pipeline.plot_energy()

**Use Cases:**
- Detect heavy-tailed posteriors
- Identify funnel geometry
- Diagnose problematic parameterizations

**Interpretation:**
- Similar distributions (marginal vs. transition): Good sampling
- Different distributions: Problematic posterior geometry
- Requires multi-chain MCMC (not available for single-chain)

**Note**: Energy plot requires ``num_chains > 1`` in ``fit_bayesian()``.

4. Autocorrelation Plot (Mixing Diagnostic)
-------------------------------------------

Check MCMC chain mixing quality:

.. code-block:: python

   pipeline.plot_autocorr(
       max_lag=100,                # Lag length to display
       combined=False               # Per-chain or combined
   )

**Use Cases:**
- Assess mixing efficiency
- Determine if more samples needed
- Identify poor parameter exploration

**Interpretation:**
- **Goal**: Autocorrelation drops to ~0 within 10-20 lags
- High persistent autocorrelation: Poor mixing, need more samples
- Quick decay: Good mixing, efficient sampling

5. Rank Plot (Convergence Diagnostic)
-------------------------------------

Modern convergence diagnostic (alternative to trace plots):

.. code-block:: python

   pipeline.plot_rank()

**Use Cases:**
- Detect non-convergence between chains
- Identify chain sticking
- Assess mixing uniformity

**Interpretation:**
- **Goal**: Uniform histogram across all bins
- Non-uniform distribution: Poor convergence
- Vertical bands: Chain sticking to specific values
- Patterns in ranks: Insufficient mixing

6. ESS Plot (Effective Sample Size)
-----------------------------------

Quantify sampling efficiency:

.. code-block:: python

   pipeline.plot_ess(
       kind='local'                # 'local', 'quantile', or 'evolution'
   )

   # Quantile ESS for tail behavior
   pipeline.plot_ess(kind='quantile')

**Use Cases:**
- Assess sampling efficiency per parameter
- Identify parameters needing more samples
- Evaluate overall chain quality

**Interpretation:**
- **Goal**: ESS > 400 for bulk and tail estimates
- ESS < 400: Need more samples or better mixing
- ESS / total_samples: Sampling efficiency ratio
- Low ESS: High autocorrelation, poor exploration

Complete Diagnostic Workflow
----------------------------

Run all diagnostics in sequence:

.. code-block:: python

   from rheojax.pipeline.bayesian import BayesianPipeline

   pipeline = (BayesianPipeline()
       .load('data.csv', x_col='time', y_col='stress')
       .fit_nlsq('maxwell')
       .fit_bayesian(num_samples=2000, num_warmup=1000))

   # Run all ArviZ diagnostics
   (pipeline
       .plot_pair(divergences=True, show=False).save_figure('pair.pdf')
       .plot_forest(hdi_prob=0.95, show=False).save_figure('forest.pdf')
       .plot_autocorr(show=False).save_figure('autocorr.pdf')
       .plot_rank(show=False).save_figure('rank.pdf')
       .plot_ess(kind='local', show=False).save_figure('ess.pdf'))

Advanced ArviZ Integration
==========================

Converting to InferenceData
---------------------------

Access ArviZ InferenceData for advanced analysis:

.. code-block:: python

   # Get InferenceData from BayesianResult
   # (log_likelihood=True is required for az.loo)
   idata = result.to_inference_data(log_likelihood=True)

   # Use any ArviZ function
   import arviz as az
   az.plot_trace(idata)
   az.summary(idata)
   az.plot_dist(idata)  # Marginal posteriors

   # Custom analysis
   az.loo(idata)  # Leave-one-out cross-validation

InferenceData Structure
-----------------------

The InferenceData object contains:

- **posterior**: Posterior samples for all parameters
- **sample_stats**: NUTS diagnostics (energy, divergences, tree depth)
- **log_likelihood**, **observed_data**: Pointwise log-likelihood and the data
  (only with ``log_likelihood=True``)

.. code-block:: python

   # Explore InferenceData structure
   print(idata.posterior)
   print(idata.sample_stats)

   # Access specific diagnostic
   divergences = idata.sample_stats.diverging
   print(f"Divergent transitions: {divergences.sum().item()}")

Convergence Diagnostics
=======================

R-hat (Gelman-Rubin Statistic)
------------------------------

Measures convergence across multiple chains:

.. code-block:: python

   r_hat = result.diagnostics['r_hat']
   for param, value in r_hat.items():
       print(f"{param}: R-hat = {value:.4f}")

**Interpretation:**
- **R-hat < 1.01**: Excellent convergence
- **R-hat above 1.01**: Inspect rank plots, chain mixing, bulk and tail ESS, and divergences. Consider parameterization and identifiability before increasing warmup.

**Troubleshooting High R-hat:**
1. Increase ``num_warmup`` (try 2000-5000)
2. Increase ``num_samples`` (try 5000+)
3. Use warm-start from NLSQ
4. Check for multimodal posterior

Effective Sample Size (ESS)
---------------------------

Quantifies independent samples:

.. code-block:: python

   ess = result.diagnostics['ess']
   for param, value in ess.items():
       print(f"{param}: ESS = {value:.0f}")

**Interpretation:**
- **ESS > 400**: Good
- **200 < ESS < 400**: Acceptable but consider more samples
- **ESS < 200**: Insufficient, increase ``num_samples``

**Improving ESS:**
1. Increase ``num_samples``
2. Use warm-start initialization
3. Check for high autocorrelation
4. Consider reparameterization if correlations high

Divergent Transitions
---------------------

Indicates problematic posterior geometry:

.. code-block:: python

   div_count = result.diagnostics['divergences']
   print(f"Divergent transitions: {div_count}")

**Interpretation:**
- **0 divergences**: Excellent
- **< 1% of samples**: Acceptable
- **> 1% of samples**: Problematic, investigate

**Troubleshooting Divergences:**
1. **Use NLSQ warm-start** (most effective)
2. Increase ``adapt_step_size`` parameter
3. Check parameter bounds are reasonable
4. Verify model is appropriate for data
5. Look at pair plot to identify problematic regions

Fit Check and Warm Start
========================

R-hat and ESS compare chains with each other. They cannot see a result in
which every chain agrees on a poor answer. A ``Zener`` model sampled without a
prior ``fit()`` can do this: the sampled curves end up tens of times further
from the data than a least-squares fit, with R-hat near 1 and no divergences.
``fit_bayesian`` therefore has two options that address this case:

``fit_check`` (``"off"`` by default, or ``"warn"``, ``"raise"``)
   Scores every posterior draw against a least-squares reference and reports
   whether the sampled curves are as close to the data as a plain fit can get.

``warm_start`` (``False`` by default)
   Fits a copy of the model on the same data and starts NUTS from the copy's
   parameter values. The model itself is not changed.

Example
-------

.. code-block:: python

   import warnings

   import numpy as np

   from rheojax.core.fit_check import FitCheckWarning
   from rheojax.models import Zener

   # Synthetic Zener relaxation data, 1% noise
   t = np.logspace(-2, 2, 30)
   truth = Zener()
   for name, value in {"Ge": 100.0, "Gm": 1000.0, "eta": 1000.0}.items():
       truth.parameters.set_value(name, value)
   rng = np.random.default_rng(0)
   G = np.asarray(truth.predict(t, test_mode="relaxation"))
   G = G * (1 + 0.01 * rng.standard_normal(t.size))

   # Small run for speed; use the defaults (1000 / 2000 / 4) for real work
   opts = dict(
       test_mode="relaxation",
       num_warmup=300,
       num_samples=300,
       num_chains=2,
       seed=0,
       progress_bar=False,
   )

   # Cold start, check on: a Zener started from its defaults can settle far
   # from the data while R-hat stays near 1
   with warnings.catch_warnings(record=True) as caught:
       warnings.simplefilter("always")
       result = Zener().fit_bayesian(t, G, fit_check="warn", **opts)
   n_warned = sum(issubclass(w.category, FitCheckWarning) for w in caught)
   print("cold:", result.fit_check.status, f"({n_warned} FitCheckWarning)")

   # Same data, warm_start=True: NUTS starts from a least-squares fit of a copy
   result = Zener().fit_bayesian(t, G, fit_check="warn", warm_start=True, **opts)
   check = result.fit_check
   print("warm:", check.status, "| reference:", check.reference_source)
   print(f"bad draws: {check.bad_fraction:.1%} of {check.draws_scored}")
   print("median RMS error, samples:", check.sample_error)
   print("median RMS error, reference:", check.reference_error)
   print("warm start applied:", check.init.applied)

Output of this script (CPU, one run; the cold-start verdict depends on where
the sampler lands, and the two chains of such a short run can also trigger the
sampler's own convergence notice):

.. code-block:: text

   cold: suspect (1 FitCheckWarning)
   warm: ok | reference: copy_fit
   bad draws: 0.0% of 600
   median RMS error, samples: {'real': 5.267178140075183}
   median RMS error, reference: {'real': 5.464434085913763}
   warm start applied: True

What the Check Reports
----------------------

The verdict is ``result.fit_check`` (a ``FitCheck``). Its ``status`` is one of:

``ok``
   At most 2% of the posterior draws are bad.

``suspect``
   More than 2% of the draws are bad. A draw is bad when its error exceeds
   what the reference's residuals allow (an F-test cut on the excess squared
   error, level 0.9999 jointly over the real and imaginary parts) or its
   prediction is not finite. Under ``"warn"`` a ``FitCheckWarning`` (a
   ``RuntimeWarning`` subclass) is issued; under ``"raise"`` a
   ``FitCheckError`` (a ``RuntimeError`` subclass) is raised. Strong priors
   that disagree with the data are reported as ``suspect`` too.

``not_checked``
   There is no verdict; ``result.fit_check.reason`` says why (too little
   data, all-zero data, no free parameter, a reference fit that failed, did
   not converge or changed the parameter set, a model-specific guard, an error
   inside the check). It neither warns nor raises: under ``"raise"`` only
   ``suspect`` fails, and a ``not_checked`` run exits successfully.

``off``
   The check was not requested (the default).

The draws are never lost. The result is stored on the model
(``model._bayesian_result``) before any warning or error, and
``FitCheckError.result`` carries it, rebuilt from plain data without the live
sampler (``mcmc=None``), so it survives a process boundary. Besides ``status``
and ``reason`` the verdict holds ``bad_fraction``, ``draws_scored``, the median
RMS error of the samples and of the reference per part (``sample_error``,
``reference_error``), ``reference_source`` and ``init`` (whether a warm start
was requested, attempted and applied, with a ``note``).

**Scope.** The check compares the sampled curves with a least-squares
reference *in sample*. It does not judge the noise parameters, whether the
parameters are identified, global exploration of the posterior, or predictive
adequacy, and a wrong model that the fit and the sampler handle equally well
passes. It is one-sided: a poor reference lets a bad result pass, it never
causes an alarm. In linear space the error is absolute and dominated by the
large points, as in the likelihood; use ``likelihood_space="log"`` (positive
data) for a relative check.

**Reference.** A model that was fitted on the same data and protocol supplies
its own fit values (``reference_source`` ``"fitted"``; ``"caller_values"``
when the app wrote them), at no extra fit. Otherwise one ``fit()`` of a copy
supplies it (``"copy_fit"``). Reference and draws are scored through the same
forward function the sampler used. The copy fit is shared with
``warm_start=True``, so a warm-started run pays it once.

Warm Start
----------

``warm_start=True`` is skipped, with the reason in
``result.fit_check.init.note``, when the model is already fitted,
``initial_values`` are given, or the app wrote start values onto the model. If
the copy cannot be made or fitted, or its fit changes the parameter set
(``GeneralizedMaxwell`` can drop modes), sampling starts cold and a
``RuntimeWarning`` says so. It only provides starting values: anything else
``fit()`` learns is not transferred, so the result can differ slightly from
calling ``fit()`` and then ``fit_bayesian()``. Like that sequence, it samples
with the warm-start NUTS defaults (``target_accept_prob=0.90``,
``max_tree_depth=8``).

In ``Pipeline.fit_bayesian`` the pipeline-level ``warm_start`` (default
``True``) is now also passed to an unfitted model, however it was resolved
(``model="<name>"``, an instance, or an unfitted last model): the model fits a
copy and NUTS starts from it. Before, such a call started from the model's
defaults. ``warm_start=False`` there still builds midpoint start values.

Command Line, YAML and App
--------------------------

**Command line.** ``rheojax bayesian --fit-check {warn,raise,off}`` (default
``off``). The verdict is in the output: the ``fit_check`` object of the JSON
output and a ``Fit check:`` block in the text output. Under ``raise`` with a
``suspect`` result the output is written as usual and the command then exits
with code 1; ``not_checked`` exits with 0. The raw draws are not part of that
output. By default the command runs an NLSQ fit first (``--warm-start``), so
the model is fitted before sampling; with ``--no-warm-start`` a copy is fitted
for the reference.

**YAML pipelines.** ``fit_check`` is accepted on ``bayesian`` steps and in
``defaults``. A plain ``off`` (which YAML reads as ``false``) means ``"off"``.
An invalid value fails when the pipeline is built, before data are loaded.
Under ``raise`` a ``suspect`` result does not stop the remaining steps: they
run (an ``export`` step writes its file), then the pipeline fails with
``Pipeline execution failed: <message>`` and exit code 1. Raw draws persist
only through a directory export (``posterior_samples.npz``); an Excel export
holds summaries only.

.. code-block:: yaml

   version: "1"
   name: checked bayesian fit
   steps:
     - type: load
       file: relaxation.csv
     - type: fit
       model: zener
     - type: bayesian
       fit_check: raise
       num_samples: 1000
     - type: export
       output: results/

Batch replay (``BatchPipeline``) re-applies the template's ``fit_check`` and
``likelihood_space``; a ``FitCheckError`` marks that file as failed and keeps
its result reachable as ``batch.errors[i][1].result``.

**App.** The app always runs ``fit_check="warn"``; it does not stop on the
verdict. When the status is ``suspect`` the Diagnostics tab shows one warning
line, ``fit check: suspect`` followed by the reason. Other statuses show
nothing.

Cost and the Default
--------------------

The default is ``"off"``. A check costs the scoring pass (one forward
evaluation per draw) plus, when there is no fit to reuse, one extra
``fit()``. The table gives the extra time as a percentage of the same call's
sampling time (1000 warm-up, 2000 draws, 4 chains, CPU, 2% noise, a shared and
loaded host; one measurement campaign, not a benchmark).

.. list-table::
   :header-rows: 1
   :widths: 30 24 24 22

   * - Model
     - Cold call (copy fit)
     - Fitted call (fit reused)
     - Cold verdict
   * - Maxwell, relaxation
     - 15.7% (27.1% on the first call of a process)
     - 5.9%
     - ok
   * - Zener, oscillation
     - 7.9% (20.3% on the first call)
     - 3.0%
     - ok (1 of 10 calls suspect: one chain stuck)
   * - Classical models pooled (Maxwell, Zener)
     - median 17.3%; 15 of 20 calls over 10%
     - -
     -
   * - GeneralizedMaxwell, 6 modes
     - 6.1% (11.8% first warn call of a second process)
     - 1.9%
     - always ``not_checked``
   * - HebraudLequeux, flow curve
     - 1.9% (3.2%)
     - 1.1%
     - ok
   * - GiesekusSingleMode, startup (ODE)
     - 39% (50%)
     - 20% (copy fit; see Limits)
     - ok
   * - LatticeEPM (L=8)
     - not measured at 2000 x 4; see Limits
     - -
     - ok (10 warm-up, 10 draws, 1 chain)

The Maxwell and Zener rows use new data on every call; the GeneralizedMaxwell,
HebraudLequeux and Giesekus rows re-sample one data set, which lets compile
caches hit and makes their cold figures lower than a user sampling new data
would see. Scoring 8000 draws on 1000 data values grows the process by less
than 8 MiB and takes 0.1 to 0.3 s.

The criterion for switching the default to ``"warn"`` was a median extra cost
on a cold call under 10% of sampling time for the classical and multimode
models. It is not met: the pooled cold median is 17.3% for the classical
models and 15.5% for classical plus multimode (16 of 24 calls over 10%), and
the multimode model is never checked on a cold call. The default therefore
stays ``"off"``. Calling ``fit()`` first only moves the cost of the extra fit
there; a call that reuses the fit snapshot costs 1 to 6% in the table.

Limits
------

* **HebraudLequeux.** The reference is the model's own ``fit()``, which fits
  log stress. On the flow curve near yield (10 seeds) it was 1.00 to 1.94
  times (median 1.12) as far from the data as the best curve the sampler's
  likelihood admits. A looser reference lowers sensitivity: a posterior up to
  about twice as far from the data as that optimum can pass. No false alarm
  was seen (10 of 10 ``ok``). Creep near yield showed no gap (1.0001 on 15 of
  15), but that window is elastic-dominated; relaxation, startup and LAOS were
  not measured.
* **HebraudLequeux, stale time axis.** With ``jit_model_args=True`` the
  sampler's time grid follows the ``t_max`` stored by the last fit, not the
  data. For a record whose end differs from the fit's, the check is
  ``not_checked`` with that reason. With ``jit_model_args=False`` the same
  data are checked. Measured for creep.
* **Precision floor.** The variance term uses at least ``REFERENCE_FLOOR =
  1e-3`` times the RMS of each part (an absolute 1e-3 in log space), so
  noise-free data do not make every draw look bad. It is active only at about
  0.1% relative noise or less; at 1%, 3% and 10% noise the reference error was
  never under the floor (0 of 150 seeds per level). It is a pooled RMS-level
  tolerance, not a per-point bound: in linear space a miss confined to small
  points of a wide-range curve can pass (use ``likelihood_space="log"``).
* **Small data.** The check needs at least ``DATA_PER_LATENT = 4`` distinct
  abscissae per free parameter (real and imaginary parts each count), else
  ``not_checked``. The gate is evaluated after sampling, so a data set that is
  too small still pays for a copy fit. With 3 to 8 distinct points per
  parameter no false alarm was seen (0 of 145 runs at 3, 0 of 410 at 4 to 8); with 2 per
  parameter 5 of 60 (Maxwell) and 6 of 60 (Zener) runs were flagged, mostly
  runs whose chains disagree. Power depends on the residual degrees of
  freedom: 12 are needed to catch a centre twice as far from the data as the
  reference, 30 for 1.25 times.
* **GeneralizedMaxwell.** On a cold call the copy fit uses ``fit()`` defaults,
  whose mode reduction changes the parameter set: the call pays the copy fit,
  ends ``not_checked``, and ``warm_start=True`` is dropped with a warning. Fit
  with ``fit(optimization_factor=None)`` first to keep all modes and obtain a
  checked verdict (a default ``fit()`` reduces the model and is checked on the
  reduced model). On that path 50 replicates of a 6-mode model (500 warm-up,
  500 draws, 4 chains) gave 0 false alarms (95% upper bound 5.8%); runs broken by a truncated warm-up were
  flagged in 44 of 50, and a prior on the wrong scale in 50 of 50. The worst
  healthy run had 1.75% bad draws against the 2% cut, and 6 truncated runs
  stayed ``ok`` at 1.35 to 1.8%, so the margin is thin. R-hat of this model is
  2 to 8 on these data, so ``ok`` means "draws as good as the reference", not
  "converged".
* **ODE models.** When ``fit()`` does not record its protocol arguments (seen
  with ``GiesekusSingleMode`` and ``gamma_dot``) the fit snapshot cannot be
  matched, and every fit-then-sample call fits a copy (20% of sampling time in
  the Giesekus row above). The verdict is unaffected. Other ODE models were
  not surveyed.
* **App.** The app's default NUTS priors (suggestions written as parameter
  priors) are part of the reference key, so for 57 of 59 models the fit
  snapshot is not reused and a copy is fitted; it starts from the NLSQ values
  and costs less than a cold copy fit. Not measured through the app itself.
* **LatticeEPM.** Not measured at 2000 x 4 (hours per call). Pieces: a copy fit
  of 5.6 to 8.9 s and scoring 8000 draws in 31.6 s, against a sampler that
  needed 792 s for a 10-warm-up, 10-draw, 1-chain run from defaults.

Best Practices
==============

Workflow Recommendations
------------------------

1. **Always use NLSQ warm-start**

   .. code-block:: python

      # GOOD: Warm-start workflow
      model.fit(t, G_data)  # NLSQ first
      result = model.fit_bayesian(t, G_data)  # Auto warm-start

      # AVOID: Cold start (model never fitted)
      result = Maxwell().fit_bayesian(t, G_data)

2. **Check convergence diagnostics**

   .. code-block:: python

      # Always verify R-hat < 1.01 and ESS > 400
      assert all(r < 1.01 for r in result.diagnostics['r_hat'].values())
      assert all(e > 400 for e in result.diagnostics['ess'].values())

3. **Use sufficient samples**

   .. code-block:: python

      # Minimum recommended
      result = model.fit_bayesian(
          t, G_data,
          num_warmup=1000,
          num_samples=2000
      )

      # For production / publication
      result = model.fit_bayesian(
          t, G_data,
          num_warmup=2000,
          num_samples=5000
      )

4. **Run diagnostic plots**

   .. code-block:: python

      # Minimal diagnostics
      pipeline.plot_pair().plot_forest()

      # Comprehensive diagnostics
      pipeline.plot_pair().plot_forest().plot_autocorr().plot_rank().plot_ess()

Parameter Settings
------------------

Recommended settings by use case:

**Quick Exploration** (fast iteration):

.. code-block:: python

   result = model.fit_bayesian(
       t, G_data,
       num_warmup=500,
       num_samples=1000
   )

**Standard Analysis** (recommended default):

.. code-block:: python

   result = model.fit_bayesian(
       t, G_data,
       num_warmup=1000,
       num_samples=2000
   )

**Production / Publication** (high quality):

.. code-block:: python

   result = model.fit_bayesian(
       t, G_data,
       num_warmup=2000,
       num_samples=5000,
       num_chains=4  # For parallel sampling
   )

Common Pitfalls
===============

1. Skipping NLSQ Warm-Start
---------------------------

**Problem**: Without a prior ``fit()`` (or ``initial_values``), NUTS starts
without an NLSQ warm start. With wide priors it can settle in a flat region far
from the data and still report good R-hat, so the convergence diagnostics do not
reveal the error. ``fit_bayesian`` emits a ``RuntimeWarning`` in this case.

**Solution**: Always fit with NLSQ first:

.. code-block:: python

   # WRONG (cold start: model never fitted)
   result = Maxwell().fit_bayesian(t, G_data)

   # RIGHT
   model.fit(t, G_data)  # NLSQ first
   result = model.fit_bayesian(t, G_data)  # Auto warm-start

2. Ignoring Convergence Diagnostics
-----------------------------------

**Problem**: Using results without checking convergence.

**Solution**: Always verify R-hat and ESS:

.. code-block:: python

   result = model.fit_bayesian(t, G_data)

   # Check diagnostics
   r_hat = result.diagnostics['r_hat']
   ess = result.diagnostics['ess']

   if any(r > 1.01 for r in r_hat.values()):
       print("WARNING: Poor convergence, increase num_warmup")

   if any(e < 400 for e in ess.values()):
       print("WARNING: Low ESS, increase num_samples")

3. Insufficient Samples
-----------------------

**Problem**: Using too few samples leads to poor posterior approximation.

**Solution**: Use at least 2000 samples:

.. code-block:: python

   # WRONG
   result = model.fit_bayesian(t, G_data, num_samples=100)

   # RIGHT
   result = model.fit_bayesian(t, G_data, num_samples=2000)

4. Not Checking Pair Plots
--------------------------

**Problem**: Missing parameter correlations and non-identifiability.

**Solution**: Always check pair plot for correlations:

.. code-block:: python

   pipeline.plot_pair(divergences=True)

   # If strong correlations visible, consider:
   # 1. Reparameterization
   # 2. More informative priors
   # 3. More data or different experimental conditions

Examples
========

Example 1: Maxwell Model with Full Diagnostics
----------------------------------------------

.. code-block:: python

   from rheojax.pipeline.bayesian import BayesianPipeline
   import numpy as np
   import pandas as pd

   # Generate synthetic data
   t = np.linspace(0.1, 10, 50)
   G0_true, eta_true = 1e5, 1e5
   G_true = G0_true * np.exp(-t * G0_true / eta_true)
   G_data = G_true + np.random.normal(0, 1e3, size=t.shape)

   # Save to CSV
   pd.DataFrame({'time': t, 'stress': G_data}).to_csv('maxwell_data.csv', index=False)

   # Complete workflow
   pipeline = (BayesianPipeline()
       .load('maxwell_data.csv', x_col='time', y_col='stress')
       .fit_nlsq('maxwell')
       .fit_bayesian(num_samples=2000, num_warmup=1000))

   # Check convergence
   diagnostics = pipeline.get_diagnostics()
   print(f"R-hat: {diagnostics['r_hat']}")
   print(f"ESS: {diagnostics['ess']}")
   print(f"Divergences: {diagnostics['divergences']}")

   # Generate all diagnostic plots
   (pipeline
       .plot_posterior(show=False).save_figure('posterior.pdf')
       .plot_trace(show=False).save_figure('trace.pdf')
       .plot_pair(show=False).save_figure('pair.pdf')
       .plot_forest(show=False).save_figure('forest.pdf')
       .plot_autocorr(show=False).save_figure('autocorr.pdf')
       .plot_rank(show=False).save_figure('rank.pdf')
       .plot_ess(show=False).save_figure('ess.pdf'))

   # Get summary
   summary = pipeline.get_posterior_summary()
   print(summary)

Example 2: Comparing Credibility Levels
---------------------------------------

.. code-block:: python

   from rheojax.models import Maxwell
   import numpy as np

   model = Maxwell()
   t = np.linspace(0.1, 10, 50)
   G_data = 1e5 * np.exp(-t / 0.01) + np.random.normal(0, 1e3, size=t.shape)

   # Fit
   model.fit(t, G_data)
   result = model.fit_bayesian(t, G_data)

   # Compare different credibility levels
   ci_68 = model.get_credible_intervals(result.posterior_samples, credibility=0.68)
   ci_95 = model.get_credible_intervals(result.posterior_samples, credibility=0.95)
   ci_997 = model.get_credible_intervals(result.posterior_samples, credibility=0.997)

   print("G0 Credible Intervals:")
   print(f"  68% (1 sigma): {ci_68['G0']}")
   print(f"  95% (2 sigma): {ci_95['G0']}")
   print(f"  99.7% (3 sigma): {ci_997['G0']}")

Example 3: Advanced ArviZ Analysis
----------------------------------

.. code-block:: python

   from rheojax.models import Maxwell
   import arviz as az
   import numpy as np

   # Fit model
   model = Maxwell()
   t = np.linspace(0.1, 10, 50)
   G_data = 1e5 * np.exp(-t / 0.01) + np.random.normal(0, 1e3, size=t.shape)

   model.fit(t, G_data)
   result = model.fit_bayesian(t, G_data, num_samples=2000)

   # Convert to InferenceData
   idata = result.to_inference_data()

   # Use ArviZ functions
   summary = az.summary(idata, ci_prob=0.95, ci_kind='hdi')
   print(summary)

   # Plot posterior with HDI
   az.plot_dist(idata, ci_prob=0.95, ci_kind='hdi')

   # Analyze effective sample size
   ess_bulk = az.ess(idata, var_names=['G0', 'eta'])
   print(f"ESS (bulk): {ess_bulk}")

   # Check Monte Carlo standard error
   mcse = az.mcse(idata, var_names=['G0', 'eta'])
   print(f"MCSE: {mcse}")

Troubleshooting Common Issues
=============================

Issue 1: R-hat > 1.01 (Not Converged)
-------------------------------------

**Symptoms:**

.. code-block:: text

   R-hat (G_0): 1.0341  [X] NOT converged

**Solutions:**

.. code-block:: python

   # Increase warmup iterations
   pipeline.fit_bayesian(
       num_warmup=2000,  # Was: 1000
       num_samples=2000,
       num_chains=4
   )

   # Check rank plot: Is histogram uniform?
   pipeline.plot_rank()  # Non-uniform -> not converged

Issue 2: ESS < 400 (Poor Sampling Efficiency)
---------------------------------------------

**Symptoms:**

.. code-block:: text

   ESS (G_0): 187  [X] Low (increase samples)

**Solutions:**

.. code-block:: python

   # Increase number of samples
   pipeline.fit_bayesian(
       num_warmup=1000,
       num_samples=5000,  # Was: 2000
       num_chains=4
   )

   # Check autocorrelation plot: Is mixing slow?
   pipeline.plot_autocorr()  # Slow decay -> high autocorrelation

Issue 3: High Divergence Rate (>1%)
-----------------------------------

**Symptoms:**

.. code-block:: text

   Divergences: 84 (1.05%)  [X] High

**Solutions:**

.. code-block:: python

   # Solution 1: Increase target_accept_prob
   pipeline.fit_bayesian(
       num_warmup=1000,
       num_samples=2000,
       num_chains=4,
       target_accept_prob=0.99  # Default: 0.90 warm start, 0.99 cold start
   )

   # Solution 2: Check pair plot to see where divergences occur
   pipeline.plot_pair(divergences=True)  # Red points show divergence locations

   # Solution 3: Use tighter parameter bounds
   model = Maxwell()
   model.parameters.set_bounds('G0', (5e4, 2e5))  # Tighter than (1e3, 1e7)
   model.parameters.set_bounds('eta', (5e2, 2e3))

Issue 4: Strong Parameter Correlations
--------------------------------------

**Symptoms:**

.. code-block:: python

   # Pair plot shows diagonal line between G_0 and eta
   import numpy as np
   G0_samples = result.posterior_samples['G0']
   eta_samples = result.posterior_samples['eta']
   correlation = np.corrcoef(G0_samples, eta_samples)[0, 1]
   print(f"Correlation: {correlation:.3f}")  # |rho| > 0.7

**This is often EXPECTED for rheological models:**

- Maxwell: :math:`G_0` and :math:`\eta` both affect relaxation time :math:`\tau = \eta/G_0`
- This is a physical correlation, not a problem
- If correlation > 0.9, consider collecting data at different time scales

Best Practices Checklist
========================

Before Running Bayesian Inference
---------------------------------

[done] Run NLSQ first (Stage 1) for warm-start

[done] Use meaningful parameter bounds

[done] Check data quality (outliers, noise level)

[done] Use multi-chain MCMC (``num_chains=4``)

When Running Inference
----------------------

[done] Start with ``num_warmup=1000``, ``num_samples=2000``

[done] Use warm-start from NLSQ (``BayesianPipeline`` does this after ``fit_nlsq``)

[done] Monitor progress (NumPyro shows progress bars)

After Inference
---------------

[done] **ALWAYS check convergence** (R-hat, ESS, divergences)

[done] Run all 6 ArviZ diagnostic plots

[done] Verify rank plot is uniform

[done] Check pair plot for correlations and divergences

[done] Document diagnostics in reports

Red Flags (Do Not Trust Results)
--------------------------------

- R-hat > 1.01 for any parameter

- Effective sample size (ESS) < 100 for any parameter

- Divergence rate > 5%

- Non-uniform rank plot

- Energy plot shows poor overlap

Model Support
=============

Bayesian support depends on the model and protocol. See the individual handbooks for limitations.
See :class:`rheojax.core.registry.ModelRegistry` (``ModelRegistry.list_models()``) for the current, authoritative
list of registered models across all families (Classical, Flow, Fractional, Multi-Mode, Giesekus, VLB, HVM/HVNM,
TNT, SGR, EPM, ITT-MCT, STZ, Hébraud-Lequeux, IKH/FIKH, SPP, and more).

Each model provides:

- ``.fit()`` -> NLSQ point estimation
- ``.fit_bayesian()`` -> NUTS posterior sampling
- ``.sample_prior()`` -> Prior predictive sampling
- ``.get_credible_intervals()`` -> Posterior uncertainty quantification

Performance Characteristics
===========================

NLSQ Optimization
-----------------

- **5-270x speedup** over scipy on CPU
- **Additional GPU acceleration** on CUDA systems
- Warm-start from good initial guesses improves convergence
- Typical: 50-500 iterations for rheological models

Bayesian Inference (NUTS)
-------------------------

- **2-5x faster convergence** with NLSQ warm-start vs cold start
- Typical settings: ``num_warmup=1000``, ``num_samples=2000``
- Good convergence: R-hat < 1.01, ESS > 400
- Warm-start reduces divergences significantly (10-100x fewer)
- Without a prior ``fit()``, NUTS can report good R-hat for a posterior far from
  the data; ``fit_bayesian`` warns in that case

Typical Performance
-------------------

.. list-table::
   :header-rows: 1
   :widths: 40 20 30

   * - Stage
     - Duration
     - Speedup with Warm-Start
   * - NLSQ optimization
     - 0.1-2s
     - N/A
   * - NUTS sampling (cold start)
     - 1-5 min
     - Baseline
   * - NUTS sampling (warm-start)
     - 0.5-1 min
     - **2-5x faster**
   * - ArviZ diagnostics
     - 1-5s
     - N/A

Further Reading
===============

**NumPyro Documentation**
   https://num.pyro.ai/en/stable/

**ArviZ Documentation**
   https://arviz-devs.github.io/arviz/

**NLSQ Repository**
   https://github.com/imewei/NLSQ

**MCMC Best Practices**
   - Vehtari et al. (2021). "Rank-Normalization, Folding, and Localization"
   - Gelman et al. (2013). "Bayesian Data Analysis"
   - Betancourt (2017). "A Conceptual Introduction to Hamiltonian Monte Carlo"

**RheoJAX Examples**
   See :doc:`../../examples/index` for 5 comprehensive Bayesian inference tutorial notebooks:

   1. ``examples/bayesian/01-bayesian-basics.ipynb`` - Complete NLSQ -> NUTS workflow
   2. ``examples/bayesian/02-prior-selection.ipynb`` - Prior elicitation and sensitivity
   3. ``examples/bayesian/03-convergence-diagnostics.ipynb`` - Master all 6 ArviZ diagnostic plots
   4. ``examples/bayesian/04-model-comparison.ipynb`` - WAIC, LOO, and model selection
   5. ``examples/bayesian/05-uncertainty-propagation.ipynb`` - Derived quantities and prediction bands
