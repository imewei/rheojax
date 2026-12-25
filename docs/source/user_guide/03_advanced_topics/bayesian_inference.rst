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
The mode is fixed when ``fit_bayesian`` starts, so a later ``.fit()`` call cannot change it.

.. warning::
   Pass ``test_mode`` whenever the data come from a different protocol than the last ``.fit()``.
   For plain arrays without ``test_mode``, ``fit_bayesian`` silently reuses the mode of the last fit,
   and the posterior then describes the wrong equation:

   .. code-block:: python

      model.fit(t, G_t, test_mode="relaxation")
      model.fit_bayesian(t, J_t, test_mode="creep")  # required: the last fit was relaxation

   ``RheoData`` with ``metadata={"test_mode": ...}`` carries its own mode.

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
prior ``fit()`` can do this: in the design experiments for the check, on
synthetic Zener data, the sampled curves ended up 43 to 54 times further from
the data than a least-squares fit, with R-hat 1.00 and no divergences.
``fit_bayesian`` therefore has two options that address this case:

``fit_check`` (``"off"`` by default, or ``"warn"``, ``"raise"``)
   Scores every posterior draw against a least-squares reference and reports
   whether the sampled curves are as close to the data as a plain fit can get.

``warm_start`` (``False`` by default)
   Fits a copy of the model on the same data and starts NUTS from the copy's
   parameter values. The model's own parameters are not changed.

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


   def report(label, check):
       print(label, check.status, "| reference:", check.reference_source)
       if check.status == "not_checked":
           print("  not checked:", check.reason)
       else:
           print(f"  bad draws: {check.bad_fraction:.1%} of {check.draws_scored}")
           print("  median RMS error, samples:  ", check.sample_error)
           print("  median RMS error, reference:", check.reference_error)


   # Cold start, check on: a Zener started from its defaults can settle far
   # from the data while R-hat stays near 1
   with warnings.catch_warnings(record=True) as caught:
       warnings.simplefilter("always")
       result = Zener().fit_bayesian(t, G, fit_check="warn", **opts)
   n_warned = sum(issubclass(w.category, FitCheckWarning) for w in caught)
   report("cold:", result.fit_check)
   print("  FitCheckWarning issued:", n_warned)

   # Same data, warm_start=True: NUTS starts from a least-squares fit of a copy
   result = Zener().fit_bayesian(t, G, fit_check="warn", warm_start=True, **opts)
   report("warm:", result.fit_check)
   print("  warm start applied:", result.fit_check.init.applied)

Output of this script (CPU, one run; the cold-start verdict depends on where
the sampler lands, and such a short run can also trigger the sampler's own
convergence notice):

.. code-block:: text

   cold: suspect | reference: copy_fit
     bad draws: 100.0% of 600
     median RMS error, samples:   {'real': 420.0902993295941}
     median RMS error, reference: {'real': 5.464434085913763}
     FitCheckWarning issued: 1
   warm: ok | reference: copy_fit
     bad draws: 0.0% of 600
     median RMS error, samples:   {'real': 5.267178140075183}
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
   that disagree with the data can trigger ``suspect`` when enough draws miss
   the reference.

``not_checked``
   There is no verdict; ``result.fit_check.reason`` says why (too little
   data, all-zero data, abscissae repeated unequally, no free parameter, a
   reference fit that failed, did
   not converge or changed the parameter set, a reference snapshot that did
   not converge or lies outside the sampler's support, a model-specific guard,
   an error inside the check). These abstentions neither warn nor raise:
   under ``"raise"`` only ``suspect`` fails, and a ``not_checked`` run exits
   successfully. (A requested warm start that could not be applied can still
   emit its own ``RuntimeWarning``, see below.) The one exception is an
   unexpected failure of the check itself (an exception while setting up or
   scoring, not a deliberate abstention such as too little data or no free
   parameter): the verdict is ``not_checked`` with ``result.fit_check.error``
   ``True``, and a ``FitCheckWarning`` is issued under both ``"warn"`` and
   ``"raise"`` (after the result is stored). The check never raises for it,
   and ``rheojax bayesian`` exits 0 and writes the result, with ``"error":
   true`` in the JSON ``fit_check``; the app shows a "fit check failed to run"
   line. If the caller promotes warnings to errors (``-W error``,
   ``warnings.simplefilter("error")``), the warning is raised from
   ``fit_bayesian`` with the result already stored on the model
   (``model._bayesian_result``); ``rheojax bayesian`` and the app recover that
   stored result, so the command still exits 0 with the output written. The
   same holds for a promoted warning for a ``suspect`` verdict under
   ``"warn"``: the result is written and the exit code is 0. Only a
   ``FitCheckError`` (``suspect`` under ``"raise"``) gives exit code 1; to
   fail the command on suspect results, use ``--fit-check raise``. If no
   result was stored, nothing is written and the exit code is 1.

``off``
   The check was not requested (the default).

The result is stored on the model (``model._bayesian_result``) before the
fit-check warning or error is issued, and ``FitCheckError.result`` carries it,
rebuilt from plain data without the live sampler (``mcmc=None``), so it
survives a process boundary. The sampler's own convergence notices can be
issued earlier. Besides ``status`` and ``reason`` the verdict holds
``bad_fraction``, ``draws_scored``, the median RMS error of the samples and of
the reference per part (``sample_error``, ``reference_error``),
``reference_source`` and ``init`` (whether a warm start was requested,
attempted and applied, with a ``note``).

**Scope.** The check compares the sampled curves with a least-squares
reference *in sample*. It does not judge the noise parameters, whether the
parameters are identified, global exploration of the posterior, or predictive
adequacy, and a wrong model that the fit and the sampler handle equally well
passes. In linear space the error is absolute and dominated by the large
points, as in the likelihood; use ``likelihood_space="log"`` (positive data)
for a relative check.

**One-sided, per part.** Each part (real, imaginary, or log) is judged
against its own reference error. For a fixed set of draws, a larger reference
RMS in a part raises that part's cutoff, so within a part a poor reference
lowers sensitivity and does not create alarms. Parts are not pooled: a
reference that is worse overall but fits one part better lowers that part's
cutoff and can change the verdict for the same draws.

**Reference.** The model's own fit values are the reference, at no extra fit,
only when the snapshot recorded at the end of ``fit()`` matches this call and
the parameters still hold those values. The match covers the data (values and
order), test mode, protocol inputs, likelihood space and unit labels, and
each parameter's name, effective bounds, fixed flag, prior and units
(``reference_source`` ``"fitted"``; ``"caller_values"`` when the app wrote
them). A matching snapshot that did not converge, has non-finite values or
lies outside the sampler's support gives ``not_checked`` without a
reference-only copy fit, and so does a guard that rules the check out
beforehand (no free parameter, all-zero data, the HebraudLequeux time-axis
guard below). In the guard case a requested, eligible warm start can still
fit a copy for initialization; the guard reason is then still the one
reported. Otherwise, when the
check is enabled and eligible, one ``fit()`` of a copy supplies the reference
(``"copy_fit"``), also for a fitted model whose snapshot no longer matches
(other data, edited priors, bounds or values). Reference and draws are scored through the same
forward function the sampler used. The copy fit is shared with
``warm_start=True``, so a warm-started run pays it once.

Warm Start
----------

With ``warm_start=True`` on a model that was not fitted, a copy of the model
is fitted on the same data, test mode and protocol inputs, and its parameter
values become the NUTS start. The copy leaves the live model's parameters and
fitted flag unchanged; the sampling call itself still updates the model's
state as any ``fit_bayesian`` call does (stored data, test mode, the Bayesian
result).

* A non-empty ``initial_values`` wins: the start is that mapping (a partial
  mapping is completed by the sampler as usual) and the copy, if the check is
  enabled and eligible, serves the reference only. When planning reaches
  that branch, the note in ``result.fit_check.init`` on an unfitted model
  reads ``initial_values given``, and on a fitted or app-started model it is
  the fitted or app note below; the explicit values win either way. These
  early returns set no note: no free parameter, a matching snapshot that did
  not converge, has non-finite values or lies outside the sampler's support,
  an unsupported ``likelihood_space``, and a guard (all-zero data, a
  model-specific guard) with ``warm_start=False``. With ``warm_start=True`` a
  guard does not stop planning: it runs with checking off, so the early returns
  above apply except the outside-support one, which needs checking on (a
  snapshot outside the support keeps its provenance note under a guard); a
  guarded run with no free parameter has no note either. Only a plan that gets
  past them sets the notes above. An empty ``{}``
  counts as not given.
* On a fitted model, or when the app wrote start values onto it, the request
  is skipped with a note in ``init.note`` and the start stays the model's
  values. A fitted model whose snapshot does not match still gets a copy fit
  for the reference, if the check is enabled and eligible.
* If the copy cannot be made or fitted, does not converge, changes the
  parameter set, has non-finite values
  or lies outside the sampler's support, sampling starts cold and a
  ``RuntimeWarning`` ("warm start skipped (...)") says so, even when the final
  status is ``not_checked``.
* ``init.applied`` is ``False`` when the requested start was not used as
  planned: the cases above, copy values moved into the sampler's safe interval
  (listed in the note), or a NumPyro fallback to uniform initialisation.

The copy only provides starting values: anything else ``fit()`` learns is not
transferred, so the result can differ slightly from calling ``fit()`` and then
``fit_bayesian()``. Like that sequence, it samples with the warm-start NUTS
defaults (``target_accept_prob=0.90``, ``max_tree_depth=8``) whenever the
sampler recognizes a start (a non-empty ``initial_values``, which includes the
copy's values, or a fitted model) and the caller did not set those options
themselves. A cold start after a failed copy is not that case.

In ``Pipeline.fit_bayesian`` the pipeline-level ``warm_start`` (default
``True``) is now also passed to an unfitted model, however it was resolved
(``model="<name>"``, an instance, or an unfitted last model): the model fits a
copy and NUTS starts from it. Before, such a call started from the model's
defaults. A fitted model starts from its fit values as before.
``warm_start=False`` there still builds midpoint start values.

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
Under ``raise`` a ``suspect`` result does not stop the steps after it: each
later step that succeeds runs, then the pipeline fails with
``Pipeline execution failed: <message>`` and exit code 1. A later step that
fails itself stops the run with its own error. With several suspect
``bayesian`` steps the first suspect error is the one raised, and each later
one is attached to it as a note, which the command prints. A later
``fit`` or ``bayesian`` step replaces the posterior the pipeline holds. To keep the
draws of a strict step, put the directory export directly after it. Raw draws
persist only through a directory export (``posterior_samples.npz``); an Excel
export holds summaries only. Paths in a YAML pipeline must be relative; they
are resolved from the directory the command runs in.

.. code-block:: yaml

   version: "1"
   name: checked bayesian fit
   defaults:
     test_mode: relaxation
   steps:
     - type: load
       file: relaxation.csv   # relative to the working directory
       x_col: time
       y_col: G_t
     - type: fit
       model: zener
     - type: bayesian
       fit_check: raise
       num_samples: 1000
     - type: export
       output: bundle         # directory; draws in bundle/results/posterior_samples.npz

Run it with ``rheojax run pipeline.yaml`` from the directory that holds
``relaxation.csv``.

**Batch replay.** ``BatchPipeline`` re-applies the template's ``fit_check`` and
``likelihood_space``. A ``FitCheckError`` marks that file as failed and stops
the replay of that file (later steps, such as an export, do not run); the
sampled result stays reachable as ``batch.errors[i][1].result``. Each
recorded Bayesian step keeps its own options, so two Bayesian calls on one
model replay with their own ``fit_check`` and ``warm_start``.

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
loaded host; one measurement campaign, not a benchmark; see "Measurement
conditions" below).

.. list-table::
   :header-rows: 1
   :widths: 28 26 26 20

   * - Model
     - Cold call (copy fit)
     - After an NLSQ fit
     - Cold verdict
   * - Maxwell, relaxation
     - 15.7% (27.1% on the first call of a process)
     - 5.9% (snapshot reused)
     - ok
   * - Zener, oscillation
     - 7.9% (20.3% on the first call)
     - 3.0% (snapshot reused)
     - ok (1 of 10 calls suspect: one chain stuck)
   * - Maxwell and Zener pooled (new data on every call)
     - median 17.3%; 15 of 20 calls over 10%
     - -
     -
   * - GeneralizedMaxwell, 6 modes
     - 6.1% (11.8% first warn call of a second process)
     - 1.9% (the fit had reduced the model to 4 modes)
     - ``not_checked`` in all measured cold runs
   * - HebraudLequeux, flow curve
     - 1.9% (3.2%)
     - 1.1% (snapshot reused)
     - ok
   * - GiesekusSingleMode, startup (ODE)
     - 39% (50%)
     - 20% (a copy is fitted again; see Limits)
     - ok
   * - LatticeEPM (L=8)
     - not measured at 2000 x 4; see Limits
     - -
     - ok (10 warm-up, 10 draws, 1 chain)

The Maxwell and Zener rows use new data on every call. The
GeneralizedMaxwell, HebraudLequeux and Giesekus rows re-sample one data set,
which lets compile caches hit; with new data on every call both the extra
time and the sampling time would change, so the effect on their percentages is
not known. Scoring 8000 draws on 1000 data values grows the process by less
than 8 MiB and takes 0.1 to 0.3 s.

The criterion for switching the default to ``"warn"`` was a median extra cost
on a cold call under 10% of sampling time for the classical and multimode
models, together with acceptable detection on a many-parameter model, and the
maintainer's approval. An earlier design draft named ``"warn"`` as the
default; that provisional choice is superseded. The cost criterion is not met:
the classical (Maxwell and Zener) result is a median of 17.3%, with 15 of 20
cold calls over 10%. Adding four GeneralizedMaxwell calls made on repeated
data gives a mixed fresh/repeated-data pool with a median of 15.5% (16 of 24
over 10%), and the multimode model was never checked on a cold call in the
measured six-mode runs (the copy fit's default mode reduction changed the
parameter set in all of them; the copy fit now keeps all modes, and those
calls were not re-measured). The
default therefore stays ``"off"``. Calling ``fit()`` first only moves the cost
of the extra fit there; the calls that reused the fit snapshot cost 1 to 6% in
the table.

Measurement conditions
----------------------

* **Host and settings.** One 20-core Linux machine, shared and loaded (load
  average 7 to 24 during the runs), CPU only, two OpenMP threads, vectorized
  NumPyro chains, JAX persistent compilation cache on. Timing is the extra
  time of the check inside the call (copy fit, scoring) over the same call's
  sampling time.
* **Maxwell and Zener cost.** Relaxation (Maxwell, 40 points) and oscillation
  (Zener, 30 frequencies, 60 values) with 2% relative noise and a new noise
  and sampler seed for every call; three or four fresh processes plus
  one 24-call process per model; 1000 warm-up, 2000 draws, 4 chains.
* **GeneralizedMaxwell, HebraudLequeux, Giesekus cost.** One data set per
  model, re-sampled in every call: GeneralizedMaxwell with 6 modes (13
  parameters, 60 times), HebraudLequeux flow curve (16 rates, alpha 0.3),
  Giesekus startup at a shear rate of 10 (40 times). Few calls per row (1 to
  3).
* **GeneralizedMaxwell detection.** 50 replicates per scenario with noise
  seeds 0 to 49, 500 warm-up steps (10 for the truncated warm-up scenario), 500
  draws per chain, 4 chains in all four scenarios (reduced), 60 times, 2%
  noise, on the fitted path.
* **Not measured.** Real experimental data, correlated or systematic noise,
  LatticeEPM at 2000 x 4, FluidityLocal (too slow), GeneralizedMaxwell,
  HebraudLequeux and Giesekus with new data on every call, HebraudLequeux
  relaxation, startup and LAOS, the app end to end.
* **Separately labelled runs.** The 39% Giesekus figure comes from the
  repeated-data runs; the "43 to 54 times" Zener figure above comes from the
  design experiments for the check (synthetic Zener data, 4 seeds, 4 chains),
  not from the cost campaign.

Limits
------

* **HebraudLequeux.** The reference is the model's own ``fit()``, which fits
  log stress. On the near-yield flow-curve data (alpha 0.3, 20 rates, 2%
  noise, 10 seeds) its overall linear RMS was 1.00 to 1.94 times (median 1.12)
  that of the best curve the sampler's likelihood admits. A looser reference
  lowers sensitivity: a posterior up to about twice as far from the data as
  that optimum can pass. No false alarm was seen (10 of 10 ``ok``). In creep
  near yield the measured ratio was about 1.0001 on 15 of 15 fits, but that
  window is elastic-dominated and does not show that other protocols share the
  optimum; relaxation, startup and LAOS were not measured.
* **HebraudLequeux, stale time axis.** For its time-domain protocols (creep,
  relaxation, startup, LAOS) with a stored fit ``t_max`` and
  ``jit_model_args=True``, the sampler's time grid follows that ``t_max``, not
  the data. For a record whose end differs, the check is ``not_checked`` with
  that reason. With ``jit_model_args=False`` that guard does not apply (the
  other eligibility checks still do). Measured for creep.
* **Precision floor.** The variance term uses at least ``REFERENCE_FLOOR =
  1e-3`` times the RMS of each part (an absolute 1e-3 in log space), so
  noise-free data do not make every draw look bad. On the synthetic SAOS
  curves measured (Zener, an elastic-dominated Zener, Maxwell; 50 seeds per
  level) the reference error was below the floor for most seeds at 0.1% noise
  and below, for one seed in 50 of the elastic-dominated Zener loss part at
  0.3% (ratio 0.929), and for none at 1%, 3% and 10% (150 case-seed
  combinations per level; smallest reference/floor ratio, storage/loss, 4.85
  and 3.11 at 1%, 14.8 and 9.44 at 3%, 50.9 and 33.6 at 10%). The transition
  is near 0.1% noise on these curves, not a hard threshold. The floor is a
  pooled RMS-level tolerance, not a per-point bound: in linear space a miss
  confined to small points of a wide-range curve can pass (use
  ``likelihood_space="log"``).
* **Small data.** The gate counts distinct finite abscissae (real and
  imaginary parts each count) against the sampled model parameter sites
  (noise scales excluded) and needs ``DATA_PER_LATENT = 4`` per site, else
  ``not_checked``. Rows that repeat an abscissa add no residual degrees of
  freedom; when some abscissae are repeated more often than others the check
  is ``not_checked``. Unequal counts can come from legitimate independent
  measurements, but the inputs do not establish that the rows are
  independent, and the RMS errors would weight the abscissae unequally. It
  does not establish independence and does not catch
  serially correlated records. It runs after sampling, so a data set that is
  too small still pays for a copy fit. With the gate bypassed, the number of
  ``suspect`` results observed was 0 of 145 runs at 3 distinct points per
  site and 0 of 410 at 4 to 8, and 5 of 60 (Maxwell), 6 of 60 (Zener) and 1 of
  25 (6-mode GeneralizedMaxwell) at 2, mostly runs whose chains disagree.
  Those runs reuse noise and sampler seeds across sizes, so they are
  descriptive counts, not an error-rate estimate. In the power test on a
  two-parameter line (a constant shift of exact posterior draws, 5% noise),
  95% detection needed 12 residual degrees of freedom for a centre twice as
  far from the data as the reference and 30 for 1.25 times; that is the tested
  grid, not a minimum for other models.
* **GeneralizedMaxwell.** The check's own copy fit passes
  ``optimization_factor=None``, so it keeps the sampler's modes and a cold
  call gets a verdict (and the requested ``warm_start``); the public
  ``fit()`` default, which reduces modes, is unchanged. A default ``fit()``
  before sampling reduces the model, which is then checked on the reduced
  model. Observed with ``fit(optimization_factor=None)`` first, with 50 replicates per scenario (500
  warm-up steps except 10 for the truncated warm-up scenario; 500 draws per
  chain and 4 chains in all): 0 of 50 suspect on the baseline (0 of 10
  among those whose relabelled R-hat was below 1.05; one-sided 95% upper bound
  5.8% for this 50-replicate design only), 44 of 50 with a truncated warm-up
  from a poor start, 4 of 50 with a narrow wrong prior on one ``tau``, 50 of
  50 with priors on the wrong scale. In an exploratory analysis, the 60 runs
  whose median draw error exceeded 1.5 times the reference's were all
  suspect; that cut was chosen after seeing the replicates and has no held-out
  validation. The worst baseline run had 1.75% bad draws against the 2% cut,
  and 6 truncated runs stayed ``ok`` at 1.35 to 1.8%, so the margin is thin.
  The maximum raw R-hat of the baseline runs has a median of 3.5 (range 1.09
  to 11.7), so ``ok`` here means "draws as good as the reference", not
  "converged".
* **ODE models.** When ``fit()`` does not record its protocol arguments (seen
  with ``GiesekusSingleMode`` and ``gamma_dot``) the fit snapshot cannot be
  matched, and every fit-then-sample call fits a copy (20% of sampling time in
  the Giesekus row above). Verdicts with the two reference choices were not
  compared. Other ODE models were not surveyed.
* **App.** The app's default NUTS priors (suggestions written as parameter
  priors) are part of the reference key. In a code census of the registered
  models that can be built with defaults, 57 of 59 kept at least one suggested
  prior, so for them the NLSQ snapshot is not reused and a copy is fitted;
  reuse and copy were emulated at the service level for Maxwell and Zener
  only. The copy starts from the NLSQ values, so it is expected to cost less
  than a cold copy fit (the Giesekus case is the nearest measured analogue);
  this was not measured through the app.
* **LatticeEPM.** Not measured at 2000 x 4; "hours per call" is an
  extrapolation from a 10-warm-up, 10-draw, 1-chain run. Separate
  measurements: a preparation phase of 5.6 s inside that cold run, which
  includes the copy fit (8.9 s for a
  standalone ``fit()``), scoring 8000 draws in 31.6 s in a separate probe, and
  792 s of sampling for the 10/10/1 run.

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

For ``GeneralizedMaxwell``, a high R-hat often means that the model has more modes than the
data can resolve. More warmup does not fix this: refit with a smaller ``n_modes``. The
convergence warning suggests it when more than one mode is sampled.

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

.. note::
   In ``GeneralizedMaxwell`` with several modes, the :math:`(G_i, \tau_i)` pairs are interchangeable:
   swapping two modes gives the same prediction. Chains can settle on different orderings, so R-hat
   stays high for the individual :math:`G_i` and :math:`\tau_i`, and more samples may not help. Do not
   interpret those marginals when R-hat is high. Use fewer modes, or judge the fit on the predicted
   curve instead.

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
