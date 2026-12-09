.. _gui-bayesian-inference:

===================
Bayesian Inference
===================

Step **4 nuts** of Fit mode samples the posterior with NumPyro NUTS, warm-started
from the NLSQ solution. **Skip NUTS** goes on without sampling.

Sampler Settings
================

.. list-table::
   :header-rows: 1
   :widths: 40 20

   * - Setting
     - Default
   * - Warmup
     - 500
   * - Samples
     - 1000
   * - Chains
     - 4
   * - Seed (**⚙ Sampler Options**)
     - 0
   * - Target accept (**⚙ Sampler Options**)
     - 0.8
   * - Max tree depth (**⚙ Sampler Options**)
     - library default

Priors
======

The priors editor sets a distribution per parameter: Normal, Log-Normal,
Uniform, Half-Normal, Exponential, Gamma or Beta.

Running
=======

Click **▶ Sample**; **Cancel** stops the run.

Convergence Checks
==================

The step flags a run when R-hat exceeds 1.05, effective sample size is below 400,
or the Bayesian fraction of missing information (BFMI) is below 0.3. The flags
do not block the next step. R-hat needs at least two chains.

For a flagged run: increase warmup and samples, check the priors and the data,
and reconsider whether the parameters are identifiable. Divergences suggest the
sampler could not resolve part of the posterior; raising the target acceptance
probability can help.

Plots and posterior summaries are in step 5 (:doc:`diagnostics`).
