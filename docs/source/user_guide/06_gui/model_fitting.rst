.. _gui-model-fitting:

=============
Model Fitting
=============

Model fitting is the **Fit** mode, a sequence of six steps: protocol & model,
data, nlsq, nuts, visualize, export.

Protocol and Model
==================

In step 1, choose the protocol (``flow_curve``, ``creep``, ``relaxation``,
``startup``, ``oscillation`` or ``laos``) and then a model.

Data
====

In step 2, select a dataset from the library (:doc:`data_loading`).

NLSQ Fit
========

Step 3 has a parameter table (Value, Min, Max, Fixed): edit initial values and
bounds, and check **Fixed** to hold a parameter constant. Then click
**▶ Run NLSQ**; **Cancel** stops a running fit. The result shows R², chi², the
mean percentage error and the run time.

- **multi-start**: restart the optimization from several initial points.
- **⚙ Fit Options**: optimization method (NLSQ or SciPy ``least_squares``),
  workflow, auto-bounds, stability, Jacobian mode, maximum iterations and
  tolerances.

Check that the fit converged and inspect the residuals before using the
parameters (:doc:`diagnostics`). A converged optimizer does not show that the
model is appropriate.

Next
====

Step 4 runs Bayesian inference from the NLSQ solution, or can be skipped
(:doc:`bayesian_inference`). Steps 5 and 6 are covered in :doc:`diagnostics`
and :doc:`exporting`.
