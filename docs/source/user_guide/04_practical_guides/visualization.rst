.. _visualization_guide:

Visualization Guide
===================

.. admonition:: Learning Objectives
   :class: note

   After completing this section, you will be able to:

   1. Create publication-quality rheological plots
   2. Apply three visualization templates (default, publication, presentation)
   3. Customize plot styles and export for journals
   4. Generate MCMC diagnostic plots

.. admonition:: Prerequisites
   :class: important

   - :doc:`../02_model_usage/getting_started` — Basic fitting
   - :doc:`../03_advanced_topics/bayesian_inference` (for Bayesian plots)

Basic Plotting
--------------

**Automatic plot type detection**:

.. code-block:: python

   from rheojax.io import auto_load
   from rheojax.visualization import plot_rheo_data
   import matplotlib.pyplot as plt

   data = auto_load('experiment.txt')
   fig, ax = plot_rheo_data(data, style='publication')
   plt.savefig('figure.png', dpi=300)

**Templates**:

- ``style='default'``: Standard matplotlib
- ``style='publication'``: Journal-ready (larger fonts, clean)
- ``style='presentation'``: Slides (extra-large fonts, bold)

Bayesian Diagnostics
--------------------

.. code-block:: python

   from rheojax.models import Maxwell
   from rheojax.visualization import generate_diagnostic_suite

   model = Maxwell()
   model.fit(data.x, data.y, test_mode='oscillation')
   bayesian_result = model.fit_bayesian(
       data.x, data.y, test_mode='oscillation',
       num_warmup=1000, num_samples=2000, seed=0)

   # Pair, forest, energy, autocorrelation, rank and ESS plots
   generate_diagnostic_suite(bayesian_result, output_dir='diagnostics')

Summary
-------

RheoJAX provides automatic plot type selection and three templates for different use cases.
``generate_diagnostic_suite`` produces the MCMC diagnostic plots.
