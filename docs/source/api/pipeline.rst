Pipeline API
============

This page documents the high-level Pipeline API for rheological analysis workflows.

Overview
--------

The Pipeline API provides a fluent interface for chaining operations from data loading through model fitting and export. It's designed for rapid analysis with minimal boilerplate code.

**Core Components**:

1. **Pipeline**: Base fluent API with method chaining
2. **Specialized Workflows**: Pre-configured pipelines for common tasks
3. **PipelineBuilder**: Programmatic pipeline construction
4. **BatchPipeline**: Process multiple datasets

Basic Pipeline
--------------

.. autoclass:: rheojax.pipeline.Pipeline
   :members:
   :undoc-members:
   :show-inheritance:

**Description**: Core pipeline class providing fluent method chaining for rheological analysis workflows.

**Example - Basic Usage**:

The file names in the examples on this page are placeholders: ``data.txt`` holds
an oscillation sweep (``G'``, ``G''``) and ``relaxation.csv`` holds
``time`` and ``G_t`` columns.

.. code-block:: python

   from rheojax.pipeline import Pipeline

   # Create pipeline and chain operations
   pipeline = (Pipeline()
       .load('data.txt')                   # Load data
       .fit('maxwell')                     # Fit model (NLSQ)
       .plot(show=True))                   # Visualize

   result = pipeline.get_fit_result()
   print(f"R^2 = {result.r_squared:.4f}")
   print(f"Parameters: {pipeline.get_fitted_parameters()}")

**Key Methods**:

``load(file_path, format='auto', **kwargs)``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Load data from a file. To start from a ``RheoData`` object, pass it to the
constructor: ``Pipeline(data)``.

**Parameters**:

- ``file_path`` (str or Path): File path
- ``format`` (str): 'auto' (default) or an explicit format such as 'csv'
- ``test_mode`` (str, optional): Protocol of the data, e.g. 'relaxation'
- ``**kwargs``: Reader-specific arguments such as ``x_col`` and ``y_col``

**Returns**: self (for chaining)

**Example**:

.. code-block:: python

   import numpy as np
   from rheojax.core import RheoData

   # Auto-detect format
   pipeline = Pipeline().load('data.txt')

   # Explicit format and columns
   pipeline = Pipeline().load('relaxation.csv', format='csv',
                              x_col='time', y_col='G_t')

   # From a RheoData object
   t = np.logspace(-2, 1, 50)
   data = RheoData(x=t, y=1e5 * np.exp(-t), domain='time',
                   initial_test_mode='relaxation')
   pipeline = Pipeline(data)

``transform(transform, **kwargs)``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Apply data transform.

**Parameters**:

- ``transform`` (str or BaseTransform): Registry name, e.g. 'smooth_derivative',
  'fft_analysis', 'cox_merz' (see ``TransformRegistry.list_transforms()``)
- ``**kwargs``: Constructor arguments of the transform

**Returns**: self (for chaining)

**Example**:

.. code-block:: python

   # Savitzky-Golay first derivative (deriv >= 1)
   pipeline = (Pipeline()
       .load('relaxation.csv', x_col='time', y_col='G_t')
       .transform('smooth_derivative', deriv=1, window_length=11))

   # Chained: differentiate, then take the spectrum
   pipeline = (Pipeline()
       .load('relaxation.csv', x_col='time', y_col='G_t')
       .transform('smooth_derivative', deriv=1, window_length=11)
       .transform('fft_analysis', window='hann'))

``fit(model, method='auto', **fit_kwargs)``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Fit rheological model to data.

**Parameters**:

- ``model`` (str or BaseModel): Model name or instance
- ``method`` (str): Optimization method
- ``**fit_kwargs``: Options passed to ``model.fit``

**Returns**: self (for chaining)

Set initial values and bounds on a model instance, then pass the instance.

**Example**:

.. code-block:: python

   from rheojax.models import Maxwell

   # By name
   pipeline = Pipeline().load('data.txt').fit('maxwell')

   # With initial values and bounds
   model = Maxwell()
   model.parameters.set_bounds('G0', (1e3, 1e7))    # Pa
   model.parameters.set_bounds('eta', (1e1, 1e7))   # Pa.s
   model.parameters.set_value('G0', 1e5)
   model.parameters.set_value('eta', 1e5)
   pipeline = Pipeline().load('data.txt').fit(model)

   # Several models (comparison)
   pipeline = (Pipeline()
       .load('data.txt')
       .compare_models(['maxwell', 'zener', 'springpot']))

``plot(show=True, style='default', include_prediction=False, **plot_kwargs)``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Plot the current data. ``plot_fit()`` plots the data with the fitted model.

**Parameters**:

- ``show`` (bool): Display interactive plot
- ``style`` (str): Plot style - 'default', 'publication', 'presentation'
- ``include_prediction`` (bool): Overlay the model prediction

**Returns**: self (for chaining)

**Example**:

.. code-block:: python

   pipeline = Pipeline().load('data.txt').fit('maxwell')

   # Show plot
   pipeline.plot(show=True)

   # Save to file
   pipeline.plot(show=False, include_prediction=True)
   pipeline.save_figure('fit_result.png', dpi=300)

   # Fit with residual panel
   pipeline.plot_fit(show=True, style='publication', show_residuals=True)

``save(file_path, format=None, **kwargs)``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Save the current data. Use ``export()`` for a full analysis report.

**Parameters**:

- ``file_path`` (str or Path): Output file path
- ``format`` (str, optional): 'hdf5', 'excel', 'csv'; inferred from the suffix
- ``**kwargs``: Format-specific options

**Returns**: self (for chaining)

**Example**:

.. code-block:: python

   # HDF5 data
   pipeline.save('results.hdf5')

   # Excel analysis report (parameters, data, figures)
   pipeline.export('report.xlsx')

Reading results
~~~~~~~~~~~~~~~

- ``get_fit_result()``: ``FitResult`` with ``params``, ``r_squared``, ``rmse``,
  ``aic``, ``bic``, ``fitted_curve``, ``residuals``
- ``get_fitted_parameters()``: dict of parameter values
- ``get_result()``: current ``RheoData``
- ``get_last_model()``: fitted model instance

**Example**:

.. code-block:: python

   result = pipeline.get_fit_result()

   print(f"R^2 = {result.r_squared:.4f}")
   print(f"RMSE = {result.rmse:.2e}")
   for name, value in pipeline.get_fitted_parameters().items():
       print(f"  {name} = {value:.4e}")

Specialized Workflows
---------------------

MastercurvePipeline
~~~~~~~~~~~~~~~~~~~

.. autoclass:: rheojax.pipeline.MastercurvePipeline
   :members:
   :undoc-members:
   :show-inheritance:

**Description**: Pre-configured pipeline for time-temperature superposition analysis.

**Example**:

.. code-block:: python

   from rheojax.pipeline import MastercurvePipeline

   # Reference temperature in kelvin; C1 and C2 are fitted from the data when
   # omitted (pass both to use fixed constants)
   mc_pipeline = MastercurvePipeline(reference_temp=323.15)

   # Load and process multi-temperature data (temperatures in kelvin)
   files = ['data_25C.txt', 'data_40C.txt', 'data_55C.txt', 'data_70C.txt']
   temperatures = [298.15, 313.15, 328.15, 343.15]

   mc_pipeline.run(files, temperatures)   # returns the pipeline

   # Access mastercurve results
   mastercurve = mc_pipeline.get_result()
   shift_factors = mc_pipeline.get_shift_factors()
   wlf_params = mc_pipeline.wlf_parameters   # {'C1', 'C2', 'T_ref', 'source'}

   print(f"WLF C1 = {wlf_params['C1']:.2f}")
   print(f"WLF C2 = {wlf_params['C2']:.2f} K")

   # Fit model to mastercurve
   mc_pipeline.fit('fractional_maxwell_gel')
   mc_pipeline.plot(show=True, style='publication')

**Key Methods**:

- ``run(files, temperatures)``: Create mastercurve from files (temperatures in kelvin)
- ``fit(model)``: Fit model to mastercurve
- ``get_shift_factors()``: Get temperature shift factors
- ``wlf_parameters``: WLF constants used (``C1``, ``C2``, ``T_ref``, ``source``)

ModelComparisonPipeline
~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: rheojax.pipeline.ModelComparisonPipeline
   :members:
   :undoc-members:
   :show-inheritance:

**Description**: Systematically compare multiple models on the same dataset.

**Example**:

.. code-block:: python

   from rheojax.io import auto_load
   from rheojax.pipeline import ModelComparisonPipeline

   # Models to compare
   models = ['maxwell', 'zener', 'fractional_maxwell_gel',
             'fractional_kelvin_voigt', 'springpot']

   # Create comparison pipeline
   comparison = ModelComparisonPipeline(models)

   # Fit all models to one dataset
   comparison.run(auto_load('data.txt'))

   # Print comparison: {model name: metrics}
   print(f"{'Model':<30} {'R^2':<10} {'RMSE':<12} {'AIC':<12}")
   print("-" * 70)
   for name, row in comparison.get_comparison_table().items():
       print(f"{name:<30} {row['r_squared']:<10.4f} "
             f"{row['rmse']:<12.2e} {row['aic']:<12.1f}")

   # Name of the best model; AIC and BIC are minimized
   best = comparison.get_best_model(metric='aic')
   print(f"Best model (AIC): {best}")
   print(comparison.get_model_result(best)['parameters'])

**Key Methods**:

- ``run(data)``: Fit all models
- ``get_comparison_table()``: Metrics per model (``rmse``, ``rel_rmse``,
  ``r_squared``, ``aic``, ``bic``, ``n_params``)
- ``get_best_model(metric='rmse', minimize=True)``: Name of the best model; use
  ``minimize=False`` for ``r_squared``
- ``get_model_result(name)``: Full result for one model

CreepToRelaxationPipeline
~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: rheojax.pipeline.CreepToRelaxationPipeline
   :members:
   :undoc-members:
   :show-inheritance:

**Description**: Convert creep compliance J(t) to relaxation modulus G(t). Only
the approximate conversion :math:`G(t) \approx 1/J(t)` is implemented
(``method='exact'`` raises ``NotImplementedError``).

**Example**:

.. code-block:: python

   from rheojax.io import load_csv
   from rheojax.pipeline import CreepToRelaxationPipeline

   creep = load_csv('creep.csv', x_col='time', y_col='compliance')

   converter = CreepToRelaxationPipeline()
   converter.run(creep, method='approximate')
   relaxation_data = converter.get_result()

   # Fit model to relaxation data
   converter.fit('maxwell')
   converter.plot(show=True)

FrequencyToTimePipeline
~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: rheojax.pipeline.FrequencyToTimePipeline
   :members:
   :undoc-members:
   :show-inheritance:

**Description**: Convert frequency-domain data G*(omega) to the relaxation modulus G(t) via a Prony-series fit to G' and G''.

**Example**:

.. code-block:: python

   from rheojax.io import auto_load
   from rheojax.pipeline import FrequencyToTimePipeline

   frequency_data = auto_load('data.txt')   # RheoData, domain="frequency"

   # G*(omega) -> G(t) via a Prony-series fit to G' and G''
   # (input needs both G' and G'': complex y or an (N, 2) array)
   ft_pipeline = FrequencyToTimePipeline()
   ft_pipeline.run(
       frequency_data,
       time_range=(1e-3, 1e3),   # Time range for output (s); default 1/w_max..1/w_min
       n_points=200,             # Number of time points
   )
   time_data = ft_pipeline.get_result()

BayesianPipeline
~~~~~~~~~~~~~~~~

.. autoclass:: rheojax.pipeline.bayesian.BayesianPipeline
   :members:
   :undoc-members:
   :show-inheritance:

**Description**: Specialized pipeline for Bayesian rheological analysis with NLSQ -> NUTS workflow.

**Key Features**:

- NLSQ optimization for fast point estimation
- Automatic warm-start for NumPyro NUTS sampling
- Comprehensive ArviZ diagnostics (6 plot types)
- Fluent API for method chaining
- Convergence monitoring (R-hat, ESS, divergences)

**Example - Complete Bayesian Workflow**:

.. code-block:: python

   from rheojax.pipeline.bayesian import BayesianPipeline

   # Create and execute pipeline
   pipeline = (BayesianPipeline()
       .load('relaxation.csv', x_col='time', y_col='G_t',
             test_mode='relaxation')
       .fit_nlsq('maxwell')                    # Fast point estimate
       .fit_bayesian(num_samples=2000,         # NUTS with warm-start
                     num_warmup=1000)
       .plot_posterior()                       # Posterior distributions
       .plot_trace()                           # MCMC trace plots
       .save('results.hdf5'))                  # Export data

   # Access results
   summary = pipeline.get_posterior_summary()
   diagnostics = pipeline.get_diagnostics()
   intervals = pipeline.get_last_model().get_credible_intervals(
       pipeline._bayesian_result.posterior_samples, credibility=0.95)

**Example - ArviZ Diagnostic Suite**:

.. code-block:: python

   # Comprehensive MCMC quality assessment
   (pipeline
       .plot_pair(divergences=True)        # Parameter correlations with divergences
       .plot_forest(hdi_prob=0.95)         # Credible intervals comparison
       .plot_energy()                       # NUTS energy diagnostic
       .plot_autocorr()                     # Mixing diagnostic
       .plot_rank()                         # Convergence diagnostic
       .plot_ess(kind='local'))            # Effective sample size

   # Convert to ArviZ InferenceData for advanced analysis
   idata = pipeline._bayesian_result.to_inference_data()
   import arviz as az
   az.summary(idata)

**Key Methods**:

- ``fit_nlsq(model_name, **kwargs)``: NLSQ optimization for point estimation
- ``fit_bayesian(num_samples, num_warmup, **kwargs)``: NumPyro NUTS sampling with warm-start
- ``plot_posterior(**kwargs)``: Plot posterior distributions
- ``plot_trace(**kwargs)``: Plot MCMC trace diagnostics
- ``plot_pair(**kwargs)``: Plot parameter correlations (ArviZ)
- ``plot_forest(**kwargs)``: Plot credible intervals (ArviZ)
- ``plot_energy(**kwargs)``: Plot NUTS energy diagnostic (ArviZ)
- ``plot_autocorr(**kwargs)``: Plot autocorrelation (ArviZ)
- ``plot_rank(**kwargs)``: Plot rank diagnostic (ArviZ)
- ``plot_ess(**kwargs)``: Plot effective sample size (ArviZ)
- ``get_posterior_summary()``: Get posterior summary statistics
- ``get_diagnostics()``: Get convergence diagnostics (R-hat, ESS)

Pipeline Builder
----------------

.. autoclass:: rheojax.pipeline.PipelineBuilder
   :members:
   :undoc-members:
   :show-inheritance:

**Description**: Programmatic pipeline construction for complex custom workflows.

**Example - Basic Builder**:

.. code-block:: python

   from rheojax.pipeline import PipelineBuilder

   # Build custom pipeline
   builder = PipelineBuilder()

   builder.add_load_step('relaxation.csv', x_col='time', y_col='G_t')
   builder.add_fit_step('maxwell', test_mode='relaxation')
   builder.add_plot_step(show=False)
   builder.add_save_step('result.hdf5')

   # build() validates the step order, executes the steps and returns the Pipeline
   pipeline = builder.build()
   print(pipeline.get_fitted_parameters())

**Key Methods**:

- ``add_load_step(file_path, format='auto', **kwargs)``: Add data loading step
- ``add_transform_step(transform_name, **kwargs)``: Add transform step
- ``add_fit_step(model_name, method='auto', **kwargs)``: Add model fitting step
- ``add_bayesian_step(num_warmup, num_samples, num_chains, seed)``: Add NUTS step
- ``add_predict_step(store_as=None)``: Add prediction step
- ``add_plot_step(show=False, style='default')``: Add visualization step
- ``add_save_step(file_path, format='hdf5')``: Add data save step
- ``add_export_step(output_path, format='auto')``: Add analysis export step
- ``build()``: Validate, execute and return the ``Pipeline``

Batch Processing
----------------

.. autoclass:: rheojax.pipeline.BatchPipeline
   :members:
   :undoc-members:
   :show-inheritance:

**Description**: Replay one workflow on multiple datasets.

The template is an ordinary ``Pipeline`` that has already run on one file. Its
transform, fit, Bayesian and export steps are replayed on every file; ``plot``
and ``save`` steps are not.

**Example - Basic Batch**:

.. code-block:: python

   from rheojax.pipeline import Pipeline, BatchPipeline

   # Define the template on one representative file
   template = (Pipeline()
       .load('data/sample1.csv', x_col='time', y_col='G_t')
       .fit('maxwell', test_mode='relaxation'))

   # Create batch processor
   batch = BatchPipeline(template)

   # Process directory (extra keywords go to the reader)
   batch.process_directory('data/', pattern='*.csv',
                           x_col='time', y_col='G_t')

   # Get all results: list of (path, RheoData, metrics)
   all_results = batch.get_results()

   # Export summary
   batch.export_summary('batch_summary.xlsx')

**Example - Specific Files**:

.. code-block:: python

   files = ['data/sample1.csv', 'data/sample2.csv']
   batch = BatchPipeline(template)
   batch.process_files(files, x_col='time', y_col='G_t')

   for path, error in batch.get_errors():
       print(f"{path} failed: {error}")

**Key Methods**:

- ``process_directory(directory, pattern='*.csv', recursive=False)``: Process
  all matching files
- ``process_files(file_paths, parallel=False, n_workers=None)``: Process
  specific files. ``parallel=True`` uses threads and is not recommended for
  fitting workflows (JAX compilation races)
- ``get_results()``: Results from all successful files
- ``get_summary_dataframe()``: Summary table as a DataFrame
- ``export_summary(output_path, format='excel')``: Export summary table
- ``get_errors()``: List of ``(path, exception)`` for failed files

Error Handling
--------------

Pipeline Error Management
~~~~~~~~~~~~~~~~~~~~~~~~~

Pipeline steps raise on failure; catch the exception:

.. code-block:: python

   try:
       pipeline = Pipeline().load('data.txt').fit('maxwell')
   except (ValueError, RuntimeError) as e:
       print(f"Fit failed: {e}")

Debug Mode
~~~~~~~~~~

Enable debugging output:

.. code-block:: python

   from rheojax.logging import configure_logging

   configure_logging(level='DEBUG')

   pipeline = Pipeline().load('data.txt').fit('maxwell')

   # Inspect the executed steps
   print(pipeline.get_history())

Best Practices
--------------

Method Chaining Style
~~~~~~~~~~~~~~~~~~~~~

**Recommended** (readable, clean):

.. code-block:: python

   pipeline = (Pipeline()
       .load('data.txt')
       .fit('maxwell')
       .plot(show=True))

**Acceptable** (for debugging):

.. code-block:: python

   pipeline = Pipeline()
   pipeline.load('data.txt')
   pipeline.fit('maxwell')
   pipeline.plot(show=True)

Error Recovery
~~~~~~~~~~~~~~

.. code-block:: python

   # Try multiple models until one succeeds
   models = ['maxwell', 'zener', 'fractional_maxwell_gel']

   for model_name in models:
       try:
           pipeline = Pipeline().load('data.txt').fit(model_name)
           print(f"Success with {model_name}")
           break
       except Exception as e:
           print(f"{model_name} failed: {e}")

See Also
--------

- :doc:`/user_guide/04_practical_guides/pipeline_api` - Comprehensive pipeline tutorial
- :doc:`/user_guide/04_practical_guides/modular_api` - Low-level API for custom control
- :doc:`/api/models` - Model API reference
- :doc:`/api/transforms` - Transform API reference
- :class:`rheojax.core.base.BaseModel` - Base model class
- :class:`rheojax.core.base.BaseTransform` - Base transform class
