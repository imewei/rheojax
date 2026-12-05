Pipeline API Tutorial
=====================

The Pipeline API is a fluent, high-level interface for rheological analysis
workflows: every step returns the pipeline itself, so loading, transforming,
fitting, plotting and saving chain into one expression. Results are read back
through accessor methods.

**When to use the Pipeline API vs the Modular API**:

- **Pipeline API**: standard workflows, rapid prototyping, batch processing,
  teaching.
- **Modular API** (:doc:`modular_api`): custom objectives, fine-grained control
  of parameters and optimizers.

Example Data
------------

Every example below runs as written. This block writes the small synthetic
files they read, into the current working directory (existing files with the
same names are overwritten). Replace the file names with your own data. The
oscillation files carry the headers ``Angular Frequency``, ``Storage Modulus``
and ``Loss Modulus``, which the reader recognizes automatically; for other
headers pass ``x_col``/``y_col`` to ``load`` (see
:ref:`pipeline-loading`).

.. code-block:: python

   import os
   import numpy as np

   def write_oscillation(path, omega, G_star):
       rows = "\n".join(f"{w:.8g},{g.real:.8g},{g.imag:.8g}"
                        for w, g in zip(omega, G_star))
       with open(path, "w") as f:
           f.write("Angular Frequency,Storage Modulus,Loss Modulus\n" + rows)

   def maxwell(omega, G0=1e5, tau=1.0):
       return G0 * 1j * omega * tau / (1 + 1j * omega * tau)

   omega = np.logspace(-2, 2, 40)                       # rad/s
   rng = np.random.default_rng(0)
   G_star = maxwell(omega)
   noisy = (G_star.real * (1 + 0.02 * rng.standard_normal(omega.size))
            + 1j * G_star.imag * (1 + 0.02 * rng.standard_normal(omega.size)))
   write_oscillation("data.txt", omega, noisy)           # Maxwell, G0 = 1e5 Pa

   # A relaxation (time-domain) file
   t = np.logspace(-2, 2, 60)
   with open("time_series.txt", "w") as f:
       f.write("Time,Relaxation Modulus\n" + "\n".join(
           f"{x:.8g},{1e5 * np.exp(-x):.8g}" for x in t))

   # Three temperatures: frequency sweeps shifted along omega by WLF a_T
   # (C1 = 17.44, C2 = 51.6 K, reference 323.15 K)
   T_ref = 323.15
   for T_K, name in [(313.15, "data_40C.txt"), (323.15, "data_50C.txt"),
                     (333.15, "data_60C.txt")]:
       a_T = 10 ** (-17.44 * (T_K - T_ref) / (51.6 + (T_K - T_ref)))
       write_oscillation(name, omega, maxwell(omega * a_T))

   # A directory of samples that differ in modulus
   os.makedirs("samples", exist_ok=True)
   for i, G0 in enumerate([1e5, 2e5, 4e5]):
       write_oscillation(f"samples/sample{i}.txt", omega, maxwell(omega, G0=G0))

Quick Start
-----------

.. code-block:: python

   from rheojax.pipeline import Pipeline

   pipeline = (Pipeline()
       .load("data.txt")              # oscillation data, G* complex
       .fit("maxwell")                # NLSQ fit
       .plot(show=False)              # figure is kept; show=True opens a window
       .save("results.hdf5"))         # HDF5 with data and fit

   print(pipeline.get_fitted_parameters())   # {'G0': ..., 'eta': ...}

Results are not returned by the chain; read them from the pipeline:

========================== ====================================================
Method                     Returns
========================== ====================================================
``get_result()``           the current ``RheoData`` (loaded or transformed data)
``get_fitted_parameters()`` ``dict`` of fitted parameter values
``get_fit_result()``       the ``FitResult`` of the last fit
``get_last_model()``       the last fitted model instance
``get_all_models()``       every fitted model, in order
``predict(X=None)``        model prediction as ``RheoData`` (default: data grid)
``get_history()``          executed steps as ``(step, detail)`` tuples
========================== ====================================================

Calling an accessor too early raises ``ValueError`` (``No data loaded`` before
``load``, ``No model fitted`` before ``fit``).

.. code-block:: python

   fit = pipeline.get_fit_result()
   model = pipeline.get_last_model()

   prediction = pipeline.predict(X=np.logspace(-3, 3, 50))   # complex G*
   print(prediction.y[:2])
   print([step for step, *_ in pipeline.get_history()])   # ['load', 'fit', 'plot', 'save']

.. _pipeline-loading:

Loading Data
------------

``load(file_path, format="auto", *, test_mode=None, initial_test_mode=None,
**kwargs)`` reads a file through the matching reader. Extra keyword arguments
go to the reader.

.. code-block:: python

   from rheojax.core import RheoData
   from rheojax.pipeline import Pipeline

   # Auto-detected format and columns
   p = Pipeline().load("data.txt")

   # Name the columns when the headers are not recognized
   with open("custom.csv", "w") as f:
       f.write("freq,modulus\n" + "\n".join(
           f"{w:.8g},{abs(g):.8g}" for w, g in zip(omega, maxwell(omega))))
   p = Pipeline().load("custom.csv", format="csv", x_col="freq", y_col="modulus")

   # Start from an existing RheoData instead of a file
   data = Pipeline().load("data.txt").get_result()
   p = Pipeline(data=data)

   # Reload data written by an earlier save
   p = Pipeline().load("results.hdf5", format="hdf5")

``RheoData`` objects and lists of files are not accepted by ``load``; use
``Pipeline(data=...)`` for in-memory data and ``BatchPipeline`` or
``MastercurvePipeline`` for several files. Frequency data are angular
frequency in rad/s; convert Hz first.

Transforms
----------

``transform(name_or_instance, **kwargs)`` applies a registered transform to the
current data and keeps the result as the new current data.

.. code-block:: python

   from rheojax.core.registry import TransformRegistry
   from rheojax.pipeline import Pipeline
   from rheojax.transforms import FFTAnalysis

   print(TransformRegistry.list_transforms())
   # ['cox_merz', 'fft_analysis', 'lve_envelope', 'mastercurve',
   #  'mutation_number', 'owchirp', 'prony_conversion', 'smooth_derivative',
   #  'spectrum_inversion', 'spp_decomposer', 'srfs']

   # Savitzky-Golay derivative estimate of a time series
   p = (Pipeline()
        .load("time_series.txt")
        .transform("smooth_derivative", method="savgol", window_length=11))

   # Spectrum of the time series
   p = Pipeline().load("time_series.txt").transform("fft_analysis", window="hann")

   # A configured instance works as well
   p = Pipeline().load("time_series.txt").transform(FFTAnalysis(window="hann"))
   print(p.get_result().domain)

An unknown name raises ``KeyError``; list the valid names with
``TransformRegistry.list_transforms()``. Time-temperature superposition has its
own workflow (``MastercurvePipeline`` below). See
:doc:`/user_guide/03_advanced_topics/transforms_complete` for the transforms.

Fitting Models
--------------

``fit(model, method="auto", **fit_kwargs)`` takes a registered model name or a
model instance. One call fits one model; to compare several use
``compare_models`` or ``ModelComparisonPipeline``.

.. code-block:: python

   from rheojax.models import Maxwell
   from rheojax.pipeline import Pipeline

   # By registry name
   p = Pipeline().load("data.txt").fit("maxwell")
   p = Pipeline().load("data.txt").fit("zener")
   p = Pipeline().load("data.txt").fit("springpot")

   # By instance: set bounds first, then fit (parameters are G0 and eta)
   model = Maxwell()
   model.parameters.set_bounds("G0", (1e3, 1e8))
   model.parameters.set_bounds("eta", (1e1, 1e8))
   p = Pipeline().load("data.txt").fit(model)
   print(p.get_fitted_parameters())

   # Fit several models, keep the best by information criterion
   p = Pipeline().load("data.txt")
   p.compare_models(["maxwell", "zener", "springpot"], criterion="aic")
   print(p.get_history()[-1])        # ('compare_models', 'maxwell', 'aic'): the winner

Parameter names are those of the model (``Maxwell``: ``G0``, ``eta``;
``Zener``: ``Ge``, ``Gm``, ``eta``; ``FractionalMaxwellGel``: ``c_alpha``,
``alpha``, ``eta``). The pipeline forwards the protocol it detected to the
model; override it with ``load(..., test_mode="oscillation")`` when the data
are ambiguous. For Bayesian inference use ``Pipeline.fit_bayesian`` or
``BayesianPipeline`` (NLSQ followed by NUTS).

Visualization
-------------

.. code-block:: python

   p = Pipeline().load("data.txt").fit("maxwell")

   p.plot(show=False)                                  # data
   p.plot(show=False, include_prediction=True)         # data and model
   p.plot(show=False, style="publication")             # style preset
   p.plot_fit(show=False)                              # fit, residuals, band
   p.save_figure("fit_result.png", dpi=300)            # last figure to a file

``plot`` accepts ``show`` and ``style``; further keyword arguments are passed
to the plotting backend, so options such as ``save=`` or ``plot_type=`` are
not part of ``plot``. Use ``save_figure`` to write a file.

Saving and Exporting
--------------------

.. code-block:: python

   p = Pipeline().load("data.txt").fit("maxwell")

   p.save("results.hdf5")                    # HDF5 (default)
   p.save("results.xlsx", format="excel")    # Excel
   p.export("analysis.xlsx")                 # data, parameters, figures, ...
   p.export("analysis.json")                 # also csv and hdf5

``save`` supports ``hdf5`` and ``excel``; other formats (for example ``npz``)
raise ``ValueError``.

Specialized Workflows
---------------------

ModelComparisonPipeline
~~~~~~~~~~~~~~~~~~~~~~~

``run(data)`` fits every listed model to a ``RheoData`` object (not a file) and
collects one result per model.

.. code-block:: python

   from rheojax.pipeline import ModelComparisonPipeline, Pipeline

   data = Pipeline().load("data.txt").get_result()

   comparison = ModelComparisonPipeline(["maxwell", "zener", "springpot"])
   comparison.run(data)

   table = comparison.get_comparison_table()
   for name, row in table.items():
       print(f"{name:<10} R2={row['r_squared']:.4f}  RMSE={row['rmse']:.3g}  "
             f"AIC={row['aic']:.1f}  params={int(row['n_params'])}")

   print(comparison.get_best_model(metric="rmse"))                    # lowest error
   print(comparison.get_best_model(metric="aic"))                     # lowest AIC
   print(comparison.get_best_model(metric="r_squared", minimize=False))

   best = comparison.get_model_result(comparison.get_best_model(metric="aic"))
   print(sorted(best))   # ['aic', 'bic', 'model', 'n_params', 'parameters', ...]

``metric`` is any numeric key of the table: ``rmse``, ``rel_rmse``,
``r_squared``, ``aic`` or ``bic``. The criteria depend on the
metric: here the RMSE favors the Zener model by a hair while the AIC prefers
the Maxwell model, because it penalizes the extra parameter. RMSE, AIC and BIC
are taken from the NLSQ fit result when it provides them, so they are computed
on the optimizer's normalized (weighted) residuals and are not in Pa (the RMSE
above is about 0.02 for 2 % noise). Only when no fit result is available are
they recomputed from the unweighted residual sum of squares. Compare these
numbers between models of the same dataset only, and treat the AIC as a
model-selection statistic only to the extent that the fit's weighting
corresponds to the error model of your data.

MastercurvePipeline
~~~~~~~~~~~~~~~~~~~

``run(files, temperatures)`` loads one frequency sweep per temperature (in
kelvin) and builds a time-temperature superposition master curve at
``reference_temp``. This workflow uses the built-in WLF coefficients
:math:`C_1=17.44` and :math:`C_2=51.6\,\mathrm{K}`; use the
:doc:`Mastercurve transform <../../transforms/mastercurve>` for material
specific coefficients or another shift law.

.. code-block:: python

   from rheojax.pipeline import MastercurvePipeline

   files = ["data_40C.txt", "data_50C.txt", "data_60C.txt"]
   temperatures = [313.15, 323.15, 333.15]          # K

   mc = MastercurvePipeline(reference_temp=323.15)
   mc.run(files, temperatures)

   master = mc.get_result()                         # merged RheoData
   shifts = mc.get_shift_factors()                  # {temperature: a_T}
   print({T: float(a) for T, a in shifts.items()})

   mc.fit("maxwell")
   print(mc.get_fitted_parameters())

Wide temperature spacing needs wide frequency windows: the sweeps must overlap
after shifting for the shift factors to be determined.

CreepToRelaxationPipeline
~~~~~~~~~~~~~~~~~~~~~~~~~

``run(creep_data, method="approximate")`` converts compliance :math:`J(t)` to
a modulus using :math:`G(t)\approx 1/J(t)`. This is an elementary
approximation, exact only when the response is purely elastic; for a viscoelastic
material it is not the relaxation modulus. For a Maxwell element,
:math:`J(t)=(1+t/\tau)/G_0` gives :math:`1/J=G_0/(1+t/\tau)`, whereas the true
:math:`G(t)=G_0e^{-t/\tau}`. ``method="exact"`` is not implemented: it warns
and returns the same approximate result. For quantitative creep-to-relaxation
conversion use the Prony or spectrum transforms.

.. code-block:: python

   import warnings
   import numpy as np
   from rheojax.core import RheoData
   from rheojax.pipeline import CreepToRelaxationPipeline

   t = np.logspace(-2, 2, 60)
   creep = RheoData(x=t, y=(1 + t) / 1e5, x_units="s", y_units="1/Pa",
                    domain="time", metadata={"test_mode": "creep"})

   converter = CreepToRelaxationPipeline()
   converter.run(creep, method="approximate")
   relaxation = converter.get_result()
   print(relaxation.y_units)                      # 'Pa'

   with warnings.catch_warnings(record=True) as caught:
       warnings.simplefilter("always")
       CreepToRelaxationPipeline().run(creep, method="exact")
   print(caught[0].message)                       # not fully implemented

FrequencyToTimePipeline
~~~~~~~~~~~~~~~~~~~~~~~

``run(frequency_data, time_range=None, n_points=100)`` evaluates

.. math::

   G(t)-G_e=\frac{2}{\pi}\int_0^\infty \frac{G''(\omega)}{\omega}
   \cos(\omega t)\,d\omega

by the trapezoid rule in :math:`\ln\omega` over the measured window. It needs
the loss modulus (complex :math:`G^*` or an ``(N, 2)`` array), positive
frequencies, and returns :math:`G(t)-G_e`: the equilibrium modulus of a solid
cannot be recovered from :math:`G''`, and the contributions outside the
measured window are neglected, so choose ``time_range`` well inside
:math:`[1/\omega_{max},\,1/\omega_{min}]`. The sampling of :math:`\omega` must
resolve :math:`\cos(\omega t)`; a dense logarithmic grid is needed.

.. code-block:: python

   from rheojax.core import RheoData
   from rheojax.pipeline import FrequencyToTimePipeline

   w = np.logspace(-4, 4, 2000)
   freq_data = RheoData(x=w, y=maxwell(w), x_units="rad/s", y_units="Pa",
                        domain="frequency")

   f2t = FrequencyToTimePipeline()
   f2t.run(freq_data, time_range=(1e-2, 5.0), n_points=12)
   relax = f2t.get_result()
   print(np.max(np.abs(relax.y - 1e5 * np.exp(-relax.x))) / 1e5)   # < 1e-3

PipelineBuilder
---------------

``PipelineBuilder`` assembles a list of steps and ``build()`` returns a
``Pipeline`` that has **already executed** them in order. The first step must
be a load step; ``build`` raises ``ValueError`` otherwise.

.. code-block:: python

   from rheojax.pipeline import PipelineBuilder

   builder = (PipelineBuilder()
       .add_load_step("data.txt")
       .add_fit_step("maxwell")
       .add_plot_step(show=False)
       .add_save_step("built.hdf5"))

   print([name for name, _ in builder.get_steps()])   # ['load', 'fit', 'plot', 'save']

   pipeline = builder.build()
   print(pipeline.get_fitted_parameters())

Other steps: ``add_transform_step``, ``add_predict_step``,
``add_export_step`` and ``add_bayesian_step``. The builder has no conditional
or looping steps; use ordinary Python control flow:

.. code-block:: python

   fits = {}
   for name in ["maxwell", "zener", "springpot"]:
       p = Pipeline().load("data.txt").fit(name)
       fits[name] = p.get_fit_result()

Batch Processing
----------------

``BatchPipeline(template)`` replays a template pipeline on every file. The
template must itself be complete (a ``load`` followed by the steps to
repeat); each file replaces its data. Each result is a tuple
``(path, RheoData, metrics)``.

.. code-block:: python

   from rheojax.pipeline import BatchPipeline, Pipeline

   template = Pipeline().load("data.txt").fit("maxwell")

   batch = BatchPipeline(template)
   batch.process_directory("samples", pattern="*.txt")
   # or: batch.process_files(["samples/sample0.txt", "samples/sample1.txt"])

   for path, data, metrics in batch.get_results():
       print(path.name, metrics["model"], metrics["parameters"],
             f"R2={metrics['r_squared']:.4f}")

   print(batch.get_statistics())                   # counts, mean/std R2 and RMSE
   summary = batch.get_summary_dataframe()         # one row per file
   print(list(summary.columns))
   batch.export_summary("batch_summary.xlsx")

   print(batch.get_errors())                       # [] or (path, exception) pairs

A file that fails is recorded in ``get_errors()`` and does not stop the batch.
By default files are processed sequentially; ``parallel=True`` in
``process_files`` runs them in threads, which is only safe for pipelines
without JAX-compiled steps.

Error Handling
--------------

Pipelines raise at the failing step, so a ``try`` block around the chain is
the error handler:

.. code-block:: python

   from rheojax.pipeline import Pipeline

   for call in (
       lambda: Pipeline().fit("maxwell"),                         # no data yet
       lambda: Pipeline().load("data.txt").fit("not_a_model"),
       lambda: Pipeline().load("data.txt").transform("not_a_transform"),
       lambda: Pipeline().load("data.txt").get_fitted_parameters(),
   ):
       try:
           call()
       except (ValueError, KeyError) as exc:
           print(type(exc).__name__, str(exc).splitlines()[0])

   # Try several models; keep the first that fits and describes the data
   for name in ["maxwell", "zener", "springpot"]:
       try:
           pipeline = Pipeline().load("data.txt").fit(name)
       except Exception as exc:
           print(f"{name} failed: {exc}")
           continue
       print("fitted", name, pipeline.get_fitted_parameters())
       break

``get_history()`` lists the executed steps, which helps to locate a failure in
a long chain. ``clone()`` copies a pipeline and ``reset()`` clears it.

Best Practices
--------------

- Chain on one expression for standard workflows; keep the pipeline object
  when you need several results from it.
- Check the fitted parameters and plot the prediction: a high :math:`R^2` on
  data dominated by one component does not show that the model describes the
  loss modulus.
- Provide physical bounds on a model instance before ``fit``.
- Fix seeds wherever a step is random (Bayesian steps, bootstrap resampling).
- Frequency in rad/s, temperature in K, moduli in Pa.

Next Steps
----------

- :doc:`/user_guide/04_practical_guides/modular_api` - model and transform
  objects used directly
- :doc:`/user_guide/02_model_usage/model_selection` - choose the right model
- :doc:`/user_guide/03_advanced_topics/transforms_complete` - data transforms
- ``examples/basic/`` - example notebooks
