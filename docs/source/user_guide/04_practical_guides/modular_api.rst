Modular API Tutorial
====================

The Modular API provides direct access to models and transforms for maximum flexibility and control. Use this API when you need fine-grained parameter manipulation, custom optimization workflows, or complex analysis pipelines.

When to Use the Modular API
---------------------------

**Use the Modular API for:**

- Custom parameter initialization and bounds
- Non-standard optimization algorithms
- Complex parameter constraints
- Direct manipulation of model equations
- Integration with external libraries
- Research and algorithm development
- Teaching model fundamentals

**Use the Pipeline API for:**

- Standard workflows and rapid prototyping
- Batch processing
- Quick exploratory analysis
- Production code with error handling

The Modular API gives you complete control at the cost of more verbose code.

Example Data and Helpers
------------------------

The examples below share one synthetic dataset: the complex modulus
:math:`G^*=G'+iG''` of a single Maxwell element,
:math:`G^*(\omega)=G_0\,i\omega\tau/(1+i\omega\tau)` with
:math:`\tau=\eta/G_0`, sampled in rad/s. Replace ``X`` and ``y`` with your own
angular frequency (rad/s; convert Hz first) and complex modulus (Pa).

.. code-block:: python

   import numpy as np
   from rheojax.core import RheoData

   # Synthetic one-mode Maxwell spectrum
   X = np.logspace(-2, 2, 40)                     # angular frequency, rad/s
   G0_true, eta_true = 1e5, 1e5                   # Pa, Pa·s (tau = 1 s)
   tau = eta_true / G0_true                       # s
   G_exact = G0_true * 1j * X * tau / (1 + 1j * X * tau)

   # 2 % relative noise on G' and G'' separately (fixed seed, finite intervals)
   rng_data = np.random.default_rng(0)
   y = (G_exact.real * (1 + 0.02 * rng_data.standard_normal(X.size))
        + 1j * G_exact.imag * (1 + 0.02 * rng_data.standard_normal(X.size)))   # G*, Pa

   # Synthetic time series for the transform examples
   t = np.arange(1000) / 100                      # s
   data = RheoData(
       x=t, y=np.sin(2 * np.pi * 2 * t) + 0.1 * np.sin(2 * np.pi * 5 * t),
       x_units="s", y_units="Pa", domain="time",
   )
   time_data = data

   def as_complex(prediction):
       """Return G* as a complex vector for either prediction layout."""
       p = np.asarray(prediction)
       return p[:, 0] + 1j * p[:, 1] if p.ndim == 2 else p

   def r_squared(y_true, y_pred):
       """Coefficient of determination for real or complex data."""
       residual = np.sum(np.abs(y_true - y_pred) ** 2)
       total = np.sum(np.abs(y_true - np.mean(y_true)) ** 2)
       return 1.0 - residual / total

.. note::

   Pass ``test_mode='oscillation'`` when fitting raw arrays. Without it the
   protocol is inferred from the arrays, and real-valued data are not
   interpreted as an oscillatory modulus. After a fit the model remembers
   its protocol, so ``predict(X)`` and ``score(X, y)`` reuse it. Some
   models return ``G'`` and ``G''`` as two columns; ``as_complex`` and
   ``r_squared`` above handle both layouts, whereas ``model.score`` expects a
   prediction layout that matches ``y``.

.. warning::

   The default least-squares objective divides the storage and loss residuals
   by the magnitude of their own data point. It is well posed when each
   modulus carries a relative error, as in the data above. If a component
   (typically ``G'`` at low frequency) is dominated by additive noise near
   zero, those points receive very large weight, and the fit can converge to a
   trivial solution at the parameter bounds. Check the fitted parameters and
   plot the prediction. For additive or instrument-floor noise, minimize
   **signed** residuals scaled by an independent uncertainty estimate, as in
   :ref:`modular-api-weighted-fit`. Do not replace the weighting by log
   residuals: ``log10|component|`` is blind to the sign of a component, so a
   sign flip in ``G''`` leaves the residual unchanged.

Core Components
---------------

ModelRegistry
~~~~~~~~~~~~~

The ModelRegistry provides centralized model management:

.. code-block:: python

   from rheojax.core.registry import ModelRegistry

   # List all available models
   available_models = ModelRegistry.list_models()
   print(f"Available models: {len(available_models)}")

   # Get model information
   info = ModelRegistry.get_info('maxwell')
   print(f"Description: {info.doc.splitlines()[0]}")
   print(f"Protocols: {[p.value for p in info.protocols]}")

   # Create model instance
   model = ModelRegistry.create('maxwell')
   print(f"Parameters: {list(model.parameters.keys())}")   # ['G0', 'eta']

   # Alternative: direct import
   from rheojax.models import Maxwell
   model = Maxwell()

TransformRegistry
~~~~~~~~~~~~~~~~~

Similarly for transforms:

.. code-block:: python

   from rheojax.core.registry import TransformRegistry

   # List transforms
   transforms = TransformRegistry.list_transforms()

   # Create transform
   fft = TransformRegistry.create('fft_analysis')

   # Alternative: direct import
   from rheojax.transforms import FFTAnalysis
   fft = FFTAnalysis()

Working with Models
-------------------

Direct Model Instantiation
~~~~~~~~~~~~~~~~~~~~~~~~~~

Create and configure models directly:

.. code-block:: python

   from rheojax.models import Maxwell

   # Create model instance
   maxwell = Maxwell()

   # Inspect default parameters
   print(list(maxwell.parameters.keys()))
   # Output: ['G0', 'eta']

   # Get parameter details
   G0_param = maxwell.parameters.get('G0')
   print(f"Name: {G0_param.name}")
   print(f"Units: {G0_param.units}")
   print(f"Bounds: {G0_param.bounds}")
   print(f"Value: {G0_param.value}")

Setting Initial Parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~

Control parameter initialization:

.. code-block:: python

   from rheojax.models import Maxwell

   maxwell = Maxwell()

   # Set individual parameters
   maxwell.parameters.set_value('G0', 1e5)       # Pa
   maxwell.parameters.set_value('eta', 1e5)      # Pa·s

   # Set multiple parameters
   maxwell.parameters.set_values({
       'G0': 1e5,
       'eta': 1e5
   })

   # Get parameter values
   G0 = maxwell.parameters.get_value('G0')
   eta = maxwell.parameters.get_value('eta')

   # Get all parameters as dict (name -> value, bounds, units, ...)
   params_dict = maxwell.parameters.to_dict()
   print(params_dict)

Setting Parameter Bounds
~~~~~~~~~~~~~~~~~~~~~~~~

Control optimization search space. ``set_bounds`` takes the parameter name and a
``(lower, upper)`` tuple:

.. code-block:: python

   from rheojax.models import FractionalMaxwellGel

   model = FractionalMaxwellGel()
   print(list(model.parameters.keys()))   # ['c_alpha', 'alpha', 'eta']

   # Set bounds for each parameter
   model.parameters.set_bounds('c_alpha', (1e3, 1e7))
   model.parameters.set_bounds('eta', (1e2, 1e6))
   model.parameters.set_bounds('alpha', (0.1, 0.9))

   # Alternative: assign the bounds of a single parameter object
   model.parameters.get('c_alpha').bounds = (1e3, 1e7)

   # Read the bounds
   print(f"Alpha bounds: {model.parameters.get('alpha').bounds}")
   print(model.parameters.get_bounds())    # list in parameter order

Parameter Constraints
~~~~~~~~~~~~~~~~~~~~~

Constraints are ``ParameterConstraint`` objects attached to a parameter. A
relative constraint compares a parameter with another one and needs a
``context`` of current values when it is checked:

.. code-block:: python

   from rheojax.core.parameters import ParameterConstraint, ParameterSet

   params = ParameterSet()

   params.add(
       'G_1', value=1e5, bounds=(1e3, 1e7), units='Pa',
       constraints=[ParameterConstraint(type='positive')],
   )

   # Relative constraint: G_2 < G_1
   params.add(
       'G_2', value=1e4, bounds=(1e2, 1e6), units='Pa',
       constraints=[
           ParameterConstraint(type='positive'),
           ParameterConstraint(
               type='relative', relation='less_than', other_param='G_1'
           ),
       ],
   )

   # Validate every parameter against the current values
   values = {name: params.get_value(name) for name in params.keys()}
   violations = [
       name for name, value in values.items()
       if not params.get(name).validate(value, context=values)
   ]
   print(f"Constraint violations: {violations}")

Fitting Models
--------------

Basic Fitting
~~~~~~~~~~~~~

Fit model to data:

.. code-block:: python

   from rheojax.models import Maxwell
   from rheojax.io import auto_load
   import numpy as np

   # Load data (replace with your own file)
   # data = auto_load('oscillation_data.txt')
   # X = data.x   # Angular frequency; convert Hz inputs to rad/s before fitting
   # y = data.y   # Complex modulus G* = G' + iG'' in Pa

   # Create and fit model
   maxwell = Maxwell()
   maxwell.fit(X, y, test_mode='oscillation')

   # Access fitted parameters
   G0 = maxwell.parameters.get_value('G0')
   eta = maxwell.parameters.get_value('eta')
   print(f"G0 = {G0:.2e} Pa")
   print(f"eta = {eta:.2e} Pa·s")

   # Make predictions (complex G*)
   y_pred = maxwell.predict(X)

   # Calculate fit quality
   r2 = maxwell.score(X, y)
   print(f"R^2 = {r2:.4f}")

Custom Initial Guesses
~~~~~~~~~~~~~~~~~~~~~~

Provide data-driven initialization:

.. code-block:: python

   from rheojax.models import FractionalMaxwellGel
   import numpy as np

   # Derive each start from a quantity with the right units
   alpha0 = 0.5                                   # mid-range fractional order
   omega_ref = X.max()                            # reference frequency, rad/s
   c_alpha0 = np.abs(y[-1]) / omega_ref**alpha0   # |G*| = c_alpha*omega^alpha, Pa·s^alpha
   eta0 = np.median(y.imag[:5] / X[:5])           # low-frequency G''/omega, Pa·s

   model = FractionalMaxwellGel()

   # Set initial guess
   model.parameters.set_values({
       'c_alpha': c_alpha0,
       'alpha': alpha0,
       'eta': eta0,
   })

   # Set bounds: these constrain the fit; the initial values do not
   model.parameters.set_bounds('c_alpha', (c_alpha0 * 1e-2, c_alpha0 * 1e2))
   model.parameters.set_bounds('alpha', (0.1, 0.9))
   model.parameters.set_bounds('eta', (eta0 * 1e-2, eta0 * 1e2))

   # Fit with custom initialization (a model's fit may apply its own
   # initialization instead of these values; the bounds always apply)
   model.fit(X, y, test_mode='oscillation')

Multi-Start Optimization
~~~~~~~~~~~~~~~~~~~~~~~~

Try multiple initial guesses to avoid local minima:

.. code-block:: python

   from rheojax.models import Zener
   import numpy as np

   rng = np.random.default_rng(0)       # explicit seed for reproducibility
   n_starts = 5
   best_score = -np.inf
   best_model = None

   for i in range(n_starts):
       model = Zener()

       # Log-uniform random initialization within the physical range
       model.parameters.set_values({
           'Ge': 10 ** rng.uniform(3, 6),      # Pa
           'Gm': 10 ** rng.uniform(2, 5),      # Pa
           'eta': 10 ** rng.uniform(3, 6),     # Pa·s
       })

       # Fit
       model.fit(X, y, test_mode='oscillation')

       # Check score
       score = model.score(X, y)
       if score > best_score:
           best_score = score
           best_model = model

   print(f"Best R^2 = {best_score:.4f}")
   print(f"Best parameters: {best_model.parameters.to_dict()}")

.. _modular-api-weighted-fit:

Custom Optimization
~~~~~~~~~~~~~~~~~~~

Use custom optimization algorithms. ``nlsq_optimize`` minimizes a **residual
vector** (least squares), so return the residuals, not their sum of squares. A
complex modulus is passed as its real and imaginary parts. The residuals below
are **signed** and divided by an uncertainty ``sigma``, so the cost is a
chi-squared statistic. Here ``sigma`` assumes a 2 % error on the total modulus
plus an instrument floor of :math:`10^{-4}\max|G^*|`, applied to both
components; replace it with your measured uncertainty. This weighting stays
well posed when a component passes through zero, unlike the default
component-relative objective:

.. code-block:: python

   from rheojax.models import Maxwell
   from rheojax.utils.optimization import nlsq_optimize
   import jax.numpy as jnp
   import jax

   maxwell = Maxwell()
   y_jax = jnp.asarray(y)
   sigma = 0.02 * jnp.abs(y_jax) + 1e-4 * jnp.max(jnp.abs(y_jax))   # Pa

   @jax.jit
   def residuals(params_array):
       """Signed, uncertainty-scaled residuals of the Maxwell G*."""
       G0, eta = params_array
       tau = eta / G0
       G_star = G0 * 1j * X * tau / (1 + 1j * X * tau)
       delta = (y_jax - G_star) / sigma
       return jnp.concatenate([delta.real, delta.imag])

   # Optimize; the starting point is the current parameter values
   result = nlsq_optimize(residuals, maxwell.parameters, use_jax=True)

   # Update model with optimized parameters
   maxwell.parameters.set_values({
       'G0': float(result.x[0]),
       'eta': float(result.x[1]),
   })

Working with Transforms
-----------------------

Direct Transform Usage
~~~~~~~~~~~~~~~~~~~~~~

Apply transforms directly to RheoData:

.. code-block:: python

   from rheojax.transforms import FFTAnalysis, SmoothDerivative
   from rheojax.core import RheoData
   from rheojax.io import auto_load

   # Load time-series data (replace with your own file)
   # data = auto_load('time_series.txt')

   # Estimate the first derivative with a Savitzky–Golay filter
   derivative = SmoothDerivative(method='savgol', window_length=11, polyorder=2)
   rate_data = derivative.transform(data)

   # Apply FFT
   fft = FFTAnalysis(window='hann', detrend=True)
   freq_data = fft.transform(rate_data)

   # Access results
   frequency_hz = freq_data.x
   normalized_spectrum = freq_data.y   # peak-normalized magnitude by default

Transform Composition
~~~~~~~~~~~~~~~~~~~~~

Chain transforms manually:

.. code-block:: python

   from rheojax.transforms import SmoothDerivative, FFTAnalysis
   from rheojax.core.base import TransformPipeline

   # Create pipeline
   pipeline = TransformPipeline([
       SmoothDerivative(method='savgol', window_length=11, polyorder=2),
       FFTAnalysis(window='hann', detrend=True)
   ])

   # Apply pipeline
   result = pipeline.transform(data)

   # Alternative: operator overloading
   pipeline = SmoothDerivative(method='savgol', window_length=11, polyorder=2) + \
              FFTAnalysis(window='hann', detrend=True)

   result = pipeline.transform(data)

Inverse Transforms
~~~~~~~~~~~~~~~~~~

The FFT is invertible when the forward result is kept and the forward
transform did not discard information: the samples must be uniformly spaced,
and no window or detrending may be applied (their effect is not undone by the
stored metadata). The inverse takes the spectrum returned by ``transform``;
its metadata carries the complex coefficients, sample count and spacing:

.. code-block:: python

   from rheojax.transforms import FFTAnalysis

   fft = FFTAnalysis(window='none', detrend=False)

   # Forward transform
   freq_data = fft.transform(time_data)

   # Inverse transform
   time_data_reconstructed = fft.inverse_transform(freq_data)

   # Check reconstruction error
   import numpy as np
   error = np.max(np.abs(time_data.y - time_data_reconstructed.y))
   print(f"Reconstruction error: {error:.2e}")

Custom Fitting Workflows
------------------------

Sequential Parameter Estimation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Fit parameters in stages for better convergence. The library has no
"fixed" flag; hold a parameter by narrowing its bounds around a chosen value,
then release the bounds and refit from the stage-1 solution. ``model.fit``
may apply its own initialization, so the stages below call ``nlsq_optimize``
directly: it starts from the current parameter values, which makes the
warm start explicit. The residuals reuse ``y_jax`` and ``sigma`` from the
weighted-fit example above:

.. code-block:: python

   from rheojax.models import FractionalMaxwellModel
   from rheojax.utils.optimization import nlsq_optimize

   model = FractionalMaxwellModel()
   names = list(model.parameters.keys())   # ['c1', 'alpha', 'beta', 'tau']

   def fmm_residuals(params_array):
       # model_function returns the complex modulus (predict may return columns)
       G_star = model.model_function(X, params_array, test_mode='oscillation')
       delta = (y_jax - G_star) / sigma
       return jnp.concatenate([delta.real, delta.imag])

   def chi2(params_array):
       return float(jnp.sum(fmm_residuals(params_array) ** 2))

   model.parameters.set_values({'c1': 1e5, 'alpha': 0.5, 'beta': 0.5, 'tau': 1.0})

   # Stage 1: hold alpha near 0.5, fit the remaining parameters
   model.parameters.set_bounds('alpha', (0.49, 0.51))
   stage1 = nlsq_optimize(fmm_residuals, model.parameters, use_jax=True)
   print("Stage 1:", dict(zip(names, np.asarray(stage1.x))), chi2(stage1.x))

   # Stage 2: release alpha and restart from the stage-1 solution
   model.parameters.set_values({n: float(v) for n, v in zip(names, stage1.x)})
   model.parameters.set_bounds('alpha', (0.0, 1.0))
   stage2 = nlsq_optimize(fmm_residuals, model.parameters, use_jax=True)
   print("Stage 2:", dict(zip(names, np.asarray(stage2.x))), chi2(stage2.x))

Fitting with Analytical Gradients
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Leverage JAX automatic differentiation:

.. code-block:: python

   from rheojax.models import Maxwell
   from rheojax.utils.optimization import nlsq_optimize
   import jax
   import jax.numpy as jnp

   maxwell = Maxwell()
   y_jax = jnp.asarray(y)

   def misfit(params_array):
       G0, eta = params_array
       tau = eta / G0
       G_star = G0 * 1j * X * tau / (1 + 1j * X * tau)
       return jnp.sum(jnp.abs(y_jax - G_star) ** 2)

   # Compute gradient automatically
   grad_fn = jax.grad(misfit)

   # Check gradient at a trial point
   p0 = jnp.array([1e5, 1e5])
   gradient = grad_fn(p0)
   print(f"Gradient at p0: {gradient}")

   # nlsq_optimize differentiates a residual vector with JAX
   def residuals(params_array):
       G0, eta = params_array
       tau = eta / G0
       G_star = G0 * 1j * X * tau / (1 + 1j * X * tau)
       delta = (y_jax - G_star) / jnp.max(jnp.abs(y_jax))
       return jnp.concatenate([delta.real, delta.imag])

   result = nlsq_optimize(residuals, maxwell.parameters, use_jax=True)

Cross-Validation
~~~~~~~~~~~~~~~~

Assess model generalization:

.. code-block:: python

   from rheojax.models import Maxwell, Zener
   import numpy as np
   from sklearn.model_selection import KFold

   # K-fold cross-validation
   kf = KFold(n_splits=5, shuffle=True, random_state=42)

   model_classes = [Maxwell, Zener]
   cv_scores = {cls.__name__: [] for cls in model_classes}

   for cls in model_classes:
       for train_idx, test_idx in kf.split(X):
           X_train, X_test = X[train_idx], X[test_idx]
           y_train, y_test = y[train_idx], y[test_idx]

           # Fit a fresh model on the training fold
           model = cls()
           model.fit(X_train, y_train, test_mode='oscillation')

           # Score on the held-out fold
           y_pred = as_complex(model.predict(X_test))
           cv_scores[cls.__name__].append(r_squared(y_test, y_pred))

   # Report cross-validation scores
   print("Cross-Validation R^2 Scores:")
   for model_name, scores in cv_scores.items():
       mean_score = np.mean(scores)
       std_score = np.std(scores)
       print(f"  {model_name}: {mean_score:.4f} +/- {std_score:.4f}")

Model Comparison
~~~~~~~~~~~~~~~~

Systematically compare models. The default fits minimize component-relative
residuals, so the table reports the same quantity (``Rel. RMS``: the root mean
square of the relative residuals of ``G'`` and ``G''``) next to ``R^2`` and the
parameter count. No AIC or BIC column is shown: those criteria require the
maximized likelihood of one stated error model, and the fits here use a
different, heteroscedastic objective. To rank models by an information
criterion, fit and score every model with the same weighted residuals (as in
the weighted-fit example above) and use the resulting chi-squared; to compare
generalization, use the cross-validation example. Training error alone always
favors the model with more parameters:

.. code-block:: python

   from rheojax.models import (Maxwell, Zener, SpringPot,
                               FractionalMaxwellGel, FractionalKelvinVoigt)
   import numpy as np
   import pandas as pd

   # Models to compare
   models = [
       Maxwell(),
       Zener(),
       SpringPot(),
       FractionalMaxwellGel(),
       FractionalKelvinVoigt()
   ]

   # Fit all models and collect metrics
   results = []

   for model in models:
       model_name = type(model).__name__

       # Fit
       model.fit(X, y, test_mode='oscillation')

       # Descriptive metrics (not a likelihood)
       y_pred = as_complex(model.predict(X))
       r2 = r_squared(y, y_pred)
       rel_rms = np.sqrt(np.mean(
           ((y.real - y_pred.real) / np.abs(y.real)) ** 2
           + ((y.imag - y_pred.imag) / np.abs(y.imag)) ** 2))

       results.append({
           'Model': model_name,
           'N_params': len(model.parameters),
           'R^2': r2,
           'Rel. RMS': rel_rms,
       })

   # Create comparison table
   df = pd.DataFrame(results)
   df = df.sort_values('Rel. RMS')

   print("\nModel Comparison (training fit):")
   print(df.to_string(index=False))

Advanced Parameter Management
-----------------------------

Parameter Sensitivity Analysis
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Analyze how sensitive predictions are to parameters:

.. code-block:: python

   from rheojax.models import Maxwell
   import numpy as np
   import matplotlib.pyplot as plt

   maxwell = Maxwell()
   maxwell.fit(X, y, test_mode='oscillation')

   # Baseline parameters
   G0_base = maxwell.parameters.get_value('G0')

   # Vary G0
   G0_range = np.linspace(G0_base * 0.5, G0_base * 1.5, 10)
   predictions = []

   for G0_test in G0_range:
       maxwell.parameters.set_value('G0', G0_test)
       predictions.append(np.abs(as_complex(maxwell.predict(X))))

   # Plot sensitivity
   fig, ax = plt.subplots(figsize=(10, 6))
   for i, G0_test in enumerate(G0_range):
       alpha = 0.3 + 0.7 * (i / len(G0_range))
       ax.loglog(X, predictions[i], alpha=alpha,
                 label=f'G0 = {G0_test:.2e}')

   ax.loglog(X, np.abs(y), 'ko', markersize=8, label='Data')
   ax.set_xlabel('Angular frequency (rad/s)')
   ax.set_ylabel('|G*| (Pa)')
   ax.legend()
   ax.set_title('Sensitivity to G0')
   plt.show()

Confidence Intervals
~~~~~~~~~~~~~~~~~~~~

Estimate parameter uncertainty from the Jacobian-based (Hessian) covariance or
by bootstrap. The Hessian interval is a local, Gaussian approximation that
reuses the fit's covariance when available and otherwise builds one from the
fit's normalisation weights. The default ``noise_model="relative"`` is meant for
relative noise; for additive noise pass ``noise_model="additive"``, which refits
with absolute residuals. It is not a validated coverage statement:

.. code-block:: python

   from rheojax.models import Maxwell
   from rheojax.utils.uncertainty import hessian_ci, bootstrap_ci

   maxwell = Maxwell()
   maxwell.fit(X, y, test_mode='oscillation')

   # 95% confidence intervals
   ci = hessian_ci(maxwell, X, y, alpha=0.05, test_mode='oscillation')

   print("95% Confidence Intervals:")
   for param_name, (lower, upper) in ci.items():
       value = maxwell.parameters.get_value(param_name)
       rel_error = (upper - lower) / (2 * value) * 100
       print(f"  {param_name}: {value:.2e} [{lower:.2e}, {upper:.2e}] "
             f"(+/-{rel_error:.1f}%)")

   # Bootstrap alternative (residual resampling; slower). The residuals are
   # pooled across frequencies, so the interval does not reflect
   # frequency-dependent variance such as the relative noise of this dataset;
   # a standardized-residual, wild or parametric bootstrap preserves a chosen
   # variance model.
   ci_boot = bootstrap_ci(maxwell, X, y, n_bootstrap=50, alpha=0.05,
                          seed=0, test_mode='oscillation')

Parameter Correlation
~~~~~~~~~~~~~~~~~~~~~

Check for parameter correlation:

.. code-block:: python

   from rheojax.models import Zener
   import numpy as np
   import pandas as pd

   zener = Zener()
   zener.fit(X, y, test_mode='oscillation')

   # Bootstrap to estimate correlation
   rng = np.random.default_rng(0)
   n_bootstrap = 30
   names = list(zener.parameters.keys())
   param_samples = {name: [] for name in names}

   for i in range(n_bootstrap):
       # Resample data
       indices = rng.choice(len(X), size=len(X), replace=True)
       X_boot = X[indices]
       y_boot = y[indices]

       # Fit
       model_boot = Zener()
       model_boot.fit(X_boot, y_boot, test_mode='oscillation')

       # Store parameters
       for name in names:
           param_samples[name].append(model_boot.parameters.get_value(name))

   # Calculate correlation matrix
   samples = pd.DataFrame(param_samples)
   corr = samples.corr()

   print("Parameter Correlation Matrix:")
   print(corr)

   # Strong correlation (|r| > 0.9) signals a possible trade-off between
   # parameters, not proof that one is redundant

Serialization and Persistence
-----------------------------

Saving Models
~~~~~~~~~~~~~

Save fitted models for later use. Unpickling can execute arbitrary code, even
from a file you created yourself if it was later replaced or modified, so
unpickle only from a location that you control and that no one else can write
to. The examples use fixed file names and overwrite same-named files in the
working directory. The JSON example below is the safer choice; it restores a
point prediction, not the fitted state or optimizer diagnostics:

.. code-block:: python

   from rheojax.models import FractionalMaxwellGel
   import pickle

   # Fit model
   model = FractionalMaxwellGel()
   model.fit(X, y, test_mode='oscillation')

   # Save to file
   with open('fitted_model.pkl', 'wb') as f:
       pickle.dump(model, f)

   # Load model
   with open('fitted_model.pkl', 'rb') as f:
       loaded_model = pickle.load(f)

   # Use loaded model
   y_pred = loaded_model.predict(X)

Model Export/Import
~~~~~~~~~~~~~~~~~~~

Export model parameters as JSON:

.. code-block:: python

   import json
   from rheojax.models import FractionalMaxwellGel
   from rheojax.core.registry import ModelRegistry

   # Fit model
   model = FractionalMaxwellGel()
   model.fit(X, y, test_mode='oscillation')

   # Export parameter values (name -> value)
   model_dict = {
       'model_type': 'fractional_maxwell_gel',
       'parameters': {
           name: float(model.parameters.get_value(name))
           for name in model.parameters.keys()
       },
       'metadata': {
           'test_mode': 'oscillation',
           'r2': r_squared(y, as_complex(model.predict(X))),
           'data_source': 'experiment_01.txt'
       }
   }

   with open('model_params.json', 'w') as f:
       json.dump(model_dict, f, indent=2)

   # Import parameters
   with open('model_params.json', 'r') as f:
       loaded_dict = json.load(f)

   # Reconstruct model from its registry name
   model_reconstructed = ModelRegistry.create(loaded_dict['model_type'])
   model_reconstructed.parameters.set_values(loaded_dict['parameters'])

   # The reconstructed model has no remembered protocol: pass the saved one
   restored = model_reconstructed.predict(
       X, test_mode=loaded_dict['metadata']['test_mode'])
   print(np.allclose(restored, model.predict(X)))   # True

Integration with External Libraries
-----------------------------------

scikit-learn Compatibility
~~~~~~~~~~~~~~~~~~~~~~~~~~

RheoJAX models expose ``fit``, ``predict`` and ``score`` like scikit-learn
estimators, but they do not inherit from ``BaseEstimator``. Wrap one to use
scikit-learn tools; the wrapper below treats the constructor arguments as the
starting values of the fit:

.. code-block:: python

   from rheojax.models import Maxwell
   from sklearn.base import BaseEstimator
   from sklearn.model_selection import GridSearchCV, KFold

   class RheoEstimator(BaseEstimator):
       def __init__(self, G0=1e5, eta=1e5):
           self.G0 = G0
           self.eta = eta

       def fit(self, X, y):
           self.model_ = Maxwell()
           self.model_.parameters.set_values({
               'G0': self.G0,
               'eta': self.eta
           })
           self.model_.fit(X, y, test_mode='oscillation')
           return self

       def predict(self, X):
           return self.model_.predict(X)

       def score(self, X, y):
           return r_squared(y, as_complex(self.model_.predict(X)))

   # Grid search over starting values
   param_grid = {
       'G0': [1e4, 1e5, 1e6],
       'eta': [1e4, 1e5, 1e6]
   }

   cv = KFold(n_splits=3, shuffle=True, random_state=0)
   grid_search = GridSearchCV(RheoEstimator(), param_grid, cv=cv)
   grid_search.fit(X, y)

   print(f"Best parameters: {grid_search.best_params_}")
   print(f"Best score: {grid_search.best_score_:.4f}")

JAX Integration
~~~~~~~~~~~~~~~

Direct use of JAX arrays and operations:

.. code-block:: python

   from rheojax.models import Maxwell
   import jax.numpy as jnp
   import jax

   # Create JAX arrays
   X_jax = jnp.array(X)
   y_jax = jnp.array(y)

   maxwell = Maxwell()
   maxwell.fit(X_jax, y_jax, test_mode='oscillation')  # Works with JAX arrays

   # JIT compile a Maxwell complex-modulus function
   @jax.jit
   def predict_jit(freq, G0, eta):
       tau = eta / G0
       return G0 * 1j * freq * tau / (1 + 1j * freq * tau)

   # Vectorize over parameters
   G0_array = jnp.array([1e4, 1e5, 1e6])
   eta_array = jnp.array([1e4, 1e5, 1e6])

   predictions = jax.vmap(lambda g, e: predict_jit(X_jax, g, e))(
       G0_array, eta_array
   )

Best Practices
--------------

Parameter Initialization
~~~~~~~~~~~~~~~~~~~~~~~~

Always provide reasonable initial guesses:

.. code-block:: python

   import numpy as np
   from rheojax.models import Maxwell

   model = Maxwell()

   # Good: data-driven initialization (the high-frequency plateau of |G*|)
   G_plateau = np.max(np.abs(y))
   model.parameters.set_value('G0', G_plateau)

   # Bad: no initialization (uses arbitrary defaults)
   # model.fit(X, y, test_mode='oscillation')  # May converge slowly

Bounds Setting
~~~~~~~~~~~~~~

Set physical bounds to constrain optimization:

.. code-block:: python

   from rheojax.models import Maxwell

   model = Maxwell()

   # Good: physical bounds
   model.parameters.set_bounds('G0', (1e2, 1e8))
   model.parameters.set_bounds('eta', (1e0, 1e6))

   # Bad: unbounded (may give non-physical results)
   # model.fit(X, y, test_mode='oscillation')

Validation
~~~~~~~~~~

Always validate fitted models:

.. code-block:: python

   from rheojax.models import Maxwell
   import matplotlib.pyplot as plt
   import numpy as np

   model = Maxwell()
   model.fit(X, y, test_mode='oscillation')

   # Check parameter values
   for name in model.parameters.keys():
       value = model.parameters.get_value(name)
       if value <= 0:
           print(f"Warning: {name} = {value} is non-physical!")

   # Check fit quality
   r2 = r_squared(y, as_complex(model.predict(X)))
   if r2 < 0.9:
       print(f"Warning: Poor fit (R^2 = {r2:.3f})")

   # Visual inspection
   plt.loglog(X, np.abs(y), 'o', label='Data')
   plt.loglog(X, np.abs(as_complex(model.predict(X))), '-', label='Model')
   plt.legend()
   plt.show()

Documentation
~~~~~~~~~~~~~

Document custom workflows:

.. code-block:: python

   import copy
   import numpy as np

   def fit_with_validation(model, X, y, n_starts=5, seed=0):
       """Fit model with multi-start optimization and validation.

       Parameters
       ----------
       model : BaseModel
           Model to fit
       X : array
           Angular frequency (rad/s)
       y : array
           Complex modulus (Pa)
       n_starts : int
           Number of random starts
       seed : int
           Seed of the random starts

       Returns
       -------
       model : BaseModel
           Best fitted model (an independent copy)
       metrics : dict
           Fit quality metrics
       """
       rng = np.random.default_rng(seed)
       best_score = -np.inf
       best_model = None

       for _ in range(n_starts):
           # Log-uniform random initialization inside positive bounds
           for name in model.parameters.keys():
               param = model.parameters.get(name)
               if param.bounds is not None and param.bounds[0] > 0:
                   low, high = param.bounds
                   param.value = float(np.exp(rng.uniform(np.log(low),
                                                          np.log(high))))

           # Fit
           model.fit(X, y, test_mode='oscillation')

           # Validate; keep a copy because the next start reuses the model
           score = r_squared(y, as_complex(model.predict(X)))
           if score > best_score:
               best_score = score
               best_model = copy.deepcopy(model)

       # Calculate metrics
       y_pred = as_complex(best_model.predict(X))
       metrics = {
           'r2': best_score,
           'rmse': np.sqrt(np.mean(np.abs(y - y_pred) ** 2)),
           'parameters': {
               n: best_model.parameters.get_value(n)
               for n in best_model.parameters.keys()
           },
       }

       return best_model, metrics

Common Patterns
---------------

Pattern 1: Custom Weighted Fitting
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rheojax.models import Maxwell
   from rheojax.utils.optimization import nlsq_optimize
   import jax
   import jax.numpy as jnp

   @jax.jit
   def weighted_residuals(params_array, X, y, weights):
       G0, eta = params_array
       tau = eta / G0
       G_star = G0 * 1j * X * tau / (1 + 1j * X * tau)
       delta = (y - G_star) * weights / jnp.max(jnp.abs(y))
       return jnp.concatenate([delta.real, delta.imag])

   # Emphasize low frequency; omega_ref (rad/s) sets the crossover
   omega_ref = 1.0
   weights = 1.0 / (1.0 + X / omega_ref)

   maxwell = Maxwell()
   result = nlsq_optimize(
       lambda p: weighted_residuals(p, jnp.asarray(X), jnp.asarray(y),
                                    jnp.asarray(weights)),
       maxwell.parameters,
       use_jax=True
   )

Pattern 2: Hierarchical Model Selection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rheojax.models import Maxwell, Zener, FractionalMaxwellGel

   # Start simple, increase complexity if needed
   models_hierarchy = [Maxwell(), Zener(), FractionalMaxwellGel()]

   for model in models_hierarchy:
       model.fit(X, y, test_mode='oscillation')
       r2 = r_squared(y, as_complex(model.predict(X)))

       if r2 > 0.95:  # Satisfactory fit
           print(f"Selected model: {type(model).__name__} (R^2 = {r2:.4f})")
           break
   else:
       print("Warning: No satisfactory fit found")

Pattern 3: Ensemble Prediction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rheojax.models import Maxwell, Zener, SpringPot
   import numpy as np

   # Fit multiple models
   models = [Maxwell(), Zener(), SpringPot()]
   for model in models:
       model.fit(X, y, test_mode='oscillation')

   # Ensemble prediction (average of the complex predictions)
   predictions = np.array([as_complex(m.predict(X)) for m in models])
   ensemble_pred = np.mean(predictions, axis=0)

   # Weighted ensemble (by R^2, negative scores get zero weight)
   weights = np.array([r_squared(y, p) for p in predictions])
   weights = np.clip(weights, 0.0, None)
   # If every score is non-positive, fall back to equal weights
   weights = weights / weights.sum() if weights.sum() > 0 else np.full_like(weights, 1 / len(weights))
   weighted_ensemble = np.average(predictions, axis=0, weights=weights)

Summary
-------

The Modular API provides complete control over:

1. **Model instantiation** and parameter management
2. **Custom optimization** algorithms and objectives
3. **Transform composition** and data preprocessing
4. **Advanced fitting workflows** (multi-start, sequential, hierarchical)
5. **Integration** with external libraries (scikit-learn, JAX)

For standard workflows, use the :doc:`/user_guide/04_practical_guides/pipeline_api`.

Next Steps
----------

- :doc:`/user_guide/04_practical_guides/pipeline_api` - High-level workflow API
- :doc:`/user_guide/03_advanced_topics/multi_technique_fitting` - Multi-technique fitting with shared parameters
- :doc:`/api/models` - Complete model API reference
- :doc:`/api/core` - Core classes (ParameterSet, RheoData, etc.)
