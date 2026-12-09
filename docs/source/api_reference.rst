API Reference
=============

This page contains the complete API reference for all public modules, classes, and functions in rheojax.

.. toctree::
   :maxdepth: 2
   :caption: API Modules

   api/core
   api/models
   api/spp_models
   api/transforms
   api/pipeline
   api/io
   api/utils
   api/logging
   api/parallel
   api/visualization

Quick Links
-----------

**Phase 1 (Core Infrastructure)**:

- :doc:`api/core` - Base classes, data structures, parameters, Bayesian inference, JAX configuration
- :doc:`api/io` - File readers and writers (TRIOS, CSV, Excel, HDF5)
- :doc:`api/utils` - Utilities (optimization, Mittag-Leffler functions, compatibility checking)
- :doc:`api/logging` - Comprehensive logging system with JAX-safe utilities
- :doc:`api/parallel` - Process-level parallel execution
- :doc:`api/visualization` - Plotting functions and templates

**Phase 2 (Models and Transforms)**:

- :doc:`api/models` - All 53 rheological models (classical, fractional, flow, multi-mode, SGR, STZ, EPM, fluidity, Saramito, DMT, IKH, FIKH, HL, Giesekus, ITT-MCT, TNT, VLB, HVM, HVNM, SPP)
- :doc:`api/transforms` - All 11 data transforms (FFT, mastercurve, mutation, OWChirp, smoothing, SRFS, SPP, Cox-Merz, Prony conversion, spectrum inversion, LVE envelope)
- :doc:`api/pipeline` - Pipeline API for high-level workflows

**Phase 4 (Complete)**: Performance & Correctness [done - v0.3.0-v0.4.0]

- :doc:`api/models` - Generalized Maxwell Model (GMM), Fractional Models
- :doc:`api/utils` - Element minimization, warm-start optimization

**Phase 5 (Complete)**: Soft Glassy Rheology & SPP [done - v0.5.0]

- :doc:`api/models` - SGR Conventional, SGR Generic, SPP Yield Stress
- :doc:`api/transforms` - SRFS (Strain-Rate Frequency Superposition), SPP Decomposer

**Phase 6 (Complete)**: Shear Transformation Zone (STZ) [done - v0.6.0]

- :doc:`api/models` - STZ Conventional (Langer 2008)

**Phase 7 (Complete)**: Elasto-Plastic Models (EPM) [done - v0.6.0]

- :doc:`api/models` - Lattice EPM (Mesoscopic, FFT-based)
- :doc:`api/utils` - EPM Kernels (Propagator, Plasticity)
- :doc:`api/visualization` - Lattice field plotting

Overview by Category
--------------------

Core Components
~~~~~~~~~~~~~~~

**Base Classes**:

- :class:`rheojax.core.base.BaseModel` - Base class for all models
- :class:`rheojax.core.base.BaseTransform` - Base class for all transforms

**Data Structures**:

- :class:`rheojax.core.data.RheoData` - Primary data container
- :class:`rheojax.core.parameters.Parameter` - Single parameter
- :class:`rheojax.core.parameters.ParameterSet` - Parameter collection
- :class:`rheojax.core.parameters.SharedParameterSet` - Multi-technique shared parameters

**Registries**:

- :class:`rheojax.core.registry.ModelRegistry` - Model discovery and instantiation
- :class:`rheojax.core.registry.TransformRegistry` - Transform discovery and instantiation

**Test Modes**:

- :class:`rheojax.core.test_modes.TestMode` - Test mode enumeration (OSCILLATION, RELAXATION, CREEP, ...)
- :func:`rheojax.core.test_modes.detect_test_mode` - Automatic test mode detection

Models (53 total)
~~~~~~~~~~~~~~~~~

**Classical Models (3)**:

- :class:`rheojax.models.Maxwell` - Spring and dashpot in series
- :class:`rheojax.models.Zener` - Standard Linear Solid (SLS)
- :class:`rheojax.models.SpringPot` - Fractional power-law element

**Multi-Mode Models (1)**:

- :class:`rheojax.models.GeneralizedMaxwell` - Generalized Maxwell Model (Prony series)

**Fractional Maxwell Family (4)**:

- :class:`rheojax.models.FractionalMaxwellGel` - Spring + SpringPot
- :class:`rheojax.models.FractionalMaxwellLiquid` - SpringPot + dashpot
- :class:`rheojax.models.FractionalMaxwellModel` - Two SpringPots
- :class:`rheojax.models.FractionalKelvinVoigt` - Parallel spring + SpringPot

**Fractional Zener Family (4)**:

- :class:`rheojax.models.FractionalZenerSolidLiquid` (FZSL) - Solid + fractional liquid
- :class:`rheojax.models.FractionalZenerSolidSolid` (FZSS) - Two solids + fractional
- :class:`rheojax.models.FractionalZenerLiquidLiquid` (FZLL) - Most general
- :class:`rheojax.models.FractionalKelvinVoigtZener` (FKVZ) - FKV + series spring

**Advanced Fractional Models (3)**:

- :class:`rheojax.models.FractionalBurgersModel` (FBM) - Maxwell + FKV in series
- :class:`rheojax.models.FractionalPoyntingThomson` (FPT) - FKV + spring in series
- :class:`rheojax.models.FractionalJeffreysModel` (FJM) - Two dashpots + SpringPot

**Non-Newtonian Flow Models (6)**:

- :class:`rheojax.models.PowerLaw` - tau = :math:`K \, \dot{\gamma}^n`
- :class:`rheojax.models.Carreau` - Smooth Newtonian -> power-law
- :class:`rheojax.models.CarreauYasuda` - Extended Carreau
- :class:`rheojax.models.Cross` - Alternative to Carreau
- :class:`rheojax.models.HerschelBulkley` - Yield stress + power-law
- :class:`rheojax.models.Bingham` - Yield stress + Newtonian

**Soft Glassy Rheology Models (2)**:

- :class:`rheojax.models.SGRConventional` - Soft Glassy Rheology (Sollich 1998)
- :class:`rheojax.models.SGRGeneric` - Thermodynamic SGR (GENERIC)

**STZ Models (1)**:

- :class:`rheojax.models.STZConventional` - Shear Transformation Zone (Langer 2008)

**SPP LAOS Models (1)**:

- :class:`rheojax.models.SPPYieldStress` - Yield stress for SPP analysis

**Elasto-Plastic Models (2)**:

- :class:`rheojax.models.LatticeEPM` - Mesoscopic lattice model (FFT-based)
- :class:`rheojax.models.TensorialEPM` - Tensorial scaffolding

**Fluidity Models (2)**:

- :class:`rheojax.models.FluidityLocal` - Local fluidity with aging/rejuvenation
- :class:`rheojax.models.FluidityNonlocal` - Nonlocal fluidity with cooperativity length

**Fluidity-Saramito EVP Models (2)**:

- :class:`rheojax.models.FluiditySaramitoLocal` - Tensorial EVP with fluidity coupling
- :class:`rheojax.models.FluiditySaramitoNonlocal` - Nonlocal Saramito EVP

**DMT Thixotropic Models (2)**:

- :class:`rheojax.models.DMTLocal` - de Souza Mendes-Thompson (0D)
- :class:`rheojax.models.DMTNonlocal` - DMT with structure diffusion (1D)

**IKH Models (2)**:

- :class:`rheojax.models.MIKH` - Single-mode isotropic-kinematic hardening
- :class:`rheojax.models.MLIKH` - Multi-layer IKH

**FIKH Models (2)**:

- :class:`rheojax.models.FIKH` - Fractional IKH (Caputo structure kinetics)
- :class:`rheojax.models.FMLIKH` - Fractional multi-layer IKH

**Hébraud-Lequeux Model (1)**:

- :class:`rheojax.models.HebraudLequeux` - Mean-field soft glass model

**Giesekus Models (2)**:

- :class:`rheojax.models.GiesekusSingleMode` - Nonlinear differential constitutive
- :class:`rheojax.models.GiesekusMultiMode` - Multi-mode Giesekus

**ITT-MCT Models (2)**:

- :class:`rheojax.models.ITTMCTSchematic` - F\ :sub:`12` schematic MCT
- :class:`rheojax.models.ITTMCTIsotropic` - Isotropic MCT with S(k) input

**TNT Models (5)**:

- :class:`rheojax.models.TNTSingleMode` - Single-mode transient network
- :class:`rheojax.models.TNTLoopBridge` - Loop-bridge conversion kinetics
- :class:`rheojax.models.TNTStickyRouse` - Sticky Rouse chain dynamics
- :class:`rheojax.models.TNTCates` - Living polymer (worm-like micelles)
- :class:`rheojax.models.TNTMultiSpecies` - Multi-species bond network

**VLB Models (4)**:

- :class:`rheojax.models.VLBLocal` - Vernerey-Long-Brighenti (local)
- :class:`rheojax.models.VLBMultiNetwork` - Multi-network VLB
- :class:`rheojax.models.VLBVariant` - VLB with modified kinetics
- :class:`rheojax.models.VLBNonlocal` - Nonlocal VLB (1D PDE)

**HVM Model (1)**:

- :class:`rheojax.models.HVMLocal` - Hybrid vitrimer (3 sub-networks)

**HVNM Model (1)**:

- :class:`rheojax.models.HVNMLocal` - Hybrid vitrimer nanocomposite (4 sub-networks)

Transforms (11 total)
~~~~~~~~~~~~~~~~~~~~~

- :class:`rheojax.transforms.FFTAnalysis` - Time -> frequency domain (FFT)
- :class:`rheojax.transforms.Mastercurve` - Time-temperature superposition (WLF/Arrhenius)
- :class:`rheojax.transforms.MutationNumber` - Viscoelastic character quantification
- :class:`rheojax.transforms.OWChirp` - Optimal waveform analysis for LAOS
- :class:`rheojax.transforms.SmoothDerivative` - Noise-robust differentiation
- :class:`rheojax.transforms.SRFS` - Strain-rate frequency superposition
- :class:`rheojax.transforms.SPPDecomposer` - Sequence of Physical Processes decomposition
- :class:`rheojax.transforms.CoxMerz` - Cox-Merz rule validation (:math:`|\eta^*|` vs :math:`\eta`)
- :class:`rheojax.transforms.PronyConversion` - Prony series time<->frequency conversion
- :class:`rheojax.transforms.SpectrumInversion` - Relaxation spectrum H(τ) recovery
- :class:`rheojax.transforms.LVEEnvelope` - Linear viscoelastic startup envelope

Pipeline API
~~~~~~~~~~~~

**Core Pipeline**:

- :class:`rheojax.pipeline.Pipeline` - Base fluent API with method chaining

**Specialized Workflows**:

- :class:`rheojax.pipeline.MastercurvePipeline` - Time-temperature superposition
- :class:`rheojax.pipeline.ModelComparisonPipeline` - Multi-model comparison
- :class:`rheojax.pipeline.CreepToRelaxationPipeline` - Creep -> relaxation conversion
- :class:`rheojax.pipeline.FrequencyToTimePipeline` - Frequency -> time conversion

**Batch Processing**:

- :class:`rheojax.pipeline.PipelineBuilder` - Programmatic pipeline construction
- :class:`rheojax.pipeline.BatchPipeline` - Replay a template pipeline over many files (sequential by default)

I/O (Input/Output)
~~~~~~~~~~~~~~~~~~

**Readers**:

- :func:`rheojax.io.auto_load` - Auto-detect format and load
- :func:`rheojax.io.load_trios` - TA TRIOS text files
- :func:`rheojax.io.load_csv` - CSV files
- :func:`rheojax.io.load_excel` - Excel files (.xlsx, .xls)
- :func:`rheojax.io.load_anton_paar` - Anton Paar files

**Writers**:

- :func:`rheojax.io.save_hdf5` - HDF5 format (full fidelity)
- :func:`rheojax.io.save_excel` - Excel reports (multi-sheet)

Utilities
~~~~~~~~~

**Optimization**:

- :func:`rheojax.utils.optimization.nlsq_optimize` - Nonlinear least squares with JAX
- :func:`rheojax.utils.uncertainty.hessian_ci` - Parameter intervals from the fit covariance
- :func:`rheojax.utils.uncertainty.bootstrap_ci` - Parameter intervals by residual bootstrap

**Mittag-Leffler Functions**:

- :func:`rheojax.utils.mittag_leffler.mittag_leffler_e` - One-parameter: E_alpha(z)
- :func:`rheojax.utils.mittag_leffler.mittag_leffler_e2` - Two-parameter: E_alpha,beta(z)

**Test Modes**:

- :func:`rheojax.core.test_modes.detect_test_mode` - Auto-detect test mode
- :func:`rheojax.core.test_modes.get_compatible_test_modes` - Get compatible modes for model
- :func:`rheojax.core.test_modes.suggest_models_for_test_mode` - Suggest models for test mode

Visualization
~~~~~~~~~~~~~

**Plotting Functions**:

- :func:`rheojax.visualization.plot_rheo_data` - Plot RheoData objects
- :func:`rheojax.visualization.plot_model_fit` - Plot data with model fit
- :func:`rheojax.visualization.plot_residuals` - Plot fit residuals
- :func:`rheojax.visualization.plot_mastercurve` - Plot mastercurve with shift factors

**Styles**:

- 'default': Standard matplotlib style
- 'publication': High-quality for publications
- 'presentation': Large fonts and markers for presentations

API Design Principles
---------------------

Consistency
~~~~~~~~~~~

All rheojax classes follow consistent patterns. The three examples below run in
order: later blocks use objects created by earlier ones.

**Models**:

.. code-block:: python

   import numpy as np
   from rheojax.models import Maxwell

   X = np.logspace(-2, 2, 40)                       # angular frequency, rad/s
   y = 1e5 * 1j * X / (1 + 1j * X)                  # complex G*, Pa

   model = Maxwell()                                # Instantiate
   model.fit(X, y, test_mode='oscillation')         # Fit to data
   predictions = model.predict(X)                   # Make predictions
   score = model.score(X, y)                        # Calculate R^2

**Transforms**:

.. code-block:: python

   import numpy as np
   from rheojax.core import RheoData
   from rheojax.transforms import FFTAnalysis

   t = np.arange(1000) / 100                                  # s
   data = RheoData(x=t, y=np.sin(2 * np.pi * 2 * t), x_units="s",
                   y_units="Pa", domain="time")

   transform = FFTAnalysis(window='none', detrend=False)      # Instantiate
   result = transform.transform(data)                         # Apply transform
   result = transform.fit_transform(data)                     # Fit and transform
   original = transform.inverse_transform(result)             # Inverse (if available)

**Pipelines**:

.. code-block:: python

   from rheojax.pipeline import Pipeline

   # load(path) reads a file; Pipeline(data=...) starts from a RheoData object.
   # transform(name, **params) can follow the load step.
   pipeline = (Pipeline(data=RheoData(x=X, y=y, x_units="rad/s", y_units="Pa",
                                      domain="frequency",
                                      initial_test_mode="oscillation"))
       .fit("maxwell")
       .plot(show=False)
       .save("result.hdf5"))
   print(pipeline.get_fitted_parameters())

scikit-learn Compatibility
~~~~~~~~~~~~~~~~~~~~~~~~~~


Models follow the ``fit(X, y)``, ``predict(X)``, ``score(X, y)`` convention but
are **not** scikit-learn estimators: they do not derive from ``BaseEstimator``,
``get_params()`` and ``set_params(**params)`` read and write the current
parameter values (not constructor hyperparameters), and ``sklearn.base.clone``
and ``GridSearchCV`` do not work on them directly. Use a small wrapper estimator
(see :doc:`user_guide/04_practical_guides/modular_api`) to cross-validate with
scikit-learn.

JAX Integration
~~~~~~~~~~~~~~~

All numerical operations use JAX:

- Automatic differentiation for optimization
- JIT compilation for performance
- GPU/CPU automatic dispatch
- Compatible with JAX transformations (vmap, pmap, etc.)

Type Hints
~~~~~~~~~~

All public APIs include type hints:

.. code-block:: text

   def fit(self, X: ArrayLike, y: ArrayLike | None = None, method: str = 'nlsq',
           ..., **kwargs) -> BaseModel | Any:
       """Fit model to data (abridged signature of ``BaseModel.fit``)."""
       ...

Documentation Standards
~~~~~~~~~~~~~~~~~~~~~~~

All classes and functions include:

- Docstrings with description
- Parameters with types and descriptions
- Returns with type and description
- Examples showing typical usage
- Cross-references to related functions

Getting Started
---------------

For new users, we recommend:

1. **Read the User Guide**: :doc:`user_guide/02_model_usage/getting_started`
2. **Try the Pipeline API**: :doc:`api/pipeline` for high-level workflows
3. **Explore Models**: :doc:`api/models` to understand available models
4. **Learn Transforms**: :doc:`api/transforms` for data preprocessing

For advanced users:

1. **Master the Modular API**: :doc:`user_guide/04_practical_guides/modular_api`
2. **Understand Core Classes**: :doc:`api/core`
3. **Implement Custom Workflows**: :doc:`user_guide/03_advanced_topics/multi_technique_fitting`

Version Information
-------------------

This documentation covers rheojax version 0.7.1.

**Phase 1** (v0.1.0): Core infrastructure, test mode detection, I/O, visualization

**Phase 2** (v0.1.5): 20 models, 5 transforms, Pipeline API, multi-technique fitting

**Phase 3** (v0.2.0): Bayesian inference with NumPyro NUTS, ArviZ diagnostics, BayesianPipeline, all 20 models support Bayesian inference

**Phase 4** (v0.3.0): Generalized Maxwell Model (GMM) with PyVisco integration, auto shift factors for mastercurves

**Phase 5** (v0.3.1): JAX-native foundation with 30-45% performance improvements

**Phase 6** (v0.3.2): Vectorization and memory optimizations (50-75% cumulative improvement)

**Phase 7** (v0.4.0): Mode-aware Bayesian inference (critical correctness fix), GMM element search optimization (2-5x speedup), TRIOS auto-chunking (50-70% memory reduction)

**Phase 8** (v0.5.0): SGR models (Soft Glassy Rheology), SRFS transform, shear banding detection, SPP LAOS analysis

**Phase 9** (v0.6.0): GUI improvements (Diagnostics, Export pages), comprehensive logging system, piblin-jax removal

Support
-------

- **Documentation**: https://rheojax.readthedocs.io
- **GitHub Issues**: https://github.com/imewei/rheojax/issues
- **Email**: wchen@anl.gov
