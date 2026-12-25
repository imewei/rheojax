Sequence of Physical Processes (SPP) Models
===========================================

This section documents the Sequence of Physical Processes (SPP) framework for
analyzing large amplitude oscillatory shear (LAOS) data.


Quick Reference
---------------

.. list-table::
   :widths: 25 15 60
   :header-rows: 1

   * - Model
     - Purpose
     - Use Case
   * - :doc:`spp_decomposer`
     - LAOS analysis
     - Decompose stress into elastic, viscous, plastic contributions
   * - :doc:`spp_yield_stress`
     - Yield detection
     - Extract yield stress from LAOS data via SPP framework


Overview
--------

The **Sequence of Physical Processes (SPP)** framework, developed by Rogers and
coworkers, provides a physically-motivated approach to analyzing nonlinear
viscoelastic behavior under large amplitude oscillatory shear (LAOS). Unlike
Fourier-based methods that decompose stress into harmonics, SPP tracks how
material response evolves through sequences of distinct physical processes
within each oscillation cycle.

**Key advantages:**

- **Physical interpretation**: Direct connection to material physics (elasticity,
  viscosity, yielding)
- **Time-resolved**: Tracks instantaneous behavior within cycles
- **Yield stress extraction**: Robust method for obtaining yield stress from LAOS
- **Cycle-averaged properties**: Meaningful averages for elastic and viscous moduli

**Physical processes captured:**

- **Elastic storage**: Recoverable deformation (strain-driven)
- **Viscous dissipation**: Rate-dependent flow (strain-rate-driven)
- **Plastic yielding**: Irreversible deformation beyond yield
- **Cage dynamics**: Structure breakdown and reformation


SPP Framework
-------------

The SPP method analyzes stress response :math:`\sigma(t)` to sinusoidal strain
:math:`\gamma(t) = \gamma_0 \sin(\omega t)` by tracking instantaneous moduli:

**Instantaneous elastic modulus:**

.. math::

   G'_t = \frac{\partial\sigma}{\partial\gamma}\bigg|_t

**Instantaneous viscous modulus:**

.. math::

   G''_t = \frac{\partial\sigma}{\partial\dot{\gamma}}\bigg|_t \cdot \omega

Both are partial derivatives on the osculating plane of the trajectory
:math:`(\gamma, \dot{\gamma}/\omega, \sigma)`, not total derivatives along it.

**Cole-Cole representation:**

Plotting :math:`G'_t` vs :math:`G''_t` traces a trajectory revealing the
sequence of physical processes during oscillation.

**Perfect elastic solid**: Point at :math:`(G', 0)`
**Perfect viscous liquid**: Point at :math:`(0, G'')`
**Yielding material**: Trajectory shows transitions between regimes


When to Use SPP Analysis
------------------------

.. list-table::
   :widths: 35 25 40
   :header-rows: 1

   * - Scenario
     - SPP Recommended?
     - Alternative
   * - Linear viscoelastic (SAOS)
     - No (overkill)
     - Standard :math:`G'`, :math:`G''`
   * - LAOS with mild nonlinearity
     - Yes
     - Fourier analysis (FT rheology)
   * - LAOS with yielding
     - ✓✓ Best choice
     - Bowditch-Lissajous
   * - Yield stress determination
     - ✓✓ Best choice
     - Stress sweep (less precise)
   * - Thixotropic materials
     - Yes
     - Three-interval test
   * - Physical mechanism identification
     - ✓✓ Best choice
     - Constitutive modeling


Key Concepts
------------

**Cycle-Averaged Moduli:**

SPP provides physically meaningful averages over the oscillation cycle:

.. math::

   \langle G' \rangle = \frac{1}{T}\oint G'_t \, dt

.. math::

   \langle G'' \rangle = \frac{1}{T}\oint G''_t \, dt

**Yield Stress from SPP:**

The yield stress is identified from the stress at which the Cole-Cole trajectory
shows a characteristic feature:

- **Type I yield**: Abrupt transition from elastic to plastic branch
- **Type II yield**: Gradual softening with continuous trajectory
- **Yield point**: Maximum in :math:`G'_t` or inflection in trajectory

**Intercycle vs Intracycle:**

- **Intercycle**: Comparison across different strain amplitudes :math:`\gamma_0`
- **Intracycle**: Evolution within a single oscillation period


Quick Start
-----------

**SPP Decomposition:**

.. code-block:: python

   from rheojax.core.data import RheoData
   from rheojax.transforms import SPPDecomposer
   import numpy as np

   # Load LAOS data (time, strain, stress)
   omega, gamma_0 = 1.0, 0.5  # rad/s, strain amplitude
   t = np.linspace(0, 2*np.pi/omega, 1000)
   gamma = gamma_0 * np.sin(omega * t)
   stress = experimental_stress_data  # Your measured stress

   # Decompose into physical contributions
   spp = SPPDecomposer(omega=omega, gamma_0=gamma_0)
   spp.transform(RheoData(x=t, y=stress, metadata={'strain': gamma}))
   results = spp.get_results()

   # Access instantaneous moduli
   Gp_t = results['core']['Gp_t']    # G'(t)
   Gpp_t = results['core']['Gpp_t']  # G''(t)

   # Cycle-averaged values
   Gp_avg = results['Gp_t_mean']
   Gpp_avg = results['Gpp_t_mean']

**Yield Stress Extraction:**

.. code-block:: python

   from rheojax.pipeline.workflows import SPPAmplitudeSweepPipeline

   # One RheoData (time, stress, strain) per strain amplitude
   gamma_0_values = [0.1, 0.3, 1.0, 3.0]
   datasets = []
   for g0 in gamma_0_values:
       gamma = g0 * np.sin(omega * t)
       stress = 100*np.tanh(3*gamma) + 20*np.cos(omega*t)  # your measured stress
       datasets.append(RheoData(x=t, y=stress, metadata={'strain': gamma}))

   pipeline = SPPAmplitudeSweepPipeline(omega=omega).run(datasets, gamma_0_values)

   # Static and dynamic yield stress at each amplitude
   yields = pipeline.get_yield_stresses()  # keys: gamma_0, sigma_sy, sigma_dy
   print(f"Static yield stress: {yields['sigma_sy']} Pa")

   # Fit the amplitude scaling (SPPYieldStress model)
   pipeline.fit_model()
   model = pipeline.get_model()

**Cole-Cole Visualization:**

.. code-block:: python

   import matplotlib.pyplot as plt

   # Plot Cole-Cole trajectory
   plt.figure(figsize=(8, 6))
   plt.plot(Gp_t, Gpp_t, 'b-', lw=2)
   plt.xlabel("$G'_t$ (Pa)")
   plt.ylabel("$G''_t$ (Pa)")
   plt.title("SPP Cole-Cole Trajectory")
   plt.axhline(0, color='k', lw=0.5)
   plt.axvline(0, color='k', lw=0.5)
   plt.show()


Model Documentation
-------------------

.. toctree::
   :maxdepth: 1

   spp_decomposer
   spp_yield_stress


SPP vs. Ewoldt (FTC) Frameworks
--------------------------------

The RheoJAX SPP module implements **two complementary LAOS analysis frameworks**
that serve different purposes:

**SPP (Rogers)** — :func:`~rheojax.utils.spp_kernels.spp_fourier_analysis`:

- Provides **continuous, time-resolved** moduli :math:`G'_t(t)`, :math:`G''_t(t)`
  at every instant within the oscillation cycle via the Frenet-Serret frame.
- Naturally captures the **displacement stress** :math:`\sigma_d(t)` — a third
  function beyond elastic and viscous that tracks microstructural rearrangement.
- More **sensitive to yielding** — detects the onset of plasticity at lower strain
  amplitudes than intercycle measures.
- Requires higher-order derivatives (up to third), making it **more noise-sensitive**.
  Use Fourier-based analytical derivatives (default) for best results.

**Ewoldt/Cho (FTC)** — :func:`~rheojax.utils.spp_kernels.lissajous_metrics`:

- Provides **discrete intercycle** measures: :math:`G'_L` (large strain), :math:`G'_M`
  (minimum strain), :math:`\eta'_L`, :math:`\eta'_M`, and the stiffening/thickening
  ratios :math:`S` and :math:`T`.
- Based on Chebyshev decomposition of the Lissajous-Bowditch curves.
- More **robust to noise** — requires only first-order information.
- Gives summary snapshots rather than the full intracycle time evolution.

.. note::

   In the **linear viscoelastic** regime (SAOS), both frameworks reduce to the
   same result: SPP gives constant :math:`G'_t = G'` and :math:`G''_t = G''`
   throughout the cycle, while the Ewoldt measures give :math:`G'_L = G'_M = G'`.
   The frameworks diverge only in the nonlinear (LAOS) regime, where the intracycle
   resolution of SPP reveals the **sequence** of physical processes — elasticity,
   yielding, flow, and cage reformation — that intercycle averages cannot resolve.


See Also
--------

- :doc:`/transforms/spp` — SPP transform for LAOS data processing
- :doc:`/models/flow/herschel_bulkley` — Yield stress from flow curves
- :doc:`/models/epm/index` — Elasto-plastic models for yielding
- :doc:`/models/dmt/index` — Thixotropic models with LAOS support
- :doc:`/models/ikh/index` — IKH models with LAOS capabilities
- `SPP LAOS Tutorial <https://github.com/imewei/rheojax/blob/main/examples/advanced/10-spp-laos-tutorial.ipynb>`__ — SPP analysis tutorial


References
----------

1. Rogers, S.A. (2012). "A sequence of physical processes determined and quantified
   in LAOS: An instantaneous local 2D/3D approach." *J. Rheol.*, 56, 1129–1151.
   DOI: `10.1122/1.4726083 <https://doi.org/10.1122/1.4726083>`_
   :download:`PDF <../../../reference/rogers_2012_spp_instantaneous.pdf>`

2. Rogers, S.A. & Lettinga, M.P. (2012). "A sequence of physical processes determined
   and quantified in large-amplitude oscillatory shear (LAOS): Application to theoretical
   nonlinear models." *J. Rheol.*, 56, 1–25.
   DOI: `10.1122/1.3662962 <https://doi.org/10.1122/1.3662962>`_
   :download:`PDF <../../../reference/rogers_lettinga_2012_spp_nonlinear.pdf>`

3. Donley, G.J., de Bruyn, J.R., McKinley, G.H., & Rogers, S.A. (2019). "Time-resolved
   dynamics of the yielding transition in soft materials." *J. Non-Newtonian Fluid Mech.*,
   264, 117–134.
   DOI: `10.1016/j.jnnfm.2018.10.003 <https://doi.org/10.1016/j.jnnfm.2018.10.003>`_

4. Donley, G.J., Singh, P.K., Shetty, A., & Rogers, S.A. (2020). "Elucidating the
   G''overshoot in soft materials with a yield transition via a time-resolved experimental
   strain decomposition." *PNAS*, 117, 21945–21952.
   DOI: `10.1073/pnas.2003869117 <https://doi.org/10.1073/pnas.2003869117>`_

5. Lee, C.-W., Rogers, S.A., & McKinley, G.H. (2024). "SPP+ extensions for improved
   yield stress characterization." *J. Rheol.*, 68, 271–287.

6. Hyun, K. et al. (2011). "A review of nonlinear oscillatory shear tests: Analysis
   and application of large amplitude oscillatory shear (LAOS)." *Prog. Polym. Sci.*,
   36, 1697–1753.
   DOI: `10.1016/j.progpolymsci.2011.02.002 <https://doi.org/10.1016/j.progpolymsci.2011.02.002>`_

7. Ewoldt, R.H., Hosoi, A.E., & McKinley, G.H. (2008). "New measures for characterizing
   nonlinear viscoelasticity in large amplitude oscillatory shear." *J. Rheol.*, 52,
   1427–1458.
   DOI: `10.1122/1.2970095 <https://doi.org/10.1122/1.2970095>`_
