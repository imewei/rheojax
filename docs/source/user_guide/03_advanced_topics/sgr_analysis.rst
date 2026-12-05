.. _sgr_analysis:

==========================================
Soft Glassy Rheology (SGR) Analysis
==========================================

**Statistical Mechanics Framework for Complex Soft Materials**

Overview
========

**Soft Glassy Rheology (SGR)** is a statistical mechanics framework developed by Sollich
and coworkers (1997-1998) that unifies the rheological behavior of diverse complex fluids—
foams, emulsions, pastes, colloidal glasses, and other metastable "soft glassy" materials—
under a single theoretical picture.

.. admonition:: Key Insight
   :class: tip

   SGR treats soft materials as collections of mesoscopic **trapped elements** that can
   yield and rearrange via an activated hopping process. The single dimensionless parameter
   :math:`x` (effective noise temperature) controls whether the material behaves as a glass
   (:math:`x < 1`), a power-law fluid (:math:`1 < x < 2`), or a Newtonian liquid (:math:`x > 2`).

Unlike phenomenological models (Maxwell, Kelvin-Voigt) that describe material response
without microscopic interpretation, SGR provides a **physical picture** connecting
macroscopic rheology to mesoscopic rearrangement dynamics.

When to Use SGR
---------------

**SGR is ideal for:**

- **Soft glassy materials**: Foams, concentrated emulsions, pastes, slurries, colloidal gels
- **Yield stress fluids**: Materials with solid-to-liquid transitions under stress
- **Aging materials**: Systems whose properties evolve over time (:math:`x < 1`)
- **Power-law rheology**: Materials showing :math:`G' \sim G'' \sim \omega^n` across broad frequency ranges
- **Shear rejuvenation**: Systems fluidized by deformation
- **Phase classification**: Determining whether a material is a glass, fluid, or near transition

**SGR complements (rather than replaces):**

- **Fractional models**: For mathematical convenience without microscopic picture
- **Herschel-Bulkley**: For simpler steady-shear yield stress fitting
- **Multi-mode Maxwell**: For discrete relaxation time spectra

Material Classification
-----------------------

The SGR framework classifies materials by their effective noise temperature :math:`x`:

.. list-table:: SGR Phase Diagram
   :header-rows: 1
   :widths: 15 25 60

   * - Regime
     - :math:`x` Range
     - Physical Characteristics
   * - **Glass**
     - :math:`x < 1`
     - Aging, yield stress, metastable, non-ergodic
   * - **Transition**
     - :math:`x \approx 1`
     - Critical behavior, :math:`G' \approx G''`, borderline yield
   * - **Power-law Fluid**
     - :math:`1 < x < 2`
     - :math:`G' \sim G'' \sim \omega^{x-1}`, viscoelastic liquid
   * - **Newtonian**
     - :math:`x > 2`
     - Exponential relaxation, simple viscous flow

The **glass transition** at :math:`x = 1` is not a thermodynamic phase transition but a
**dynamical arrest**: below :math:`x = 1`, the system cannot equilibrate on any finite timescale.

Theoretical Foundations
=======================

The Trap Model Picture
----------------------

SGR models the material as many mesoscopic **elements**—local regions containing
multiple particles/droplets/bubbles—each characterized by:

1. **Local strain** :math:`l`: The strain stored in that element
2. **Trap depth** :math:`E`: The energy barrier to rearrangement (how "stuck" it is)
3. **Elastic constant** :math:`k`: Local stiffness (typically equal to :math:`G_0`)

Elements are trapped in local energy minima ("cages") until activated by noise.
The **exponential trap distribution** :math:`\rho(E) = \exp(-E)` means deep traps are exponentially
rare—a consequence of entropic arguments.

Activation and Yielding
~~~~~~~~~~~~~~~~~~~~~~~

Elements yield with rate:

.. math::

   \Gamma(E, l) = \Gamma_0 \exp\left(-\frac{E - \frac{1}{2}kl^2}{x}\right)

where:
   - :math:`\Gamma_0 = 1/\tau_0` is the attempt frequency
   - :math:`x` is the effective noise temperature
   - :math:`\frac{1}{2}kl^2` is the elastic energy (lowers the barrier)

**Key physics**: Large local strain makes yielding more likely by reducing the effective
barrier height.

Effective Noise Temperature
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The parameter :math:`x` is **not** thermal temperature (which is essentially fixed at room
temperature for soft materials). Instead, :math:`x` represents an **effective noise level**
arising from:

- **Mechanical noise**: Rearrangements of neighbors creating local fluctuations
- **Shear rejuvenation**: Applied deformation increasing :math:`x`
- **Aging**: Gradual decrease of :math:`x` as system settles into deeper traps
- **External perturbations**: Vibrations, stirring, etc.

Connecting x to Rheology
~~~~~~~~~~~~~~~~~~~~~~~~

The remarkable power of SGR is that :math:`x` **alone determines rheological character**:

.. math::

   G'(\omega) \sim G''(\omega) \sim \omega^{x-1} \quad \text{for } 1 < x < 2

This gives:
   - Phase angle: :math:`\delta = \pi(x-1)/2` = constant (frequency-independent)
   - Flow index: :math:`n = x - 1` in Herschel-Bulkley-like steady shear
   - Loss tangent: :math:`\tan(\delta) = \tan(\pi(x-1)/2)` = constant

**How to estimate** :math:`x` **from data**:

1. Plot :math:`\log G'` vs :math:`\log \omega`
2. Fit linear region to get slope :math:`m`
3. :math:`x \approx m + 1`

Or from loss tangent:

.. math::

   x = 1 + \frac{2}{\pi} \arctan(\tan\delta)

SGR Model Variants
==================

RheoJAX implements two SGR variants.

The examples below share one synthetic frequency sweep, generated from the
model itself at :math:`x=1.5`, :math:`G_0=10^3` Pa and :math:`\tau_0=10^{-2}` s
with 2 % relative noise on :math:`G'` and :math:`G''` separately. Replace
``omega`` (angular frequency, rad/s) and ``G_star`` (complex modulus, Pa) with
your own data. The block also writes the data to ``frequency_sweep.csv``,
overwriting a file of that name in the working directory:

.. code-block:: python

   import numpy as np
   from rheojax.models import SGRConventional

   omega = np.logspace(-2, 2, 40)                       # rad/s
   truth = SGRConventional()
   truth.parameters.set_values({'x': 1.5, 'G0': 1e3, 'tau0': 1e-2})
   G_exact = truth.predict(omega, test_mode='oscillation')   # complex G*, Pa

   rng = np.random.default_rng(0)
   G_star = (G_exact.real * (1 + 0.02 * rng.standard_normal(omega.size))
             + 1j * G_exact.imag * (1 + 0.02 * rng.standard_normal(omega.size)))

   with open('frequency_sweep.csv', 'w') as f:
       f.write('omega,Gp,Gpp\n' + '\n'.join(
           f'{w:.8g},{g.real:.8g},{g.imag:.8g}' for w, g in zip(omega, G_star)))

SGRConventional (Sollich 1998)
------------------------------

The standard SGR model for rheological fitting:

.. code-block:: python

   from rheojax.models import SGRConventional

   model = SGRConventional()
   model.fit(omega, G_star, test_mode='oscillation')

   x = model.parameters.get_value('x')
   print(f"Effective temperature: x = {x:.3f}")
   print(f"Phase regime: {model.get_phase_regime()}")   # glass, power-law or newtonian

**Parameters**: :math:`x` (noise temperature, bounded to 0.5-3 in the fit),
:math:`G_0` (modulus scale), :math:`\tau_0` (attempt time)

**Use for**: Standard fitting, phase classification, steady shear flow curves

SGRGeneric (Fuereder & Ilg 2013)
--------------------------------

Thermodynamically consistent version satisfying the GENERIC framework:

.. code-block:: python

   import numpy as np
   from rheojax.models import SGRGeneric

   model = SGRGeneric()
   model.fit(omega, G_star, test_mode='oscillation')

   # Thermodynamic functions take a state vector [stress (Pa), lambda]
   state = np.array([50.0, 0.5])
   print(f"Entropy S = {model.entropy(state):.4f}")
   print(f"Free energy F = {model.free_energy(state):.4f}")
   print(f"Entropy production W = {model.compute_entropy_production(state):.4g}")

   report = model.verify_thermodynamic_consistency(state)
   print(report['thermodynamically_consistent'])   # True

**Additional features** (all evaluated at a state vector):
   - ``entropy``, ``internal_energy``, ``free_energy``
   - ``compute_entropy_production`` and ``entropy_production_rate``
   - ``poisson_bracket``, ``friction_matrix`` and the reversible and
     irreversible dynamics
   - ``verify_thermodynamic_consistency``: Poisson-bracket antisymmetry,
     friction-matrix symmetry and positive semidefiniteness, and
     non-negative entropy production

**Use for**: Thermodynamic research, entropy analysis, theoretical validation

.. note::

   Both models give **identical rheological predictions**. Use SGRConventional for
   standard fitting and SGRGeneric when you need thermodynamic information.

Practical Implementation
========================

Basic SGR Analysis Workflow
---------------------------

.. code-block:: python

   import numpy as np
   from rheojax.models import SGRConventional
   from rheojax.io.readers import load_csv

   # 1. Load oscillatory data (written by the example-data block above)
   data = load_csv(
       "frequency_sweep.csv", x_col="omega", y_cols=["Gp", "Gpp"],
       x_units="rad/s", y_units="Pa", test_mode="oscillation",
   )
   omega = data.x  # Angular frequency
   G_star = data.y  # Complex modulus

   # 2. Fit SGR model
   model = SGRConventional()
   model.fit(omega, G_star, test_mode='oscillation')

   # 3. Extract and interpret parameters
   x = model.parameters.get_value('x')
   G0 = model.parameters.get_value('G0')
   tau0 = model.parameters.get_value('tau0')

   print(f"Effective temperature x = {x:.3f}")
   print(f"Plateau modulus G₀ = {G0:.1f} Pa")
   print(f"Attempt time τ₀ = {tau0:.2e} s")

   # 4. Phase classification from the fitted x
   #    (x < 1 glass, 1 <= x < 2 power-law fluid, x >= 2 Newtonian)
   print(f"Phase regime: {model.get_phase_regime()}")

   # 5. Predict other test modes
   t = np.logspace(-3, 3, 100)
   G_t = model.predict(t, test_mode='relaxation')  # Stress relaxation

   gamma_dot = np.logspace(-3, 2, 50)
   viscosity = model.predict(gamma_dot, test_mode='steady_shear')
   sigma = gamma_dot * viscosity

Bayesian Inference for x
------------------------

Since :math:`x` is the critical parameter determining phase behavior, **Bayesian inference
is highly recommended** to quantify uncertainty:

.. code-block:: python

   from rheojax.models import SGRConventional

   model = SGRConventional()
   model.fit(omega, G_star, test_mode='oscillation')

   # Bayesian inference with NLSQ warm-start
   result = model.fit_bayesian(
       omega, G_star,
       test_mode='oscillation',
       num_warmup=500,
       num_samples=1000,
       num_chains=2,
       seed=0,
   )

   # Always check convergence before using the intervals
   print(result.diagnostics['r_hat'])           # want < 1.01 for every parameter
   print(result.diagnostics['divergences'])     # want 0

   # Get credible intervals
   intervals = model.get_credible_intervals(result.posterior_samples, credibility=0.95)
   x_low, x_high = intervals['x']

   print(f"x = {model.parameters.get_value('x'):.3f} "
         f"[{x_low:.3f}, {x_high:.3f}] (95% CI)")

   # Phase classification with uncertainty
   if x_high < 1.0:
       print("Material is DEFINITELY in glass phase (95% CI)")
   elif x_low > 1.0:
       print("Material is DEFINITELY in fluid phase (95% CI)")
   else:
       print("Material straddles glass transition (uncertain phase)")

SRFS Transform
--------------

Strain-rate frequency superposition shifts oscillatory frequency sweeps taken
at different strain-rate amplitudes. The :doc:`SRFS handbook <../../transforms/srfs>`
shows the input metadata and how to pass an independently supplied
:math:`x,\tau_0` to calculate the shift factors.

Shear Banding Detection
-----------------------

On a separate steady-flow dataset, ``detect_shear_banding(gamma_dot, sigma)``
screens for a decreasing segment of the constitutive curve. Establishing
coexisting bands requires a spatial model or measurements of the local flow.

Aging Dynamics (:math:`x < 1`)
------------------------------

Below :math:`x=1`, the waiting-time dependence of conventional SGR arises
from the evolving trap population at fixed :math:`x`. An aging comparison
requires a defined preparation and waiting-time protocol. Varying :math:`x`
across predictions compares different model parameters.

Visualization
-------------

.. code-block:: python

   import matplotlib.pyplot as plt
   import numpy as np
   from rheojax.models import SGRConventional

   model = SGRConventional()
   model.fit(omega, G_star, test_mode='oscillation')

   fig, axes = plt.subplots(2, 2, figsize=(12, 10))

   # 1. Frequency sweep with fit
   ax = axes[0, 0]
   ax.loglog(omega, np.real(G_star), 'o', label="G' data")
   ax.loglog(omega, np.imag(G_star), 's', label="G'' data")
   G_fit = model.predict(omega, test_mode='oscillation')
   ax.loglog(omega, np.real(G_fit), '-', label="G' fit")
   ax.loglog(omega, np.imag(G_fit), '--', label="G'' fit")
   ax.set_xlabel('ω (rad/s)')
   ax.set_ylabel('G*, G" (Pa)')
   ax.legend()
   ax.set_title(f'SGR Fit: x = {model.parameters.get_value("x"):.2f}')

   # 2. Loss tangent and the low-frequency asymptote for 1 < x < 2
   ax = axes[0, 1]
   tan_delta = np.imag(G_star) / np.real(G_star)
   ax.semilogx(omega, tan_delta, 'o-')
   x = model.parameters.get_value('x')
   if 1.0 < x < 2.0:
       theoretical_tan_delta = np.tan(np.pi * (x - 1) / 2)
       ax.axhline(theoretical_tan_delta, color='r', linestyle='--',
                  label=f'Low-frequency limit: {theoretical_tan_delta:.2f}')
       ax.legend()
   ax.set_xlabel('ω (rad/s)')
   ax.set_ylabel('tan(δ)')
   ax.set_title('Loss Tangent')

   # 3. Stress relaxation prediction
   ax = axes[1, 0]
   t = np.logspace(-3, 3, 100)
   G_t = model.predict(t, test_mode='relaxation')
   ax.loglog(t, np.real(G_t))
   ax.set_xlabel('t (s)')
   ax.set_ylabel('G(t) (Pa)')
   ax.set_title('Predicted Stress Relaxation')

   # 4. Flow curve prediction
   ax = axes[1, 1]
   gamma_dot = np.logspace(-3, 2, 50)
   viscosity = model.predict(gamma_dot, test_mode='steady_shear')
   sigma = gamma_dot * viscosity
   ax.loglog(gamma_dot, sigma)
   ax.set_xlabel('γ̇ (s⁻¹)')
   ax.set_ylabel('σ (Pa)')
   ax.set_title('Predicted Flow Curve')

   plt.tight_layout()
   plt.savefig('sgr_analysis.png', dpi=150)

SGR vs Other Models
===================

.. list-table:: Model Comparison for Soft Materials
   :header-rows: 1
   :widths: 20 25 25 30

   * - Model
     - Best For
     - Limitations
     - Key Parameters
   * - **SGR**
     - Physical interpretation, phase classification, aging
     - Mean-field (no spatial correlations)
     - :math:`x` (noise temp), :math:`G_0`, :math:`\tau_0`
   * - **Fractional Maxwell**
     - Mathematical convenience, broad relaxation
     - No microscopic picture
     - :math:`G`, :math:`\tau`, :math:`\alpha` (fractional order)
   * - **Herschel-Bulkley**
     - Simple yield stress fitting
     - Steady shear only, no dynamics
     - :math:`\sigma_y`, :math:`K`, :math:`n`
   * - **Multi-mode Maxwell**
     - Discrete relaxation spectrum
     - Many parameters, no physical basis
     - :math:`G_i`, :math:`\tau_i` for each mode

**When to choose SGR over fractional models:**

1. You need **phase classification** (glass vs fluid)
2. Material shows **aging** behavior
3. You want **microscopic interpretation** (trap hopping)
4. Loss tangent is approximately **constant with frequency**

**When to choose fractional models over SGR:**

1. You need **mathematical simplicity**
2. Material doesn't fit SGR predictions
3. You don't need phase classification
4. You're doing **multi-technique fitting** (easier optimization)

Limitations and Caveats
=======================

Mean-Field Approximation
------------------------

SGR neglects spatial correlations between elements. In reality:

- Yielding events trigger neighbors (**avalanches**)
- **Shear banding** involves spatial heterogeneity
- **Localization** effects not captured

These phenomena require spatially-resolved extensions (mode-coupling theory,
elastoplastic models, or mesoscale simulations).

Phenomenological Noise Temperature
----------------------------------

The origin of :math:`x` is **not derived from first principles**:

- Must be fitted to data or estimated
- Physical mechanism of "noise" unclear
- Cannot predict :math:`x` from molecular properties alone

For fundamental understanding, pair SGR with molecular dynamics simulations.

Single Element Size
-------------------

Real soft glasses have **polydisperse** element sizes:

- Affects trap distribution shape
- May cause deviations from pure power-law behavior
- Consider polydisperse extensions for better fits

Thixotropy Limitations
----------------------

Basic SGR treats :math:`x` as constant. For strongly thixotropic materials:

- :math:`x` should be time-dependent: :math:`x(t)`
- Consider structural parameter extensions: :math:`\lambda \in [0, 1]`
- See SRFS transform for thixotropy detection

Tutorial Notebooks
==================

RheoJAX provides comprehensive SGR tutorial notebooks:

SGR Soft Glassy Rheology Tutorial
---------------------------------

**Notebook**: ``examples/advanced/09-sgr-soft-glassy-rheology.ipynb``

This tutorial covers:

- Loading frequency sweep data for soft glassy materials
- Fitting SGRConventional and SGRGeneric models
- Phase classification from fitted :math:`x` parameter
- Bayesian uncertainty quantification
- SRFS transform for flow curve analysis
- Shear banding detection and analysis
- Comparison with fractional models

SRFS Flow Curve Analysis
------------------------

**Notebook**: ``examples/transforms/07-srfs-strain-rate-superposition.ipynb``

This tutorial demonstrates:

- Creating flow curve mastercurves
- Extracting SGR parameters from shift factors
- Detecting non-monotonic flow curves
- Shear band coexistence analysis

References
==========

**Foundational SGR Papers:**

- Sollich, P., Lequeux, F., Hébraud, P., & Cates, M. E. (1997). "Rheology of Soft
  Glassy Materials." *Phys. Rev. Lett.* 78, 2020-2023.
  https://doi.org/10.1103/PhysRevLett.78.2020

- Sollich, P. (1998). "Rheological constitutive equation for a model of soft glassy
  materials." *Phys. Rev. E* 58, 738-759.
  https://doi.org/10.1103/PhysRevE.58.738

**Thermodynamic Extensions:**

- Fuereder, I. & Ilg, P. (2013). "Nonequilibrium thermodynamics of the soft glassy rheology model."
  *Phys. Rev. E* 88, 042134.
  https://doi.org/10.1103/PhysRevE.88.042134

- Sollich, P. & Cates, M. E. (2012). "Thermodynamic interpretation of soft glassy
  rheology models." *Phys. Rev. E* 85, 031127.
  https://doi.org/10.1103/PhysRevE.85.031127

**Shear Banding and Aging:**

- Fielding, S. M., Cates, M. E., & Sollich, P. (2009). "Shear banding, aging and
  noise dynamics in soft glassy materials." *Soft Matter* 5, 2378-2382.
  https://doi.org/10.1039/B812394M

**Reviews:**

- Bonn, D., Denn, M. M., Berthier, L., Divoux, T., & Manneville, S. (2017).
  "Yield stress materials in soft condensed matter." *Rev. Mod. Phys.* 89, 035005.
  https://doi.org/10.1103/RevModPhys.89.035005

See Also
========

- :doc:`/models/sgr/sgr_conventional` — SGR Conventional model handbook
- :doc:`/models/sgr/sgr_generic` — SGR GENERIC model handbook
- :doc:`/transforms/srfs` — Strain-Rate Frequency Superposition transform
- :doc:`spp_analysis` — SPP analysis for LAOS (complementary technique)
- :doc:`bayesian_inference` — Uncertainty quantification for SGR parameters
- :doc:`/examples/index` — Tutorial notebooks including SGR workflows
