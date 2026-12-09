Fractional Multi-Lambda IKH (FMLIKH)
=====================================

Quick Reference
---------------

- **Use when:** Hierarchical thixotropic materials with both distributed timescales AND power-law memory per mode

- **Parameters:** shared ``sigma_y0``, ``delta_sigma_y``, ``tau_thix``, ``Gamma``, ``m``, ``eta_inf``, ``mu_p`` (and the thermal set), plus per mode ``G_i``, ``eta_i``, ``C_i``, ``gamma_dyn_i`` for ``i = 0..N-1``, and ``alpha_i`` per mode when ``shared_alpha=False`` (otherwise one ``alpha_structure``)

- **Key equation:** N parallel FIKH elements, each with :math:`D_t^\alpha \lambda_i = t_0^{1-\alpha}[(1-\lambda_i)/\tau_{thix} - \Gamma \lambda_i |\dot{\gamma}^p_i|]` using the shared :math:`\tau_{thix}`, :math:`\Gamma`, :math:`\sigma_{y0}` and :math:`\Delta\sigma_y`; the element stresses add. The mode weights :math:`w_i` in the recovery-shape comparison below are a conceptual generalisation and are not parameters of the implementation

- **Test modes:** flow_curve, startup, relaxation, creep, oscillation, laos

- **Material examples:** Complex waxy crude oils, hierarchical colloidal gels, cement pastes with aging

.. currentmodule:: rheojax.models.fikh.fmlikh

.. autoclass:: FMLIKH
   :members:
   :show-inheritance:
   :no-index:


Notation Guide
--------------

.. list-table::
   :widths: 15 15 70
   :header-rows: 1

   * - Symbol
     - Units
     - Description
   * - :math:`N`
     - —
     - Number of structural modes
   * - :math:`D^\alpha` or :math:`D^{\alpha_i}`
     - —
     - Caputo fractional derivative (shared or per-mode order)
   * - :math:`\alpha` or :math:`\alpha_i`
     - —
     - Fractional order for mode i (0 < :math:`\alpha` < 1)
   * - :math:`\lambda_i`
     - —
     - Structural parameter for mode i (0 = destructured, 1 = structured)
   * - :math:`\tau_{thix}`
     - s
     - Rebuilding timescale (shared by all modes)
   * - :math:`\Gamma`
     - —
     - Breakdown coefficient (shared by all modes)
   * - :math:`w_i`
     - —
     - Conceptual mode weight (:math:`\sum w_i = 1`); not a model parameter
   * - :math:`G_i`
     - Pa
     - Shear modulus for mode i
   * - :math:`\sigma`
     - Pa
     - Total deviatoric stress
   * - :math:`A`
     - —
     - Backstress internal variable


Overview
--------

The **FMLIKH** (Fractional Multi-Lambda IKH) model extends the :doc:`fikh` model
to N parallel structural modes, combining two complementary mechanisms for
capturing complex relaxation dynamics:

1. **Multi-mode structure**: N distinct structural populations with different
   recovery timescales (like :doc:`../ikh/ml_ikh`)
2. **Fractional kinetics**: Power-law memory within each mode via Caputo derivatives

This "double spectrum" architecture provides exceptional flexibility for materials
with hierarchical microstructure where:

- Different structural levels relax on different timescales (the Maxwell times :math:`\eta_i/G_i`)
- Each level exhibits power-law relaxation (captured by :math:`\alpha` or :math:`\alpha_i`)

**Physical motivation:**

- **Waxy crude oils**: Primary crystals (fast, :math:`\alpha_1 \approx 0.7`), crystal clusters (medium, :math:`\alpha_2 \approx 0.5`),
  space-spanning networks (slow, :math:`\alpha_3 \approx 0.4`)
- **Colloidal gels**: Particle-particle bonds, aggregate structure, network connectivity
- **Cement pastes**: C-S-H gel formation, ettringite crystals, portlandite network

**Shared vs Per-Mode Fractional Order:**

- ``shared_alpha=True`` (default): Single :math:`\alpha` applies to all modes (fewer parameters)
- ``shared_alpha=False``: Each mode has its own :math:`\alpha_i` (maximum flexibility)


Theoretical Background
----------------------

The Need for Multi-Mode Fractional Models
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Single-mode FIKH captures power-law memory but assumes a single structural population.
Real hierarchical materials often exhibit:

1. **Multiple distinct timescales** from different structural levels
2. **Different memory characteristics** at each level

FMLIKH addresses both by superposing N fractional modes:

.. math::

   \sigma_{y,i} = (\sigma_{y,0} + \Delta\sigma_y \lambda_i)/N

where each :math:`\lambda_i` evolves via fractional kinetics:

.. math::

   D_t^{\alpha_i}\lambda_i=t_0^{1-\alpha_i}[(1-\lambda_i)/\tau_{thix}-\Gamma\lambda_i|\dot\gamma^p_i|]

As in :doc:`fikh`, the fixed reference time
:math:`t_0=1\,\mathrm s` gives the numerical seconds convention.
The physical zero-flow rebuilding scale of mode :math:`i` is
:math:`t_0(\tau_{thix}/t_0)^{1/\alpha_i}`.
The parameter units and time-unit covariance of :doc:`fikh` apply to a model
with a **shared** order (``shared_alpha=True``): ``tau_thix`` and ``Gamma`` are
shared by all modes, so with per-mode orders :math:`\alpha_i` no single
rescaling satisfies :math:`\tau'=k^{\alpha_i}\tau` for every mode and the
fitted parameters are tied to the time unit used. With one mode FMLIKH
reproduces FIKH exactly.

Stretched Exponential vs Fractional Modes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Integer-order multi-mode (ML-IKH)** approximates stretched exponential recovery
through superposition of exponentials:

.. math::

   \lambda(t) = \sum_i w_i \left(1 - e^{-t/\tau_i}\right) \approx 1 - e^{-(t/\tau_c)^\beta}

**Fractional multi-mode (FMLIKH)** provides an alternative with power-law tails
within each mode:

.. math::

   \lambda(t) = \sum_i w_i \left(1 - E_{\alpha_i}\left(-\left(\frac{t}{\tau_i}\right)^{\alpha_i}\right)\right)

**When to use which:**

- **ML-IKH**: Recovery clearly follows sum of exponentials (distinct time constants visible)
- **FMLIKH**: Recovery shows power-law tails that persist beyond any exponential fit
- **FMLIKH with shared** :math:`\alpha`: Hierarchical structure with similar memory at each level
- **FMLIKH with per-mode** :math:`\alpha`: Different structural levels have distinct memory characteristics

Connection to Mode-Coupling Theory
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The FMLIKH structure parallels developments in Mode-Coupling Theory (MCT) for
glass-forming systems:

- **MCT** :math:`\beta`\ **-relaxation**: Fast cage rattling (analogous to fast FMLIKH modes)
- **MCT** :math:`\alpha`\ **-relaxation**: Slow structural relaxation (analogous to slow FMLIKH modes)
- **Fractional kinetics**: Captures the stretched/power-law character of glass relaxation

For materials near glass transition, FMLIKH provides a phenomenological approach
that captures MCT-like behavior without the full microscopic theory.

Shared vs Per-Mode Fractional Order
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Shared** :math:`\alpha` **(``shared_alpha=True``):**

All modes share a single fractional order:

.. math::

   D_t^\alpha \lambda_i = t_0^{1-\alpha}\left[\frac{1-\lambda_i}{\tau_{thix}} - \Gamma \lambda_i |\dot{\gamma}^p_i|\right] \quad \forall i

*Physical interpretation*: The microstructure has a universal memory character
(e.g., all levels are governed by similar molecular/thermal fluctuations).

*Advantages*:

- Fewer parameters (N-1 fewer than per-mode)
- Easier parameter identification
- Appropriate when different structural levels share similar physics

**Per-mode** :math:`\alpha` **(``shared_alpha=False``):**

Each mode has its own fractional order :math:`\alpha_i`:

.. math::

   D_t^{\alpha_i}\lambda_i=t_0^{1-\alpha_i}[(1-\lambda_i)/\tau_{thix}-\Gamma\lambda_i|\dot\gamma^p_i|]

*Physical interpretation*: Different structural levels have different memory
characteristics (e.g., fast modes are more Markovian, slow modes are glassy).

*Advantages*:

- Maximum flexibility
- Can capture hierarchical systems with fundamentally different dynamics at each level
- Needed when :math:`\alpha` clearly varies with timescale


Physical Foundations
--------------------

Distributed Fractional Kinetics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each :math:`\lambda_i` represents a distinct **structural population** with:

- Its own :math:`G_i`, :math:`\eta_i`, :math:`C_i` and :math:`\gamma_{dyn,i}`
- Its own (or shared) fractional order :math:`\alpha_i`

The kinetic constants :math:`\tau_{thix}` and :math:`\Gamma` are shared.

**Physical examples:**

- **Fast mode** (:math:`\tau_1 \sim 0.1-1` s, :math:`\alpha_1 \sim 0.7-0.9`): Local bond reformation, surface contacts
- **Intermediate mode** (:math:`\tau_2 \sim 1-10` s, :math:`\alpha_2 \sim 0.5-0.7`): Aggregate restructuring
- **Slow mode** (:math:`\tau_3` ~ 10-1000 s, :math:`\alpha_3` ~ 0.3-0.5): Network-scale reorganization, aging

Hierarchical Microstructure Interpretation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Many complex fluids have structure at multiple length scales:

::

   Length scale →
   ┌──────────────────────────────────────────────────┐
   │ Primary         Aggregates       Network         │
   │ particles    →  of particles  →  structure       │
   │ (λ_1, fast)      (λ_2, medium)     (λ_3, slow)      │
   └──────────────────────────────────────────────────┘

Each level contributes to mechanical properties differently:

- **Primary particles**: Fast kinetics, weak memory (:math:`\alpha \to 1`)
- **Aggregates**: Intermediate kinetics, moderate memory
- **Network**: Slow kinetics, strong memory (:math:`\alpha \to 0`)

The element stresses add to give the macroscopic response.

Mode Selection Guidelines
~~~~~~~~~~~~~~~~~~~~~~~~~

**How many modes N?**

1. **Start with N=2** and check improvement with N=3
2. **Use time-domain data**: Count distinct recovery timescales
3. **Frequency-domain data** below yield do not constrain the structure orders
   (no plastic flow), so use start-up or LAOS transients
4. :math:`\beta` **rule from ML-IKH**: :math:`N \sim (1/\beta)^2` where :math:`\beta` is stretch exponent

**When to use shared vs per-mode** :math:`\alpha` **?**

.. list-table::
   :widths: 40 30 30
   :header-rows: 1

   * - Observation
     - Recommendation
     - Rationale
   * - All modes show similar power-law tails
     - shared_alpha=True
     - Universal memory mechanism
   * - Fast modes recover exponentially, slow modes show power-law
     - shared_alpha=False
     - Different physics at each scale


Mathematical Formulation
------------------------

State Vector Structure
~~~~~~~~~~~~~~~~~~~~~~

For FMLIKH with N modes:

.. code-block:: text

   y = [σ, A, λ_1, λ_2, ..., λ_N]

   Dimension: 2 + N
   ─────────────────
   y[0]     = σ     : deviatoric stress [Pa]
   y[1]     = A     : backstress internal variable [-]
   y[2:2+N] = λ_i   : structure parameters for modes 1...N [-]

Plus N **history buffers** for fractional derivatives:

.. code-block:: text

   λ_history_i = [λ_i^{n-N_h+1}, ..., λ_i^{n-1}, λ_i^n]  # Shape: (n_history, N)

Yield Stress Formulation
~~~~~~~~~~~~~~~~~~~~~~~~

**Per-element yield stress:**

.. math::

   \sigma_{y,i} = (\sigma_{y,0} + \Delta\sigma_y \lambda_i)/N

Each element has its own yield surface; ``sigma_y0`` and ``delta_sigma_y`` are shared.
There are no mode weights, and the moduli :math:`G_i` do not depend on structure.

Per-Mode Evolution Equations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each structural mode evolves via fractional kinetics:

.. math::

   D_t^{\alpha_i}\lambda_i=t_0^{1-\alpha_i}[(1-\lambda_i)/\tau_{thix}-\Gamma\lambda_i|\dot\gamma^p_i|]

The fractional derivative is computed via the general-grid L1 scheme of
:doc:`fikh` with mode-specific history buffers; ``tau_thix`` and ``Gamma`` are
shared by the modes.

Stress and Backstress
~~~~~~~~~~~~~~~~~~~~~

The stress and backstress follow standard FIKH equations:

**Stress evolution:**

.. math::

   \frac{d\sigma}{dt} = G(\dot{\gamma} - \dot{\gamma}^p) - \frac{G}{\eta}\sigma

**Backstress evolution:**

.. math::

   \frac{dA}{dt} = \dot{\gamma}^p - q|A|^{m-1}A|\dot{\gamma}^p|

**Plastic flow rate:**

.. math::

   \dot{\gamma}^p_i = \frac{\langle |\sigma_i - C_i A_i| - \sigma_{y,i} \rangle}{\mu_p/N} \cdot \text{sign}(\sigma_i - C_i A_i)

Steady-State Analysis
~~~~~~~~~~~~~~~~~~~~~

At steady state (D\ :math:`^{\alpha \lambda}` = 0 for constant :math:`\lambda`):

.. math::

   \lambda_{ss} = \frac{1}{1 + \Gamma \tau_{thix} |\dot{\gamma}|}

The flow curve adds the steady stresses of the :math:`N` elements:

.. math::

   \sigma_{ss} = \sigma_{y,0} + \Delta\sigma_y \lambda_{ss}
   + \sum_{i=1}^{N} (C_i/\gamma_{dyn,i})^{1/m}
   + (\eta_\infty + \mu_p)\,|\dot{\gamma}|

``sigma_y0``, ``delta_sigma_y`` and ``mu_p`` (and ``Q_iso`` with isotropic hardening)
describe the whole material: each of the :math:`N` elements carries :math:`1/N` of
them, so the yield stress does not depend on the number of modes. With thermal
coupling each element has its own temperature, with ``rho_cp`` and ``h`` split the
same way.

**Note**: Steady-state flow curve is independent of :math:`\alpha_i` (fractional effects
only appear in transients).


Governing Equations
-------------------

The implemented system is :math:`N` independent FIKH elements. For element :math:`i`:

**Stress evolution:**

.. math::

   \frac{d\sigma_i}{dt} = G_i(\dot{\gamma} - \dot{\gamma}^p_i) - \frac{G_i}{\eta_i}\sigma_i

**Backstress evolution:**

.. math::

   \frac{dA_i}{dt} = \dot{\gamma}^p_i - q_i|A_i|^{m-1}A_i|\dot{\gamma}^p_i|

**Fractional structure evolution:**

.. math::

   D_t^{\alpha_i}\lambda_i=t_0^{1-\alpha_i}[(1-\lambda_i)/\tau_{thix}-\Gamma\lambda_i|\dot\gamma^p_i|]

**Yield stress:**

.. math::

   \sigma_{y,i} = (\sigma_{y,0} + \Delta\sigma_y \lambda_i)/N

**Plastic flow rate:**

.. math::

   \dot{\gamma}^p_i = \frac{\langle |\sigma_i - C_i A_i| - \sigma_{y,i} \rangle}{\mu_p/N} \cdot \text{sign}(\sigma_i - C_i A_i)

**Total stress:** :math:`\sigma = \sum_i \sigma_i + \eta_\infty \dot{\gamma}`


What You Can Learn
------------------

Parameter Interpretation
~~~~~~~~~~~~~~~~~~~~~~~~

**Per-Mode Maxwell Times** :math:`\eta_i/G_i` **:**

- Span the characteristic relaxation times for different structural levels
- Logarithmic distribution typical: :math:`\tau_1 < \tau_2 < \ldots < \tau_N`
- :math:`\tau_{\max}/\tau_{\min}` ratio indicates breadth of timescale distribution
- Compare to experimental timescales to ensure adequate coverage

**Mode stiffness** :math:`G_i` **:**

- The implementation has no mode weights; :math:`G_i` (with :math:`\eta_i`, :math:`C_i`)
  sets what each element contributes

**Fractional Orders** :math:`\alpha_i` **(per-mode):**

- :math:`\alpha_i \to 1`: Mode i behaves like exponential (Markovian)
- :math:`\alpha_i < 0.5`: Mode i has strong memory (glassy)
- Typically: :math:`\alpha` decreases with increasing :math:`\tau` (slow modes are more glassy)

**Breakdown Coefficient** :math:`\Gamma` **(shared):**

- High :math:`\Gamma`: structure breaks easily under shear
- Low :math:`\Gamma`: structure is shear-resistant
- Critical shear rate: :math:`\dot{\gamma}_{\text{crit}} = 1/(\Gamma \cdot \tau_{\text{thix}})`

Material Classification
~~~~~~~~~~~~~~~~~~~~~~~

.. list-table:: FMLIKH Material Classification
   :header-rows: 1
   :widths: 25 20 25 30

   * - Parameter Pattern
     - Behavior
     - Typical Materials
     - Recommendations
   * - N=2, :math:`\alpha` shared :math:`\approx 0.6`
     - Simple hierarchical
     - Bidisperse colloids
     - Good starting point
   * - N=3, :math:`\alpha` shared :math:`\approx 0.5`
     - Complex hierarchical
     - Waxy crude oils
     - Standard FMLIKH
   * - N=3, :math:`\alpha_i` decreasing
     - Scale-dependent memory
     - Aging glasses, cements
     - Use per-mode :math:`\alpha`
   * - N=2, :math:`\alpha_1 \approx 0.9`, :math:`\alpha_2 \approx 0.4`
     - Fast exponential + slow glassy
     - Soft glasses
     - Per-mode :math:`\alpha` critical


Industrial Applications
-----------------------

Complex Waxy Crude Oils
~~~~~~~~~~~~~~~~~~~~~~~

Waxy crude oils with broad crystal size distributions and hierarchical
structure benefit from FMLIKH's dual-spectrum approach:

**Mode assignment:**

.. code-block:: python

   from rheojax.models.fikh import FMLIKH

   # 3-mode model for complex waxy crude
   model = FMLIKH(n_modes=3, shared_alpha=True, include_thermal=True)

   # Structure kinetics and yield are shared by all modes
   model.parameters.set_value("tau_thix", 10.0)
   model.parameters.set_value("Gamma", 1.0)
   model.parameters.set_value("alpha_structure", 0.55)

   # Modes differ in stiffness and Maxwell viscosity (index 0..2):
   # primary crystal contacts (fast), clusters (medium), network (slow)
   for i, (G, eta) in enumerate([(2e3, 2e3), (1e3, 1e5), (5e2, 1e7)]):
       model.parameters.set_value(f"G_{i}", G)
       model.parameters.set_value(f"eta_{i}", eta)

**Pipeline restart implications:**

- Mode 1 recovers quickly; initial startup feasible
- Mode 3 recovers slowly; full gelation takes hours
- Fractional kinetics: restart pressure grows as power-law of rest time

Hierarchical Colloidal Gels
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Colloidal gels with particles aggregating at multiple scales:

**Per-mode** :math:`\alpha` **recommended** when bond energies vary with scale:

.. code-block:: python

   # Per-mode α for scale-dependent memory
   model = FMLIKH(n_modes=3, shared_alpha=False)

   # Fast mode: weak van der Waals (nearly exponential)
   model.parameters.set_value("alpha_0", 0.85)

   # Medium mode: moderate attraction
   model.parameters.set_value("alpha_1", 0.6)

   # Slow mode: strong covalent/depletion (glassy)
   model.parameters.set_value("alpha_2", 0.4)

   # tau_thix and Gamma are shared by all modes

Cement and Concrete Pastes
~~~~~~~~~~~~~~~~~~~~~~~~~~

Cement hydration creates hierarchical structure with different aging dynamics:

- **C-S-H gel**: Fast formation, moderate memory
- **Ettringite**: Medium timescale, structure-dependent
- **Portlandite network**: Slow formation, strong aging (low :math:`\alpha`)

**Application**: Predicting workability loss during placement.


Parameters
----------

Global Parameters
~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 15 12 15 15 43
   :header-rows: 1

   * - Parameter
     - Default
     - Bounds
     - Units
     - Description
   * - ``m``
     - 1.0
     - (0.5, 3)
     - —
     - AF recovery exponent
   * - ``sigma_y0``
     - 10
     - (0, :math:`10^9`)
     - Pa
     - Minimal yield stress (all modes destructured)
   * - ``delta_sigma_y``
     - 50
     - (0, :math:`10^9`)
     - Pa
     - Total structural yield contribution
   * - ``tau_thix``
     - 1.0
     - (:math:`10^{-6}`, :math:`10^{12}`)
     - s
     - Structure rebuilding time
   * - ``Gamma``
     - 0.5
     - (0, :math:`10^4`)
     - —
     - Structure breakdown coefficient
   * - ``eta_inf``
     - 0.1
     - (0, :math:`10^9`)
     - Pa·s
     - High-shear (solvent) viscosity
   * - ``mu_p``
     - :math:`10^{-3}`
     - (:math:`10^{-9}`, :math:`10^3`)
     - Pa·s
     - Plastic viscosity (Perzyna)

With ``include_thermal=True`` (the default) the thermal parameters of :doc:`fikh` are
also present.

Shared Fractional Order (``shared_alpha=True``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 15 12 15 15 43
   :header-rows: 1

   * - Parameter
     - Default
     - Bounds
     - Units
     - Description
   * - ``alpha_structure``
     - 0.5
     - (0.0, 1.0)
     - —
     - Shared fractional order for all modes (practical range: 0.05–0.99)

Per-Mode Parameters
~~~~~~~~~~~~~~~~~~~

For each mode i = 0, 1, ..., N-1:

.. list-table::
   :widths: 18 12 15 12 43
   :header-rows: 1

   * - Parameter
     - Default
     - Bounds
     - Units
     - Description
   * - ``G_i``
     - :math:`10^3 / 10^i`
     - (10\ :math:`^{-3}`, :math:`10^9`)
     - Pa
     - Shear modulus for mode i
   * - ``eta_i``
     - :math:`10^6 / 10^i`
     - (10\ :math:`^{-3}`, :math:`10^{12}`)
     - Pa·s
     - Viscosity for mode i
   * - ``C_i``
     - :math:`5 \times 10^2 / 10^i`
     - (0, :math:`10^9`)
     - Pa
     - Kinematic hardening modulus for mode i
   * - ``gamma_dyn_i``
     - 1.0
     - (0, :math:`10^4`)
     - —
     - Dynamic recovery parameter for mode i
   * - ``alpha_i``
     - 0.5
     - (0.0, 1.0)
     - —
     - Per-mode fractional order (only if ``shared_alpha=False``; practical range: 0.05–0.99)

**Note**: The global parameters ``tau_thix``, ``Gamma``, and ``alpha_structure`` (when
``shared_alpha=True``) are shared across all modes and are NOT per-mode parameters.


Fitting Guidance
----------------

Choosing Number of Modes
~~~~~~~~~~~~~~~~~~~~~~~~

1. **Start with N=2** and check if fit improves significantly with N=3
2. **Use AIC/BIC** for model selection (same approach as ML-IKH)
3. **Match experimental timescales**: Ensure :math:`\tau_min` < t_exp,min and :math:`\tau_max` > t_exp,max
4. **Typical**: N=2-4 sufficient for most materials

**Rule of thumb for combined** :math:`\beta and \alpha` **effects:**

If stretched exponential fit gives :math:`\beta_eff` < 0.5, you may need either:

- Higher N with shared :math:`\alpha \approx \beta_eff`
- Lower N with per-mode :math:`\alpha_i < \beta_eff` for slow modes

Shared vs Per-Mode :math:`\alpha` Selection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Criterion
     - Recommendation
   * - Simple system, similar bonds at all scales
     - ``shared_alpha=True``
   * - Hierarchical with different bond physics
     - ``shared_alpha=False``
   * - Limited data, need parsimony
     - ``shared_alpha=True``
   * - Rich data, need flexibility
     - ``shared_alpha=False``
   * - Fast modes exponential, slow modes glassy
     - ``shared_alpha=False`` with :math:`\alpha_1 > \alpha_2 > ... > \alpha_N`

Initializing Parameters
~~~~~~~~~~~~~~~~~~~~~~~

**Timescale initialization.** Modes differ in their Maxwell relaxation time
:math:`\eta_i/G_i`; the structure kinetics (``tau_thix``, ``Gamma``) are shared.

.. code-block:: python

   import numpy as np

   # Logarithmic distribution of Maxwell times spanning the experimental window
   n_modes = 3
   tau_min, tau_max = 0.1, 100.0
   tau_values = np.logspace(np.log10(tau_min), np.log10(tau_max), n_modes)

   for i, tau in enumerate(tau_values):  # modes are indexed 0..N-1
       G_i = 1e3 / n_modes
       model.parameters.set_value(f"G_{i}", G_i)
       model.parameters.set_value(f"eta_{i}", G_i * tau)

**Stiffness initialization:** equal :math:`G_i` as a starting point, as above.
There are no separate mode weights; the stiffness :math:`G_i` plays that role.

**Per-mode** :math:`\alpha` **initialization (if used):**

.. code-block:: python

   # Decreasing α with increasing timescale (typical pattern)
   alpha_values = [0.8, 0.6, 0.4]  # Fast → slow modes

   # model must have been built with FMLIKH(n_modes=3, shared_alpha=False)
   for i, alpha in enumerate(alpha_values):
       model.parameters.set_value(f"alpha_{i}", alpha)

Sequential Fitting Strategy
~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Stage 1: Flow curve (steady state)**

Fit global parameters (:math:`\sigma_{y0}, \Delta\sigma_y, \eta_\infty`) and the product
:math:`\Gamma \tau_{\text{thix}}`:

.. code-block:: python

   modal = [f"{k}_{i}" for i in range(model.n_modes)
            for k in ("G", "C", "gamma_dyn", "eta")]
   orders = [n for n in model.parameters.keys() if n.startswith("alpha_")]

   for name in modal + orders + ["mu_p"]:
       model.parameters.fix(name)
   model.fit(gamma_dot, sigma_ss, test_mode='flow_curve')

**Stage 2: Startup transients (** :math:`\alpha` **matters)**

Free the elastic and fractional parameters:

.. code-block:: python

   for name in modal + orders:
       if not name.startswith("eta_"):
           model.parameters.unfix(name)
   model.fit(t_startup, sigma_startup, test_mode='startup',
             strain=gamma_dot_0 * t_startup)  # gamma_dot_0: imposed rate

**Stage 3: Stress relaxation (all parameters free)**

.. code-block:: python

   for name in model.parameters.keys():
       model.parameters.unfix(name)
   model.fit(t_relax, sigma_relax, test_mode='relaxation',
             sigma_0=sigma_0)  # sigma_0: stress right after the step

Troubleshooting
~~~~~~~~~~~~~~~

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Issue
     - Solution
   * - Modes collapse to same :math:`\tau`
     - Use logarithmic initialization; add separation constraint
   * - A mode's :math:`G_i` runs to a bound
     - Check data spans all timescales; consider reducing N
   * - Per-mode :math:`\alpha` all similar
     - Switch to ``shared_alpha=True``
   * - Slow convergence
     - Fix :math:`\alpha` values first; fit kinetic params only
   * - Memory overflow
     - Reduce n_history; use ``shared_alpha=True``


Parameter Estimation Methods
----------------------------

Mode Number Selection (AIC/BIC)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Same approach as ML-IKH:

.. code-block:: python

   def compute_aic_bic(model, X, y_data):
       """Compute AIC and BIC for fitted model."""
       y_pred = model.predict(X)
       n = len(y_data)
       k = sum(not model.parameters[name].fixed for name in model.parameters.keys())

       rss = np.sum((y_data - y_pred)**2)
       sigma2 = rss / n
       log_likelihood = -n/2 * (np.log(2*np.pi*sigma2) + 1)

       aic = 2*k - 2*log_likelihood
       bic = k*np.log(n) - 2*log_likelihood

       return aic, bic

   # Compare models
   for n_modes in [2, 3, 4]:
       for shared in [True, False]:
           model = FMLIKH(n_modes=n_modes, shared_alpha=shared)
           model.fit(X, y)
           aic, bic = compute_aic_bic(model, X, y)
           print(f"N={n_modes}, shared={shared}: AIC={aic:.1f}, BIC={bic:.1f}")

Bayesian Inference
~~~~~~~~~~~~~~~~~~

For uncertainty quantification:

.. code-block:: python

   from rheojax.models.fikh import FMLIKH

   model = FMLIKH(n_modes=3, shared_alpha=True)

   # Point estimate first
   model.fit(X, y, test_mode='startup')

   # Bayesian inference
   result = model.fit_bayesian(
       X, y,
       num_warmup=1500,      # More for multi-mode
       num_samples=3000,
       num_chains=4,
       seed=42
   )

   # Check per-mode convergence
   for i in range(3):
       print(f"Mode {i}:")
       print(f"  G_{i}: {result.posterior_samples[f'G_{i}'].mean():.2f}")
       print(f"  eta_{i}: {result.posterior_samples[f'eta_{i}'].mean():.2f}")


Numerical Implementation
------------------------

Multi-Mode History Buffer Management
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

FMLIKH maintains N separate history buffers for the L1 scheme:

.. code-block:: text

   λ_histories = [
       [λ_1^{n-N_h+1}, ..., λ_1^n],  # Mode 1 history
       [λ_2^{n-N_h+1}, ..., λ_2^n],  # Mode 2 history
       ...
       [λ_N^{n-N_h+1}, ..., λ_N^n],  # Mode N history
   ]
   Shape: (N, n_history)

**Memory scaling**: :math:`O(N \times n_{\text{history}}) \approx O(N \times 100\text{--}500)` bytes per state

JAX vmap Parallelization
~~~~~~~~~~~~~~~~~~~~~~~~

The N fractional derivatives are computed in parallel via JAX vmap:

.. code-block:: python

   @jax.jit
   def compute_all_mode_derivatives(lam_histories, dt, alpha, b_coeffs):
       """Vectorized fractional derivative over all modes."""
       # vmap over mode dimension
       return jax.vmap(
           lambda hist: caputo_derivative_l1(hist, dt, alpha, b_coeffs)
       )(lam_histories)

This provides near-linear scaling with N on both CPU and GPU.

Precompilation
~~~~~~~~~~~~~~

For production runs:

.. code-block:: python

   # Trigger JIT compilation
   compile_time = model.precompile()
   print(f"FMLIKH (N={model.n_modes}) compiled in {compile_time:.1f}s")


Usage Examples
--------------

Basic Initialization
~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rheojax.models.fikh import FMLIKH

   # 3-mode model with shared α
   model = FMLIKH(n_modes=3, shared_alpha=True)

   # Yield stresses are whole-material values; structure kinetics are common to all modes
   model.parameters.set_value("sigma_y0", 20.0)
   model.parameters.set_value("delta_sigma_y", 60.0)
   model.parameters.set_value("tau_thix", 10.0)
   model.parameters.set_value("Gamma", 0.5)
   model.parameters.set_value("alpha_structure", 0.55)

   # Set per-mode parameters: stiffness and Maxwell time eta_i / G_i
   timescales = [1.0, 10.0, 100.0]
   stiffness = [200.0, 300.0, 500.0]

   for i, (tau, G) in enumerate(zip(timescales, stiffness)):
       model.parameters.set_value(f"G_{i}", G)
       model.parameters.set_value(f"eta_{i}", G * tau)

Per-Mode :math:`\alpha` Setup
~~~~~~~~~~~~~~~~

.. code-block:: python

   # Model with per-mode fractional orders
   model = FMLIKH(n_modes=3, shared_alpha=False)

   # Fast mode: nearly exponential
   model.parameters.set_value("alpha_0", 0.85)

   # Medium mode: moderate memory
   model.parameters.set_value("alpha_1", 0.6)

   # Slow mode: strong memory (glassy)
   model.parameters.set_value("alpha_2", 0.35)

Prediction
~~~~~~~~~~

.. code-block:: python

   import numpy as np

   # Flow curve
   gamma_dot = np.logspace(-2, 2, 50)
   sigma_flow = model.predict(gamma_dot, test_mode='flow_curve')

   # Startup
   t = np.linspace(0, 50, 500)
   sigma_startup = model.predict(t, test_mode='startup', strain=1.0 * t)

   # Relaxation
   sigma_relax = model.predict(t, test_mode='relaxation', sigma_0=100.0)

Fitting
~~~~~~~

.. code-block:: python

   # Fit to startup data
   strain = 1.0 * t  # imposed strain history (here a rate of 1/s)
   model.fit(t, stress_data, test_mode='startup', strain=strain)

   # Bayesian inference
   result = model.fit_bayesian(
       t, stress_data,
       test_mode='startup',
       strain=strain,
       num_warmup=1000,
       num_samples=2000,
       num_chains=4
   )

   # Extract mode information
   mode_info = model.get_mode_info()
   print(mode_info)

Comparing Mode Effects
~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import matplotlib.pyplot as plt

   t = np.linspace(0, 100, 500)

   plt.figure(figsize=(10, 4))

   # Compare N=2 vs N=3 modes
   for n_modes in [2, 3]:
       model = FMLIKH(n_modes=n_modes, shared_alpha=True)
       model.parameters.set_value("alpha_structure", 0.5)

       # Logarithmic Maxwell-time distribution, eta_i = G_i * tau_i
       taus = np.logspace(0, 2, n_modes)
       for i, tau in enumerate(taus):
           model.parameters.set_value(f"G_{i}", 1e3 / n_modes)
           model.parameters.set_value(f"eta_{i}", 1e3 / n_modes * tau)

       sigma = model.predict(t, test_mode='relaxation', sigma_0=100.0)
       plt.plot(t, sigma, label=f'N = {n_modes}')

   plt.xlabel('Time [s]')
   plt.ylabel('Stress [Pa]')
   plt.legend()
   plt.title('FMLIKH: Effect of Number of Modes')


Relation to FIKH
----------------

FMLIKH with N=1 is equivalent to FIKH:

.. code-block:: python

   # These are equivalent:
   model_fikh = FIKH(alpha_structure=0.6)
   model_fmlikh = FMLIKH(n_modes=1, shared_alpha=True)
   model_fmlikh.parameters.set_value("alpha_structure", 0.6)
   # mode 0 carries the elastic/hardening parameters
   for name in ("G", "eta", "C", "gamma_dyn"):
       model_fmlikh.parameters.set_value(
           f"{name}_0", model_fikh.parameters.get_value(name)
       )

**Parameter mapping:**

- ``sigma_y0`` (FMLIKH) :math:`\leftrightarrow` ``sigma_y0`` (FIKH)
- ``delta_sigma_y`` (FMLIKH) :math:`\leftrightarrow` ``delta_sigma_y`` (FIKH)
- ``alpha_structure`` (shared) :math:`\leftrightarrow` ``alpha_structure`` (FIKH)
- ``tau_thix``, ``Gamma``, ``m``, ``eta_inf``, ``mu_p`` :math:`\leftrightarrow` the same names in FIKH
- ``G_0``, ``eta_0``, ``C_0``, ``gamma_dyn_0`` :math:`\leftrightarrow` ``G``, ``eta``, ``C``, ``gamma_dyn``
- there are no mode weights ``w_i``

**When to use which:**

- **FIKH**: Single structural population with power-law memory
- **FMLIKH**: Hierarchical structure with multiple populations


Limitations and Considerations
------------------------------

**Computational cost:**

- N modes require N history buffers: :math:`O(N \times n_{\text{history}})` memory
- Fractional derivatives computed per mode: :math:`O(N \times n_{\text{history}})` per step
- With JAX vmap: near-linear scaling, but still more expensive than ML-IKH

**Parameter identifiability:**

- Per-mode :math:`\alpha` with similar timescales can be poorly identified
- Use shared :math:`\alpha` when per-mode :math:`\alpha` values are similar

**Physical interpretation:**

- Mode assignment to specific microstructural features requires independent evidence
- The multi-mode fractional decomposition is mathematical; physical correspondence
  should be validated experimentally


References
----------

**FIKH Foundation:**

See :doc:`fikh` references [1-10] for fractional calculus and IKH background.

**Multi-Mode Extensions:**

.. [11] Wei, Y., Solomon, M. J., and Larson, R. G. (2018). "A multimode structural
   kinetics constitutive equation for the transient rheology of thixotropic
   elasto-viscoplastic fluids." *J. Rheol.*, 62(1), 321-342.
   DOI: `10.1122/1.4996752 <https://doi.org/10.1122/1.4996752>`_
   :download:`PDF <../../../reference/wei_solomon_larson_2018_multimode_ikh.pdf>`

.. [12] Fielding, S. M., Sollich, P., and Cates, M. E. (2000). "Aging and rheology
   in soft materials." *J. Rheol.*, 44(2), 323-369.
   https://doi.org/10.1122/1.551088

**Stretched Exponentials:**

.. [13] Kohlrausch, R. (1854). "Theorie des elektrischen Rückstandes in der
   Leidener Flasche." *Ann. Phys.*, 167(2), 179-214.
   https://doi.org/10.1002/andp.18541670203

.. [14] Williams, G. and Watts, D. C. (1970). "Non-symmetrical dielectric relaxation
   behaviour arising from a simple empirical decay function." *Trans. Faraday Soc.*,
   66, 80-85.
   https://doi.org/10.1039/tf9706600080


See Also
--------

- :doc:`fikh` — Single-mode fractional IKH (FMLIKH with N=1)
- :doc:`../ikh/ml_ikh` — Integer-order multi-mode IKH
- :doc:`../ikh/mikh` — Single-mode integer-order IKH (:math:`\alpha` = 1 limit)
- :doc:`../sgr/index` — Soft Glassy Rheology (alternative for aging systems)
