.. _model-tnt-stretch-creation:

===========================================================
TNT Stretch-Creation (Enhanced Reformation) — Handbook
===========================================================

.. contents:: Table of Contents
   :local:
   :depth: 3

Quick Reference
===============

.. list-table::
   :widths: 25 75
   :header-rows: 0

   * - **Use when:**
     - Networks where bond creation rate depends on chain stretch (strain-enhanced crosslinking, stretch-activated association)
   * - **Parameters:**
     - 4 parameters: :math:`G` (Pa), :math:`\tau_b` (s), :math:`\kappa` (creation enhancement factor, dimensionless 0-5), :math:`\eta_s` (Pa·s)
   * - **Key equation:**
     - Creation rate: :math:`k_{on}(S) = \frac{1}{\tau_b} \left(1 + \kappa \left(\sqrt{\text{tr}(S)/3} - 1\right)\right)`
   * - **Test modes:**
     - All 6: FLOW_CURVE, OSCILLATION, STARTUP, RELAXATION, CREEP, LAOS
   * - **Material examples:**
     - Strain-crystallizing rubbers, mechanophore-activated networks, adaptive polymers
   * - **Key characteristics:**
     - Strain hardening through enhanced crosslink formation, positive feedback under extension

Notation Guide
==============

.. list-table::
   :widths: 20 30 50
   :header-rows: 1

   * - Symbol
     - Units
     - Meaning
   * - :math:`S`
     - dimensionless
     - Dimensionless conformation tensor (second moment)
   * - :math:`G`
     - Pa
     - Plateau modulus (network elasticity)
   * - :math:`\tau_b`
     - s
     - Breakage timescale (bond lifetime at equilibrium)
   * - :math:`\kappa`
     - dimensionless
     - Creation enhancement factor (0-5 typical range)
   * - :math:`k_{on}(S)`
     - s⁻¹
     - Stretch-dependent bond creation rate
   * - :math:`k_{off}`
     - s⁻¹
     - Bond breakage rate (constant, :math:`1/\tau_b`)
   * - :math:`\text{tr}(S)`
     - dimensionless
     - Trace of conformation tensor (mean-square chain stretch)
   * - :math:`\eta_s`
     - Pa·s
     - Solvent viscosity (Newtonian background)
   * - :math:`\kappa_{flow}`
     - s⁻¹
     - Velocity gradient tensor
   * - :math:`D`
     - s⁻¹
     - Rate-of-strain tensor (symmetric part of :math:`\kappa_{flow}`)
   * - :math:`\sigma`
     - Pa
     - Cauchy stress tensor
   * - :math:`I`
     - dimensionless
     - Identity tensor

Overview
========

The Stretch-Creation variant of the Tanaka-Edwards transient network model introduces a positive feedback mechanism between chain stretch and bond formation rate. Unlike the base model where creation and breakage rates are constant, this variant recognizes that some polymer networks form new crosslinks more readily when chains are already extended.

Physical Motivation
-------------------

Several physical systems exhibit strain-enhanced crosslinking:

1. **Strain crystallization in natural rubber**: Stretched polymer chains align and crystallize, creating additional physical crosslinks. This is the classic mechanism responsible for the remarkable strength and toughness of natural rubber.

2. **Mechanophore-activated networks**: Chemical groups that become reactive when subjected to mechanical force. Chain extension activates binding sites that were previously inaccessible.

3. **Stretch-induced gelation**: Some polymer solutions gel more rapidly under extension as chain stretching promotes intermolecular contacts and association. (The model captures the faster association, not a sol-gel transition.)

4. **Adaptive hydrogels**: Biomimetic networks where mechanical loading triggers crosslink formation, similar to biological tissue remodeling.

Distinction from Elastic Stiffening
------------------------------------

The stretch-creation mechanism is fundamentally different from FENE-like elastic stiffening:

- **FENE models**: Chain force increases nonlinearly with extension due to finite extensibility (elastic stiffening)
- **Stretch-creation**: Number of crosslinks increases with extension (kinetic stiffening)

Both lead to strain hardening, but through different mechanisms. The stretch-creation variant can be combined with FENE to capture both effects simultaneously.

Positive Feedback and Stability
--------------------------------

The coupling :math:`k_{on} \propto (1 + \kappa(\sqrt{\text{tr}(S)/3} - 1))` creates positive feedback:

1. External force stretches chains → :math:`\text{tr}(S)` increases
2. Enhanced creation rate → more crosslinks form
3. More crosslinks → higher stress under same strain
4. Can lead to further stretching if load-controlled

This positive feedback is stabilized by:

- Constant breakage rate :math:`k_{off} = 1/\tau_b`
- Flow-induced relaxation (advection, rotation)
- Finite :math:`\kappa` values prevent runaway

The balance between enhanced creation and constant breakage sets the steady-state network structure.

Physical Foundations
====================

Stretch-Activated Association
------------------------------

The core physical idea is that bond formation probability increases with chain extension. Several microscopic mechanisms can lead to this behavior:

**Entropy-driven exposure**: Coiled chains hide binding sites; stretching exposes them.

**Alignment-induced association**: Extended chains align parallel to each other, promoting intermolecular contacts and hydrogen bonding or van der Waals attraction.

**Force-activated chemistry**: Mechanical force lowers activation barriers for certain chemical reactions (mechanophore activation).

The mean-field coupling :math:`k_{on} \propto 1 + \kappa(\sqrt{\text{tr}(S)/3} - 1)` assumes that bond creation rate varies with the average root-mean-square chain stretch. More sophisticated treatments could use the full distribution of chain stretches, but the mean-field approximation captures the essential physics.

Strain Crystallization Physics
-------------------------------

Natural rubber's exceptional mechanical properties arise from strain-induced crystallization. At rest, polymer chains are amorphous. Under extension:

1. Chains align along the stretching direction
2. Aligned segments pack into crystalline lamellae
3. Crystallites act as additional physical crosslinks
4. Network modulus increases dramatically

Flory (1947) first recognized this mechanism. The stretch-creation variant phenomenologically captures this effect through :math:`\kappa > 0`.

Mechanophore Networks
---------------------

Modern mechanochemistry enables design of polymers with force-sensitive chemical groups (mechanophores). Examples include:

- Spiropyran that isomerizes under tension
- Cyclobutane rings that open to form reactive radicals
- Hidden thiols that become exposed for disulfide exchange

These systems can be engineered so that chain extension activates crosslinking chemistry, directly realizing the stretch-creation coupling.

Mean-Field Coupling Assumption
-------------------------------

The model assumes all chains see the same average stretch :math:`\text{tr}(S)/3`. In reality:

- Chain length polydispersity creates distribution of stretches
- Network heterogeneity (defects, entanglements) causes local variations
- Flow history affects different chain populations differently

Despite these simplifications, the mean-field coupling :math:`\kappa(\sqrt{\text{tr}(S)/3} - 1)` provides a tractable framework that captures qualitative behavior and can guide experimental design.

Stability and Bounds
---------------------

The linear coupling :math:`k_{on} = (1/\tau_b)(1 + \kappa(\sqrt{\text{tr}(S)/3} - 1))` has no built-in saturation. For very large :math:`\kappa` or :math:`\text{tr}(S)`, the creation rate can become arbitrarily large, potentially leading to numerical instability or unphysical predictions.

Practical considerations:

- :math:`\kappa \leq 2` for most fits (mild to moderate enhancement)
- :math:`\kappa > 5` may require additional damping or saturation terms
- Ensure steady-state solutions exist (balance with breakage)
- For extreme extensions, combine with FENE to bound :math:`\text{tr}(S)`

Governing Equations
===================

Modified Conformation Tensor Evolution
---------------------------------------

The key modification is the stretch-dependent creation rate:

.. math::

   k_{on}(S) = \frac{1}{\tau_b} \left(1 + \kappa \left(\sqrt{\text{tr}(S)/3} - 1\right)\right)

The conformation tensor :math:`S` evolves according to:

.. math::

   \frac{dS}{dt} = \kappa_{flow} \cdot S + S \cdot \kappa_{flow}^T + k_{on}(S) I - k_{off} S

where :math:`k_{off} = 1/\tau_b`. At rest :math:`\text{tr}(I) = 3`, so :math:`k_{on} = k_{off}` and :math:`S = I` is an equilibrium for every :math:`\kappa`.

Constitutive Equation (Stress)
-------------------------------

The stress tensor is the sum of network and solvent contributions:

.. math::

   \sigma = G(S - I) + 2 \eta_s D

where:

- :math:`G(S - I)` is the elastic network stress (deformation from equilibrium)
- :math:`2\eta_s D` is the Newtonian solvent stress

The modulus :math:`G` is constant (linear elasticity of Gaussian chains). Nonlinearity enters through the evolution of :math:`S`.

Steady Shear Flow
-----------------

For steady simple shear :math:`\dot{\gamma}`, the velocity gradient is:

.. math::

   \kappa_{flow} = \begin{pmatrix} 0 & \dot{\gamma} & 0 \\ 0 & 0 & 0 \\ 0 & 0 & 0 \end{pmatrix}

At steady state, :math:`dS/dt = 0`. With :math:`\text{Wi} = \dot{\gamma}\tau_b` and :math:`\lambda = \sqrt{\text{tr}(S)/3}`:

.. math::

   S_{yy} = S_{zz} = 1 + \kappa(\lambda - 1), \quad S_{xy} = \text{Wi}\, S_{yy}, \quad S_{xx} = S_{yy} (1 + 2\,\text{Wi}^2)

so that :math:`\lambda^2 = a\,(1 + \kappa(\lambda - 1))` with :math:`a = 1 + 2\,\text{Wi}^2/3`, and

.. math::

   \lambda = \frac{a\kappa + \sqrt{a^2\kappa^2 + 4a(1 - \kappa)}}{2}

The shear stress is:

.. math::

   \sigma_{xy} = G S_{xy} + \eta_s \dot{\gamma}

For :math:`\kappa = 0` this reduces to the base model's analytical solution.

For :math:`\kappa > 0`, the solution exhibits strain hardening: :math:`\sigma_{xy}` increases more steeply with :math:`\dot{\gamma}` compared to :math:`\kappa = 0`.

Small Amplitude Oscillatory Shear (SAOS)
-----------------------------------------

For linearized perturbations around equilibrium :math:`S = I + \epsilon e^{i\omega t}`, the stretch-creation correction :math:`\kappa(\sqrt{\text{tr}(S)/3} - 1)` is second-order in :math:`\epsilon` and does not affect the linear viscoelastic response.

Thus, the complex modulus for SAOS is identical to the base model:

.. math::

   G^* = G' + iG'' = G \frac{i\omega\tau_b}{1 + i\omega\tau_b}

.. math::

   G' = G \frac{(\omega\tau_b)^2}{1 + (\omega\tau_b)^2}

.. math::

   G'' = G \frac{\omega\tau_b}{1 + (\omega\tau_b)^2}

This is a single Maxwell element. The stretch-creation mechanism is invisible in the linear regime.

Startup of Steady Shear
------------------------

Starting from rest (:math:`S(0) = I`), apply :math:`\dot{\gamma}` and integrate:

.. math::

   \frac{dS}{dt} = \kappa_{flow} \cdot S + S \cdot \kappa_{flow}^T + k_{on}(S) I - \frac{1}{\tau_b} S

The stress :math:`\sigma_{xy}(t) = G S_{xy}(t) + \eta_s \dot{\gamma}` rises monotonically to the steady-state value: there is no overshoot for any :math:`\kappa \geq 0`. Larger :math:`\kappa` raises the steady-state value.

Stress Relaxation After Cessation
----------------------------------

After stopping flow from steady state, the conformation tensor relaxes:

.. math::

   \frac{dS}{dt} = k_{on}(S) I - \frac{1}{\tau_b} S

The creation term is isotropic, so the shear component obeys :math:`dS_{xy}/dt = -S_{xy}/\tau_b` and the shear stress relaxes as a single exponential, :math:`\exp(-t/\tau_b)`, for every :math:`\kappa`. Only the normal components feel the coupling through :math:`\text{tr}(S)`.

Creep and Recovery
------------------

Under constant stress :math:`\sigma_0`, the conformation tensor evolves with :math:`\kappa_{flow} = \dot{\gamma}(t) e_x \otimes e_y`, where :math:`\dot{\gamma}(t)` is the instantaneous shear rate determined by:

.. math::

   \sigma_0 = G S_{xy}(t) + \eta_s \dot{\gamma}(t)

This is a differential-algebraic system. The stretch-creation coupling modifies the creep compliance curve, especially at long times where steady-state network structure affects terminal flow rate.

Large Amplitude Oscillatory Shear (LAOS)
-----------------------------------------

Under :math:`\gamma(t) = \gamma_0 \sin(\omega t)`, the conformation tensor and stress evolve according to the full nonlinear ODE. The stretch-creation mechanism generates higher harmonics in the stress response.

The third harmonic :math:`I_3/I_1` is enhanced by :math:`\kappa` since strain-induced creation amplifies the stress at large instantaneous strain.

Parameter Table
===============

.. list-table::
   :widths: 15 15 20 15 35
   :header-rows: 1

   * - Parameter
     - Symbol
     - Default
     - Bounds
     - Description
   * - Modulus
     - :math:`G`
     - 1000 Pa
     - (1, 10⁸) Pa
     - Plateau modulus (network elasticity)
   * - Breakage time
     - :math:`\tau_b`
     - 1.0 s
     - (10⁻⁶, 10⁴) s
     - Characteristic bond lifetime at equilibrium
   * - Creation enhancement
     - :math:`\kappa`
     - 0.5
     - (0.0, 5.0)
     - Stretch-creation coupling strength (dimensionless)
   * - Solvent viscosity
     - :math:`\eta_s`
     - 0.0 Pa·s
     - (0.0, 10⁴) Pa·s
     - Newtonian background viscosity

Parameter Interpretation
========================

Plateau Modulus :math:`G`
--------------------------

- Directly measurable from :math:`G'` at high frequencies (above :math:`1/\tau_b`)
- Related to network strand density: :math:`G = \nu k_B T` where :math:`\nu` is number density of elastically active strands
- Typical range: 100 Pa (weak gels) to 1 MPa (elastomers)

Breakage Timescale :math:`\tau_b`
----------------------------------

- Sets the characteristic relaxation time in the linear regime
- Inverse of the peak in :math:`G''(\omega)`
- For physical networks: microseconds to hours depending on bond energy
- For chemical networks with dynamic covalent bonds: seconds to days

Creation Enhancement :math:`\kappa`
------------------------------------

This is the key parameter that distinguishes the stretch-creation variant.

**Physical interpretation**: Fractional increase in creation rate per unit excess chain stretch.

- :math:`\kappa = 0`: No stretch-creation coupling (base Tanaka-Edwards)
- :math:`\kappa = 0.1 - 0.5`: Mild enhancement, subtle strain hardening
- :math:`\kappa = 1 - 2`: Moderate enhancement, noticeable strain stiffening
- :math:`\kappa > 2`: Strong coupling, pronounced strain hardening and flow instability

**Typical values**:

- Strain-crystallizing rubber: :math:`\kappa \sim 0.5 - 1.5`
- Mechanophore networks: :math:`\kappa \sim 0.2 - 1.0` (depends on activation force)
- Stretch-promoted association: :math:`\kappa \sim 1 - 3`

**Fitting strategy**: Start with :math:`\kappa = 0` (base model), fit SAOS to get :math:`G, \tau_b`. Then fit nonlinear startup or flow curve with :math:`\kappa > 0` as the only free parameter.

Solvent Viscosity :math:`\eta_s`
---------------------------------

- Often negligible for polymer melts (:math:`\eta_s = 0`)
- Important for solutions and gels (can dominate at high shear rates)
- Sets Newtonian plateau at high :math:`\dot{\gamma}` (above network relaxation)

Validity and Assumptions
=========================

Assumptions
-----------

1. **Gaussian chain statistics**: No finite extensibility (chains can stretch indefinitely). Combine with FENE variant if chains approach full extension.

2. **Mean-field stretch coupling**: All chains see average :math:`\text{tr}(S)/3`. Ignores distribution of chain extensions.

3. **Linear coupling**: :math:`k_{on} \propto (1 + \kappa(\sqrt{\text{tr}(S)/3} - 1))` is the simplest functional form. Real systems may saturate at large stretch.

4. **Affine deformation**: Chains deform with the continuum (no slip, no reptation). Valid for well-crosslinked networks.

5. **Single relaxation time**: All bonds have the same lifetime :math:`\tau_b`. Polydispersity would require spectrum of :math:`\tau_b`.

6. **Incompressibility**: Trace of stress is determined by pressure (not modeled). Only deviatoric stresses matter.

Validity Regime
---------------

The stretch-creation model is physically justified when:

- Bond formation rate increases measurably with chain extension (mechanophore activation, strain crystallization)
- Network is well-connected (percolated, no dangling ends)
- Deformations are not so large that chains reach full extension (:math:`\text{tr}(S) \ll b^2` where :math:`b` is Kuhn length)
- Timescales are slow enough that local equilibration is faster than bond dynamics

Breakdown Scenarios
-------------------

The model breaks down when:

1. **Extreme extension**: :math:`\text{tr}(S) \to b^2` (Kuhn length). Need FENE correction.

2. **Runaway instability**: If :math:`\kappa` is too large, positive feedback can cause numerical blow-up. Watch for :math:`\text{tr}(S) \to \infty`.

3. **High frequency**: Entanglements or glassy modes faster than :math:`1/\tau_b` are not captured.

4. **Nonaffine deformation**: Loosely crosslinked gels or near gelation point may exhibit nonaffine rearrangements.

5. **Saturation neglected**: Real :math:`k_{on}(S)` likely saturates at large stretch. Linear coupling is first-order approximation.

Regimes and Behavior
====================

Linear Viscoelastic Regime
---------------------------

For :math:`\gamma_0 \ll 1` or :math:`\omega\tau_b \gg 1`:

- :math:`G', G''` identical to base model (single Maxwell element)
- :math:`\kappa` is invisible (second-order in strain)
- Crossover frequency :math:`\omega_c = 1/\tau_b`

**Key point**: SAOS alone cannot determine :math:`\kappa`. Need nonlinear tests.

Moderate Strain Regime
-----------------------

For :math:`\gamma_0 \sim 0.1 - 1` or :math:`\text{Wi} = \dot{\gamma}\tau_b \sim 1`:

- Stress begins to exceed linear prediction
- Strain hardening becomes measurable
- :math:`\kappa` controls magnitude of enhancement
- Startup stress rises to a higher steady value (no overshoot)

**Signature**: Flow curve :math:`\sigma(\dot{\gamma})` curves upward relative to base model.

Large Strain Regime
--------------------

For :math:`\gamma_0 > 1` or :math:`\text{Wi} > 1`:

- Significant additional stress from enhanced crosslinking
- :math:`\text{tr}(S)` can be much larger than 3
- Positive feedback becomes strong (creation accelerates)
- Risk of numerical issues if :math:`\kappa` too large

**Behavior**: Stress can increase superlinearly with strain, resembling strain hardening in filled rubbers.

Startup Transients
------------------

Upon imposing :math:`\dot{\gamma}`:

1. **Initial loading** (:math:`t \ll \tau_b`): Elastic response, :math:`S` grows affinely
2. **Network build-up** (:math:`t \sim \tau_b`): Competition between stretching and breakage, enhanced by :math:`\kappa > 0`
3. **Steady state** (:math:`t \gg \tau_b`): Stress approaches its steady value from below (no overshoot)

Larger :math:`\kappa` raises the steady-state stress.

Steady-State Flow
-----------------

At :math:`t \to \infty`, the network reaches a balance between stretch-enhanced creation and constant breakage.

- Low :math:`\text{Wi}`: Newtonian-like (:math:`\sigma \propto \dot{\gamma}`)
- High :math:`\text{Wi}`: Shear thickening (:math:`\sigma \propto \dot{\gamma}^{3}` for any :math:`\kappa > 0`)

The flow curve :math:`\sigma_{xy}(\dot{\gamma})` is steeper than the base model, indicating enhanced resistance to flow due to more crosslinks forming under deformation.

What You Can Learn
==================

From SAOS Data
--------------

- **Plateau modulus** :math:`G` from high-frequency :math:`G'`
- **Relaxation time** :math:`\tau_b` from :math:`G''` peak or crossover
- **Solvent viscosity** :math:`\eta_s` from high-frequency :math:`G''` tail

**Cannot determine** :math:`\kappa` from SAOS alone (linear regime insensitive to stretch-creation coupling).

From Startup Shear
------------------

- **Stress level at long times** sensitive to :math:`\kappa`
- **Approach to steady state** modified by creation enhancement (monotonic)
- Compare to base model (:math:`\kappa = 0`) to isolate effect

**Strategy**: Fit base model to SAOS, then fit startup with :math:`\kappa` as single free parameter.

From Flow Curves
----------------

- **Strain hardening exponent** reflects :math:`\kappa` magnitude
- **High-rate plateau** (if present) from :math:`\eta_s`
- **Curvature** in log-log plot indicates nonlinear creation kinetics

**Diagnosis**: Upward curvature in :math:`\sigma(\dot{\gamma})` suggests stretch-creation coupling.

From Creep/Recovery
-------------------

- **Steady-state compliance** affected by :math:`\kappa` through modified network structure
- **Recovery shape** nonexponential due to stretch-dependent bond creation
- **Permanent strain** (if any) indicates irreversible bond rearrangement

From LAOS
---------

- **Higher harmonics** :math:`I_3/I_1, I_5/I_1` enhanced by :math:`\kappa`
- **Pipkin diagram** shows expanded nonlinear region compared to base model
- **Lissajous curves** more elliptical (strain stiffening)

Experimental Design
===================

Recommended Test Sequence
--------------------------

1. **SAOS** (0.001 - 100 rad/s): Determine :math:`G, \tau_b, \eta_s` with base model (:math:`\kappa = 0`)

2. **Startup shear** (3-5 rates spanning :math:`\text{Wi} = 0.1 - 10`): Measure the stress growth, compare to base model

3. **Steady flow curve** (logarithmic spacing, :math:`\dot{\gamma} = 0.001 - 100` s⁻¹): Quantify strain hardening

4. **LAOS** (2-3 strains :math:`\gamma_0 = 0.1, 0.5, 2.0` at :math:`\omega = 1/\tau_b`): Check nonlinear signatures

5. **Creep and recovery** (optional): Validate time-dependent predictions

Sample Preparation
------------------

- Ensure network is fully formed and equilibrated before testing
- Avoid pre-shear that might change network structure (unless studying thixotropy)
- Temperature control critical (affects :math:`\tau_b` exponentially via Arrhenius)

Control Samples
---------------

To isolate the stretch-creation effect:

- **Chemically crosslinked network** (no bond dynamics): Should show only elastic response
- **Base transient network** (no mechanophore or strain-crystallization): Compare :math:`\kappa = 0` prediction

Avoiding Artifacts
------------------

- **Wall slip**: Use serrated geometries or small gaps
- **Edge fracture**: Stay below critical strain (~100-300% for elastomers)
- **Strain crystallization melting**: Keep temperature above crystalline melting point unless studying that effect
- **Shear heating**: Use small gaps and low frequencies for viscous samples

Data Quality Checks
-------------------

- SAOS: :math:`G', G''` must satisfy Kramers-Kronig relations
- Startup: Repeatability across cycles (network should be reversible)
- Flow curve: No hysteresis between up and down sweeps (unless thixotropic)
- LAOS: Fourier spectrum should decay monotonically with harmonic number

Computational Implementation
=============================

Numerical Considerations
------------------------

The stretch-creation variant requires ODE integration for all test modes except SAOS (which is analytical). Key challenges:

1. **Nonlinear coupling**: :math:`\text{tr}(S)` couples all components
2. **Positive feedback**: Large :math:`\kappa` can cause stiffness in ODE
3. **Steady-state root-finding**: Implicit equations for flow curve
4. **JIT compilation**: JAX automates differentiation for gradients

Recommended Solver Settings
----------------------------

- **ODE solver**: Dormand-Prince 4(5) adaptive Runge-Kutta (dopri5)
- **Absolute tolerance**: :math:`10^{-8}` for stress, :math:`10^{-6}` for :math:`S` components
- **Relative tolerance**: :math:`10^{-6}`
- **Maximum step**: :math:`0.1 \tau_b` to resolve fast transients

For large :math:`\kappa` (:math:`> 2`), may need:

- Stricter tolerances (:math:`10^{-10}` absolute)
- Implicit solver (BDF) instead of explicit RK
- Smaller maximum step (:math:`0.01 \tau_b`)

JIT Compilation with JAX
-------------------------

The ODE right-hand side :math:`dS/dt` is JIT-compiled for efficiency:

.. code-block:: python

   @jax.jit
   def ode_rhs(S, kappa_flow, kappa, tau_b):
       stretch = jnp.sqrt(jnp.trace(S) / 3.0)
       k_on = jnp.maximum(1.0 + kappa * (stretch - 1.0), 0.0) / tau_b
       return (jnp.dot(kappa_flow, S) + jnp.dot(S, kappa_flow.T)
               + k_on * jnp.eye(3) - S / tau_b)

JAX automatically differentiates this for use in NLSQ fitting (Jacobian-based optimization).

Steady-State Root Finding
--------------------------

For the flow curve, :math:`dS/dt = 0` has the closed-form solution given above:

.. code-block:: python

   def solve_steady_state(gamma_dot, kappa, G, tau_b, eta_s):
       Wi = tau_b * gamma_dot
       a = 1.0 + 2.0 * Wi**2 / 3.0
       stretch = 0.5 * (a * kappa + jnp.sqrt((a * kappa)**2 + 4.0 * a * (1.0 - kappa)))
       S_yy = 1.0 + kappa * (stretch - 1.0)
       return G * Wi * S_yy + eta_s * gamma_dot

Vectorization for Efficiency
-----------------------------

When predicting over arrays of :math:`\dot{\gamma}` or :math:`\omega`, use `jax.vmap`:

.. code-block:: python

   predict_single = lambda gamma_dot: solve_steady_state(gamma_dot, kappa, G, tau_b, eta_s)
   predict_vectorized = jax.vmap(predict_single)
   sigma_array = predict_vectorized(gamma_dot_array)

This compiles to parallel execution on GPU/TPU.

Handling Numerical Instability
-------------------------------

If :math:`\text{tr}(S) \to \infty` (runaway creation):

1. **Reduce** :math:`\kappa`: Likely unphysical value
2. **Add saturation**: Modify :math:`k_{on}` to plateau at large stretch
3. **Combine with FENE**: Bound chain extension
4. **Check initial conditions**: Ensure :math:`S(0) = I` for rest

Typical symptom: Solver fails with "maximum iterations exceeded" or NaN in stress.

Fitting Guidance
================

Hierarchical Fitting Strategy
------------------------------

**Step 1: Linear viscoelasticity (SAOS)**

Fit base model (:math:`\kappa = 0`) to determine:

- :math:`G` from plateau :math:`G'`
- :math:`\tau_b` from crossover frequency
- :math:`\eta_s` from high-frequency :math:`G''`

**Step 2: Nonlinear startup (validate base)**

Predict startup with :math:`\kappa = 0`, check agreement with data. If the stress is under-predicted, proceed to Step 3.

**Step 3: Fit** :math:`\kappa` **from startup or flow curve**

With :math:`G, \tau_b, \eta_s` fixed, optimize :math:`\kappa` to match:

- Startup stress growth
- Flow curve curvature at high :math:`\text{Wi}`

**Step 4: Joint refinement (optional)**

Re-optimize all 4 parameters simultaneously on combined SAOS + startup + flow data.

Parameter Bounds
----------------

.. list-table::
   :widths: 20 40 40
   :header-rows: 1

   * - Parameter
     - Typical Range
     - Fitting Bounds
   * - :math:`G`
     - 100 - 10⁶ Pa
     - (1, 10⁸) Pa
   * - :math:`\tau_b`
     - 0.001 - 1000 s
     - (10⁻⁶, 10⁴) s
   * - :math:`\kappa`
     - 0.0 - 2.0
     - (0.0, 5.0)
   * - :math:`\eta_s`
     - 0 - 1000 Pa·s
     - (0, 10⁴) Pa·s

Common Pitfalls
---------------

1. **Overfitting** :math:`\kappa`: Without SAOS constraint, can fit noise. Always anchor with linear data first.

2. **Confusing** :math:`\kappa` **with FENE**: Both cause strain hardening. Check if hardening appears in extension (FENE) vs creation rate (stretch-creation).

3. **Ignoring** :math:`\eta_s`: High-rate plateau mistaken for creation effect. Fit solvent viscosity separately.

4. **Too large** :math:`\kappa`: Values above 3-5 often unphysical, may cause numerical issues.

5. **Wrong initial guess**: Root-finding for steady state needs reasonable :math:`S` initial guess, especially large :math:`\kappa`.

Optimization Settings (NLSQ)
-----------------------------

RheoJAX uses NLSQ (JAX-accelerated Levenberg-Marquardt):

.. code-block:: python

   result = model.fit(
       data,
       test_mode='startup',
       gamma_dot=1.0,
       max_iter=5000,
   )

For stretch-creation variant:

- Increase `max_iter` to 5000-10000 if :math:`\kappa > 1`
- Monitor residuals: should decrease monotonically

If fit fails to converge:

- Check data quality (noise, outliers)
- Reduce number of free parameters (fix :math:`\eta_s = 0` if applicable)
- Try different initial guess for :math:`\kappa` (e.g., 0.1, 0.5, 1.0)

Diagnostics
-----------

After fitting, check:

1. **Residual plot**: Should be random scatter, no systematic trends
2. **Predicted vs observed**: :math:`R^2 > 0.95` for good fit
3. **Parameter uncertainties**: Bootstrap or Bayesian inference
4. **Cross-validation**: Predict held-out test (e.g., different :math:`\dot{\gamma}`)

Physical sanity:

- :math:`G` within expected range for material class
- :math:`\tau_b` consistent with bond energy (Arrhenius check)
- :math:`\kappa` positive (creation enhances with stretch)

Usage Examples
==============

Basic Usage
-----------

.. code-block:: python

   from rheojax.models import TNTSingleMode
   from rheojax.core import RheoData
   import numpy as np

   # Create model with stretch-creation breakage
   model = TNTSingleMode(breakage="stretch_creation")

   # Load experimental data (startup shear)
   t = np.linspace(0, 10, 200)  # seconds
   sigma_exp = load_experimental_stress(t)  # Pa

   data = RheoData(x=t, y=sigma_exp, initial_test_mode='startup')

   # Fit model
   result = model.fit(data, gamma_dot=1.0)  # shear rate in s^-1

   # Inspect fitted parameters
   print(f"G = {model.G:.2e} Pa")
   print(f"tau_b = {model.tau_b:.3f} s")
   print(f"kappa = {model.parameters.get_value('kappa'):.3f}")
   print(f"eta_s = {model.eta_s:.2e} Pa·s")

   # Predict and plot
   sigma_pred = model.predict(t, test_mode='startup', gamma_dot=1.0)

   import matplotlib.pyplot as plt
   plt.plot(t, sigma_exp, 'o', label='Data')
   plt.plot(t, sigma_pred, '-', label='Fit')
   plt.xlabel('Time (s)')
   plt.ylabel('Stress (Pa)')
   plt.legend()
   plt.show()

SAOS Prediction
---------------

.. code-block:: python

   # Small amplitude oscillatory shear
   omega = np.logspace(-2, 2, 50)  # rad/s

   # Set parameters manually or from previous fit
   model.parameters.set_value('G', 1000.0)      # Pa
   model.parameters.set_value('tau_b', 1.0)     # s
   model.parameters.set_value('kappa', 0.5)     # dimensionless
   model.parameters.set_value('eta_s', 0.0)     # Pa·s

   # Predict complex modulus (kappa has no effect in linear regime)
   G_complex = model.predict(omega, test_mode='oscillation')

   G_prime = G_complex.real
   G_double_prime = G_complex.imag

   plt.loglog(omega, G_prime, label="G'")
   plt.loglog(omega, G_double_prime, label='G"')
   plt.xlabel('Frequency (rad/s)')
   plt.ylabel('Modulus (Pa)')
   plt.legend()
   plt.show()

Flow Curve Prediction
---------------------

.. code-block:: python

   # Steady shear flow
   gamma_dot = np.logspace(-2, 2, 50)  # s^-1

   # Predict steady-state stress
   sigma = model.predict(gamma_dot, test_mode='flow_curve')
   kappa = model.parameters.get_value('kappa')

   plt.loglog(gamma_dot, sigma)
   plt.xlabel('Shear rate (1/s)')
   plt.ylabel('Stress (Pa)')
   plt.title(f'Flow curve (kappa = {kappa:.2f})')
   plt.show()

   # Compare with base model (kappa = 0)
   model_base = TNTSingleMode(breakage="constant")
   for name in ['G', 'tau_b', 'eta_s']:
       model_base.parameters.set_value(name, model.parameters.get_value(name))

   sigma_base = model_base.predict(gamma_dot, test_mode='flow_curve')

   plt.loglog(gamma_dot, sigma, label=f'Stretch-creation (κ={kappa:.2f})')
   plt.loglog(gamma_dot, sigma_base, '--', label='Base (κ=0)')
   plt.xlabel('Shear rate (1/s)')
   plt.ylabel('Stress (Pa)')
   plt.legend()
   plt.show()

Comparing Variants
------------------

.. code-block:: python

   # Create three models: base, Bell, stretch-creation
   model_base = TNTSingleMode(breakage="constant")
   model_bell = TNTSingleMode(breakage="bell")
   model_stretch = TNTSingleMode(breakage="stretch_creation")

   # Set common parameters
   for m in [model_base, model_bell, model_stretch]:
       m.parameters.set_value('G', 1000.0)
       m.parameters.set_value('tau_b', 1.0)
       m.parameters.set_value('eta_s', 0.0)

   # Variant-specific parameters
   model_bell.parameters.set_value('nu', 1.0)        # force sensitivity
   model_stretch.parameters.set_value('kappa', 1.0)  # dimensionless

   # Predict startup
   t = np.linspace(0, 5, 200)
   gamma_dot = 1.0

   sigma_base = model_base.predict(t, test_mode='startup', gamma_dot=gamma_dot)
   sigma_bell = model_bell.predict(t, test_mode='startup', gamma_dot=gamma_dot)
   sigma_stretch = model_stretch.predict(t, test_mode='startup', gamma_dot=gamma_dot)

   plt.plot(t, sigma_base, label='Base')
   plt.plot(t, sigma_bell, label='Bell (force-sensitive)')
   plt.plot(t, sigma_stretch, label='Stretch-creation')
   plt.xlabel('Time (s)')
   plt.ylabel('Stress (Pa)')
   plt.title('Startup comparison')
   plt.legend()
   plt.show()

Composition with FENE
---------------------

.. code-block:: python

   # Combine stretch-creation with FENE (bounded extensibility)
   from rheojax.models import TNTSingleMode

   model = TNTSingleMode(breakage="stretch_creation", stress_type="fene")

   # Set FENE parameter (finite extensibility)
   model.parameters.set_value('L_max', 10.0)  # Maximum stretch ratio

   # Set stretch-creation parameter
   model.parameters.set_value('kappa', 1.5)

   # Other parameters
   model.parameters.set_value('G', 5000.0)
   model.parameters.set_value('tau_b', 0.5)
   model.parameters.set_value('eta_s', 0.0)

   # Predict large-strain startup
   t = np.linspace(0, 3, 300)
   gamma_dot = 5.0  # high rate

   sigma = model.predict(t, test_mode='startup', gamma_dot=gamma_dot)

   plt.plot(t, sigma)
   plt.xlabel('Time (s)')
   plt.ylabel('Stress (Pa)')
   plt.title('Stretch-creation + FENE')
   plt.show()

   # The FENE term prevents S from diverging at large strain
   # The kappa term enhances stress buildup during extension

Bayesian Inference
------------------

.. code-block:: python

   from rheojax.pipeline import BayesianPipeline

   # Load data (startup arrays from Basic Usage)
   t = np.linspace(0, 10, 200)
   data = RheoData(x=t, y=sigma_exp, initial_test_mode='startup')

   # Create pipeline
   pipeline = BayesianPipeline(data=data)
   model = TNTSingleMode(breakage="stretch_creation")

   # Fit with NLSQ first (warm-start)
   pipeline.fit_nlsq(model, gamma_dot=1.0)

   # Run Bayesian inference (NUTS sampler)
   pipeline.fit_bayesian(
       num_warmup=1000,
       num_samples=2000,
       num_chains=4,
   )

   # Plot posterior distributions
   pipeline.plot_pair()      # Pairwise correlations
   pipeline.plot_forest()    # Credible intervals
   pipeline.plot_trace()     # MCMC chains

   # Extract credible intervals
   bayes_result = model.get_bayesian_result()
   intervals = model.get_credible_intervals(
       bayes_result.posterior_samples,
       credibility=0.95
   )

   print("95% Credible Intervals:")
   for param, (low, high) in intervals.items():
       print(f"  {param}: [{low:.3e}, {high:.3e}]")

Composition with Other Variants
================================

The stretch-creation variant can be combined with other TNT variants to capture multiple physical effects simultaneously.

With Bell Breakage (Force-Activated Breakage)
----------------------------------------------

Combining stretch-creation and Bell breakage models a network where both creation and destruction are stress-dependent:

.. code-block:: python

   # Not directly supported in single breakage parameter
   # Would require custom model combining both mechanisms
   # Physically: stress-activated breakage + stretch-activated creation

This combination is relevant for dual-responsive networks (e.g., mechanophore activation + mechano-sensitive degradation).

With FENE Elasticity (Finite Extensibility)
--------------------------------------------

As shown above, this is the recommended combination for large strains:

.. code-block:: python

   model = TNTSingleMode(breakage="stretch_creation", stress_type="fene")

- FENE bounds :math:`\text{tr}(S) < L_{\max}^2`, preventing divergence
- Stretch-creation enhances stress within that bound
- Captures both kinetic stiffening (creation) and elastic stiffening (FENE)

Multi-Mode Extension
--------------------

The stretch-creation mechanism can be extended to multi-mode models:

.. math::

   \sigma = \sum_{i=1}^N G_i (S_i - I) + 2\eta_s D

Each mode :math:`i` has its own :math:`\tau_{b,i}` and could have its own :math:`\kappa_i` if creation enhancement varies with timescale.

Typically, a single :math:`\kappa` is used (same mechanism across all modes).

Rheopecty: Anti-Thixotropic Behavior
=====================================

Rheopecty is the opposite of thixotropy: viscosity *increases* with time under shear, rather than decreasing. While thixotropic materials (modeled by DMT or fluidity kinetics) lose structure under flow, rheopectic materials *build* structure under deformation.

In the stretch-creation model, rheopecty arises naturally from the coupling between chain stretch and bond creation:

1. Flowing chains stretch, increasing :math:`\text{tr}(\mathbf{S})`
2. Enhanced trace increases the creation rate :math:`k_{on}(\mathbf{S})`
3. More bonds form, strengthening the network
4. The strengthened network resists flow more strongly

This constitutes a **positive feedback loop**: more flow leads to more stretch, which leads to more bonds, which leads to more resistance to flow. The material stiffens under sustained deformation rather than softening.

This is fundamentally different from thixotropic models (such as the DMT or fluidity frameworks) where shear *breaks* structure. In the stretch-creation framework, shear *builds* structure. The two behaviors correspond to opposite signs of the feedback between deformation and microstructural evolution:

- **Thixotropy** (negative feedback): shear destroys bonds, reducing viscosity, permitting more shear
- **Rheopecty** (positive feedback): shear stretches chains, creating more bonds, increasing viscosity, resisting further shear

Experimental systems that exhibit rheopectic or strain-building behavior include:

- **Strain-crystallizing rubbers** (polyisoprene under extension): Chain alignment promotes crystallite nucleation, creating additional physical crosslinks that stiffen the network.
- **Mechanophore-containing networks** (spiropyran-functionalized gels): Mechanical force activates latent reactive groups, forming new covalent or non-covalent bonds under deformation.
- **Peptide hydrogels with strain-activated hydrogen bonding**: Mechanical alignment of peptide fibers promotes inter-fiber hydrogen bonding, strengthening the gel under shear.

Physical Mechanisms for Stretch-Dependent Creation
===================================================

Several distinct physical mechanisms can lead to stretch-dependent bond creation, each corresponding to a different molecular-level process:

1. **Strain-induced crystallization.** Chain alignment promotes crystallite nucleation, and crystallites act as additional crosslinks. The crystal nucleation rate increases with chain orientation, which scales with :math:`\text{tr}(\mathbf{S}) - 3`. This is the dominant mechanism in natural rubber and other strain-crystallizing elastomers.

2. **Mechanochemical activation.** Mechanophore groups along the chain backbone activate under tension, exposing reactive sites that form new bonds. Well-known examples include spiropyran (which isomerizes to the reactive merocyanine form under force) and dioxetane (which cleaves to aldehyde fragments that can recombine). The activation rate depends on the force in the chain, which correlates with stretch.

3. **Proximity-enhanced association.** Chain stretch brings reactive end-groups or side-groups into closer proximity with potential binding partners, increasing the effective encounter rate. In a coiled conformation, reactive groups may be sterically shielded; extension exposes them and reduces the mean distance to neighboring chains.

4. **Alignment-enhanced bonding.** Pre-aligned chains have reduced conformational entropy cost for association, lowering the activation barrier for bond formation. Two parallel, extended chains can zip together more easily than two randomly coiled chains, because the entropic penalty for forming a contact is smaller when the chains are already aligned.

The parameter :math:`\kappa` captures the *net* effect of these mechanisms: :math:`\kappa > 0` means that stretch enhances creation, while :math:`\kappa = 0` recovers the base Tanaka-Edwards model with constant creation rate. The linear form :math:`k_{on} = (1/\tau_b)(1 + \kappa(\sqrt{\text{tr}(\mathbf{S})/3} - 1))` is the simplest phenomenological coupling; more detailed models could include saturation, activation thresholds, or distinct :math:`\kappa` values for different mechanisms.

Shear Thickening Transient
===========================

During startup flow at constant shear rate :math:`\dot{\gamma}`, the stretch-creation model predicts that the stress rises *faster* than the linear elastic prediction. This shear thickening transient is a direct consequence of the positive feedback between stretch and bond creation.

The physical sequence during startup is:

1. **Initial elastic loading**: At early times :math:`t \ll \tau_b`, the network deforms affinely and the stress grows linearly with strain: :math:`\sigma(t) \approx G \dot{\gamma} t`.

2. **Stretch enhancement activates**: As chains extend, :math:`\text{tr}(\mathbf{S})` exceeds 3, and the creation rate :math:`k_{on}` begins to increase above its equilibrium value :math:`1/\tau_b`.

3. **Network densification**: The enhanced creation rate produces more elastically active chains than the base model, so the effective modulus increases with time: :math:`G_{\text{eff}}(t) > G_0`.

4. **Super-linear stress growth**: The stress grows faster than the elastic prediction: :math:`\sigma(t) > G \dot{\gamma} t`, reflecting the increasing number of load-bearing chains.

5. **Enhanced steady state**: Eventually the system reaches a steady state where the enhanced creation rate balances the constant breakage rate, yielding a higher effective viscosity than the base Tanaka-Edwards model.

The steady-state stress satisfies:

.. math::

   \sigma_{\text{steady}}(\dot{\gamma}) > \sigma_{\text{TE}}(\dot{\gamma})

where :math:`\sigma_{\text{TE}}` is the base Tanaka-Edwards steady-state stress (with :math:`\kappa = 0`). The ratio :math:`\sigma_{\text{steady}} / \sigma_{\text{TE}}` increases with both :math:`\kappa` and the Weissenberg number :math:`\text{Wi} = \dot{\gamma} \tau_b`.

This startup behavior contrasts sharply with the Bell model, where startup shows a stress *overshoot*: the stress rises above the steady-state value and then relaxes back down. In the stretch-creation model, the stress rises monotonically to a steady state that is *higher* than the base model prediction, without overshooting.

Creep Hardening
============================

Under applied constant stress (creep), stretching raises the creation rate :math:`k_{on}`, the network stiffens and the strain rate :math:`\dot{\gamma}(t)` falls. The approach to its steady value is not always monotonic: at high stress the rate can dip below the steady value (by roughly 10 % in strong cases) and return.

The steady strain rate is *lower* than the Tanaka-Edwards prediction, reflecting the hardened network. The material does not arrest: the steady shear stress increases monotonically with :math:`\dot{\gamma}`, so every applied stress has a finite, non-zero steady shear rate.

This long-time behavior is the opposite of **creep rupture** seen in force-dependent breakage models (Bell), where the applied stress accelerates bond breakage and eventually leads to catastrophic flow. In the stretch-creation model, the applied stress *strengthens* the network rather than weakening it.

No Gelation in Shear Flow
=============================

The creation rate grows only linearly with the stretch :math:`\lambda = \sqrt{\text{tr}(\mathbf{S})/3}`,
so the model has a finite steady state at every finite shear rate and every :math:`\kappa \geq 0`:

.. math::

   \lambda = \frac{a\kappa + \sqrt{a^2\kappa^2 + 4a(1-\kappa)}}{2}, \qquad
   a = 1 + \frac{2}{3}\mathrm{Wi}^2

At high :math:`\mathrm{Wi}` and :math:`\kappa > 0` the network viscosity grows as
:math:`\tfrac{2}{3} G \tau_b \kappa^2 \mathrm{Wi}^2` (strong shear thickening), but there is no
critical rate or :math:`\kappa` for a sol-gel transition.

**Flow-induced gelation**, which this model does not capture in shear, is observed experimentally in several systems:

- **Wormlike micelle solutions at high shear rates**: Shear-induced structures (SIS) form above a critical shear rate, dramatically increasing viscosity and sometimes leading to flow instabilities.
- **Polymer solutions near the theta-point**: Flow-induced crystallization in polyethylene melts and solutions, where extensional flow promotes chain alignment and nucleation.
- **Associative polymer solutions under extensional flow**: Hydrophobically modified polymers can gel under extension as chain stretch exposes associating groups and promotes intermolecular bridging.

Failure Mode: Strong Thickening
================================

.. admonition:: Failure Mode

   **Mechanism:** Positive feedback between chain stretch and bond creation raises the network density as the shear rate increases.

   **Signature:** Viscosity that rises roughly as :math:`\dot{\gamma}^2` at high rates. Startup stress and creep rate still reach finite steady values.

   **Implication:** For data that show true flow-induced gelation (no steady state above a critical rate), this model is not adequate.

   **Numerical warning:** Large :math:`\kappa` values (typically :math:`\kappa > 3`) can cause ODE stiffness due to the rapidly increasing creation rate. This may require adaptive time stepping, implicit integrators (BDF methods), or reduced step sizes (:math:`\Delta t < 0.01 \tau_b`).

See Also
========

**TNT Shared Reference:**

- :doc:`tnt_protocols` --- Full protocol equations and numerical methods
- :doc:`tnt_knowledge_extraction` --- Model identification and fitting guidance

**TNT Base Model:**

- :ref:`model-tnt-tanaka-edwards` --- Base model (constant creation, :math:`\kappa = 0` limit)

**Opposite Physics --- Stress-Activated Destruction:**

- :ref:`model-tnt-bell` --- Force-dependent breakage (shear thinning vs shear thickening)
- :ref:`model-tnt-fene-p` --- Finite extensibility (elastic hardening vs kinetic hardening)

**Related TNT Variants:**

- :ref:`model-tnt-loop-bridge` --- Topology-dependent creation (loops to bridges)
- :ref:`model-tnt-multi-species` --- Multiple bond types (can include one stretch-enhanced species)

**External Thixotropic/Rheopectic Models:**

- :doc:`/models/fluidity/index` --- Tensorial EVP with thixotropic fluidity evolution
- :doc:`/models/dmt/index` --- Scalar structure parameter with thixotropic kinetics

API Reference
=============

Model Class
-----------

.. code-block:: python

   class TNTSingleMode(BaseModel):
       """
       Single-mode Tanaka-Edwards transient network model
       with stretch-creation variant.

       Parameters
       ----------
       breakage : str
           Breakage mechanism ("constant", "bell", "power_law", "stretch_creation")
       stress_type : str
           Stress formula ("linear", "fene")
       xi : float
           Gordon-Schowalter slip parameter

       Attributes
       ----------
       parameters : ParameterSet
           G (plateau modulus, Pa), tau_b (breakage timescale, s),
           eta_s (solvent viscosity, Pa·s) and, for stretch_creation,
           kappa (enhancement factor, 0-5)
       G, tau_b, eta_s : float
           Read-only parameter values
       """

Key Methods
-----------

.. code-block:: python

   def fit(X, y=None, *, test_mode=None, return_result=False, **kwargs):
       """
       Fit model to experimental data.

       Parameters
       ----------
       X : array_like or RheoData
           Independent variable, or data with initial_test_mode set
       **kwargs
           Protocol-specific parameters (gamma_dot, omega, etc.)

       Returns
       -------
       self, or FitResult if return_result=True
       """

   def predict(x: ArrayLike, test_mode: str, **kwargs) -> Array:
       """
       Predict rheological response.

       Parameters
       ----------
       x : array_like
           Independent variable (time, frequency, shear rate)
       test_mode : str
           Protocol ("startup", "oscillation", "flow_curve", etc.)
       **kwargs
           Protocol parameters (gamma_dot, gamma_0, omega, etc.)

       Returns
       -------
       y : Array
           Predicted response (stress, modulus, etc.)
       """

   def fit_bayesian(X, y=None, num_warmup=1000, num_samples=2000,
                    num_chains=4, **kwargs) -> BayesianResult:
       """
       Bayesian parameter inference using NUTS.

       Parameters
       ----------
       X : array_like or RheoData
           Independent variable, or data
       num_warmup : int
           NUTS warmup iterations
       num_samples : int
           Posterior samples per chain
       num_chains : int
           Number of MCMC chains

       Returns
       -------
       BayesianResult
           Posterior samples, diagnostics (R-hat, ESS)
       """

Supported Test Modes
--------------------

.. list-table::
   :widths: 30 70
   :header-rows: 1

   * - Test Mode
     - Description
   * - ``"oscillation"``
     - Small amplitude oscillatory shear (SAOS): :math:`G^*(\omega)`
   * - ``"flow_curve"``
     - Steady shear flow: :math:`\sigma(\dot{\gamma})`
   * - ``"startup"``
     - Startup of steady shear: :math:`\sigma(t)` at constant :math:`\dot{\gamma}`
   * - ``"relaxation"``
     - Stress relaxation after cessation: :math:`\sigma(t)`
   * - ``"creep"``
     - Creep under constant stress: :math:`\gamma(t)` at constant :math:`\sigma_0`
   * - ``"laos"``
     - Large amplitude oscillatory shear: :math:`\sigma(t)` at :math:`\gamma(t) = \gamma_0 \sin(\omega t)`

Parameter Access
----------------

.. code-block:: python

   # Get parameter value
   G_value = model.parameters.get_value('G')  # Pa

   # Set parameter value
   model.parameters.set_value('kappa', 1.0)

   # Get parameter bounds
   lower, upper = model.parameters['kappa'].bounds

   # Get all parameters as dict
   params = model.get_parameter_dict()

References
==========

Foundational Theory
-------------------

1. **Tanaka, F., & Edwards, S. F.** (1992). Viscoelastic properties of physically crosslinked networks. 1. Transient network theory. *Macromolecules*, 25(5), 1516-1523.
   https://doi.org/10.1021/ma00031a024

   - Original transient network theory (base model)

2. **Flory, P. J.** (1947). Thermodynamics of crystallization in high polymers. I. Crystallization induced by stretching. *Journal of Chemical Physics*, 15(6), 397-408.
   https://doi.org/10.1063/1.1746537

   - Classical theory of strain-induced crystallization

3. **James, H. M., & Guth, E.** (1943). Theory of the elastic properties of rubber. *Journal of Chemical Physics*, 11(10), 455-481.
   https://doi.org/10.1063/1.1723785

   - Non-Gaussian network theory (precursor to FENE)

Mechanophore and Adaptive Networks
-----------------------------------

4. **Vernerey, F. J., Long, R., & Brighenti, R.** (2017). A statistically-based continuum theory for polymers with transient networks. *Journal of the Mechanics and Physics of Solids*, 107, 1-20.
   https://doi.org/10.1016/j.jmps.2017.05.016

   - Modern continuum framework for adaptive networks

5. **Vernerey, F.J.** (2018). Transient response of nonlinear polymer networks: A kinetic theory. *Journal of the Mechanics and Physics of Solids*, 115, 230–247.
   DOI: `10.1016/j.jmps.2018.02.018 <https://doi.org/10.1016/j.jmps.2018.02.018>`_
   :download:`PDF <../../../reference/vernerey_2018_tnt_kinetic_theory.pdf>`

   - Kinetic theory for transient networks with nonlinear chain response

6. **Wagner, R.J., Hobbs, E., & Vernerey, F.J.** (2021). A network model of transient polymers: exploring the micromechanics of nonlinear viscoelasticity. *Soft Matter*, 17, 8742–8757.
   DOI: `10.1039/d1sm00753j <https://doi.org/10.1039/d1sm00753j>`_
   :download:`PDF <../../../reference/wagner_2021_tnt_network_model.pdf>`

   - Discrete network model validating continuum TNT predictions

7. **Wang, Q., Gossweiler, G. R., Craig, S. L., & Zhao, X.** (2014). Cephalopod-inspired design of electro-mechano-chemically responsive elastomers for on-demand fluorescent patterning. *Nature Communications*, 5, 4899.
   https://doi.org/10.1038/ncomms5899

   - Mechanophore-crosslinked elastomers (experimental)

8. **Creton, C.** (2017). 50th Anniversary Perspective: Networks and Gels: Soft but Dynamic and Tough. *Macromolecules*, 50(21), 8297-8316.
   https://doi.org/10.1021/acs.macromol.7b01698

   - Review of dynamic networks and toughening mechanisms

Strain Crystallization
----------------------

9. **Candau, N., Laghmach, R., Chazeau, L., Chenal, J.-M., Gauthier, C., Biben, T., & Munch, E.** (2014). Strain-induced crystallization of natural rubber and cross-link densities heterogeneities. *Macromolecules*, 47(16), 5815-5824.
   https://doi.org/10.1021/ma5006843

   - Modern experimental study of strain crystallization

10. **Tosaka, M.** (2007). Strain-induced crystallization of crosslinked natural rubber as revealed by X-ray diffraction using synchrotron radiation. *Polymer Journal*, 39(12), 1207-1220.
    https://doi.org/10.1295/polymj.PJ2007059

    - In-situ X-ray studies of crystallization kinetics

Numerical Methods
-----------------

11. **Hulsen, M. A., Fattal, R., & Kupferman, R.** (2005). Flow of viscoelastic fluids past a cylinder at high Weissenberg number: Stabilized simulations using matrix logarithms. *Journal of Non-Newtonian Fluid Mechanics*, 127(1), 27-39.
    https://doi.org/10.1016/j.jnnfm.2005.01.002

    - Numerical techniques for viscoelastic constitutive equations

12. **Owens, R. G., & Phillips, T. N.** (2002). *Computational Rheology*. Imperial College Press.
    ISBN: 978-1860941863

    - Comprehensive reference for solving rheological ODEs/PDEs

Related Experimental Techniques
--------------------------------

13. **Hyun, K., Wilhelm, M., Klein, C. O., Cho, K. S., Nam, J. G., Ahn, K. H., Lee, S. J., Ewoldt, R. H., & McKinley, G. H.** (2011). A review of nonlinear oscillatory shear tests: Analysis and application of large amplitude oscillatory shear (LAOS). *Progress in Polymer Science*, 36(12), 1697-1753.
    https://doi.org/10.1016/j.progpolymsci.2011.02.002

    - LAOS methodology for probing nonlinear response

14. **Negi, A. S., & Osuji, C. O.** (2009). New insights on fumed colloidal rheology--shear thickening and vorticity-aligned structures in flocculating dispersions. *Rheologica Acta*, 48(8), 871-881.
    https://doi.org/10.1007/s00397-008-0341-9

    - Flow-induced structure formation (related phenomenology)
