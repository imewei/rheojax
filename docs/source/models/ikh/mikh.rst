Maxwell-Isotropic-Kinematic Hardening (MIKH)
============================================

Quick Reference
---------------

- **Use when:** Thixotropic elasto-viscoplastic materials with stress overshoot, Bauschinger effect, thixotropic hysteresis

- **Parameters:** 11 (G, :math:`\eta`, C, :math:`\gamma_{\text{dyn}}`, m, :math:`\sigma_{y0}`, :math:`\Delta\sigma_y`, :math:`\tau_{\text{thix}}`, :math:`\Gamma`, :math:`\eta_\infty`, :math:`\mu_p`)

- **Key equation:** :math:`\frac{d\sigma}{dt} = G(\dot{\gamma} - \dot{\gamma}^p) - \frac{G}{\eta}\sigma` (Maxwell viscoelasticity with plasticity)

- **Test modes:** flow_curve, startup, relaxation, creep, oscillation, laos

- **Material examples:** Drilling fluids, greases, waxy crude oil, thixotropic cements, structured emulsions

.. currentmodule:: rheojax.models.ikh.mikh

.. autoclass:: MIKH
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
   * - :math:`\sigma`
     - Pa
     - Deviatoric stress (elasto-plastic component)
   * - :math:`\alpha`
     - Pa
     - Backstress (kinematic hardening variable)
   * - :math:`\lambda`
     - –
     - Structural parameter (0 = destructured, 1 = structured)
   * - :math:`\dot{\gamma}`
     - 1/s
     - Total shear rate
   * - :math:`\dot{\gamma}^p`
     - 1/s
     - Plastic shear rate
   * - :math:`\sigma_y`
     - Pa
     - Current yield stress (depends on :math:`\lambda`)
   * - :math:`\xi`
     - Pa
     - Relative stress (:math:`\xi = \sigma - \alpha`)


Overview
--------

The **MIKH** (Maxwell-Isotropic-Kinematic Hardening) model is a comprehensive
thixotropic elasto-viscoplastic constitutive equation developed by Dimitriou & McKinley (2014)
for complex fluids like waxy crude oil. It combines:

1. **Maxwell viscoelasticity**: Stress relaxation via :math:`\eta` (Maxwell viscosity)
2. **Kinematic hardening**: Backstress evolution (Armstrong-Frederick type)
3. **Isotropic hardening**: Yield stress evolution via structural parameter :math:`\lambda`
4. **Viscous background**: High-shear Newtonian contribution (:math:`\eta_\infty`)

The model captures:

- **Stress overshoot** in startup flow
- **Bauschinger effect** (easier reverse flow after forward loading)
- **Thixotropic loops** (history-dependent stress-strain curves)
- **Yield stress aging** (rest-time dependence)
- **Flow curve** with shear-thinning and yield stress


Theoretical Background
----------------------

Historical Context
~~~~~~~~~~~~~~~~~~

The MIKH model emerges from the synthesis of three traditionally separate fields:

1. **Classical Plasticity**: The theory of plastic deformation in metals, particularly
   the work of Prager and Armstrong-Frederick on kinematic hardening to capture the
   Bauschinger effect.

2. **Thixotropy**: The time-dependent rheology first systematically studied by
   Freundlich and colleagues in the 1920s-30s, formalized through structural kinetics
   approaches (Goodeve 1939, Moore 1959).

3. **Yield Stress Materials**: The Herschel-Bulkley framework and its extensions
   to time-dependent yield stress materials (de Souza Mendes & Thompson 2019).

The unification of these frameworks by Dimitriou & McKinley provides a thermodynamically
consistent model capable of describing the complex behavior of materials like waxy crude
oil, drilling muds, and structured colloidal suspensions.

Material Class: Thixotropic Elasto-Viscoplastic Fluids (TEvp)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

TEvp materials exhibit several characteristic behaviors:

**1. Yield Stress:** Below a critical stress :math:`\sigma_y`, the material responds elastically
(reversibly). Above :math:`\sigma_y`, plastic flow occurs irreversibly.

**2. Thixotropy:** The material's structure—and hence its properties—depend on
mechanical history. Under shear, microstructure breaks down (destructuring);
at rest, it recovers (restructuring). The structural parameter :math:`\lambda \in [0,\, 1]` tracks
this state:

- :math:`\lambda = 1`: Fully structured (maximum yield stress, maximum elasticity)
- :math:`\lambda = 0`: Fully destructured (minimum yield stress)

**3. Viscoelasticity:** Even in the elastic regime, the material exhibits stress
relaxation over time due to microstructural rearrangements.

**4. Kinematic Hardening:** Under cyclic loading, the material exhibits directional
memory—the Bauschinger effect. This is captured through the backstress :math:`\alpha`, which
shifts the yield surface in stress space.

Physical Interpretation of the Microstructure
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In waxy crude oils, the microstructure consists of:

- **Wax crystals** that form a space-spanning network below the gelation temperature
- **Inter-crystalline bonds** (van der Waals forces, crystal interlocking) that
  provide mechanical integrity
- **Continuous oil phase** that acts as the suspending medium

The structural parameter :math:`\lambda` represents the **fraction of intact inter-crystalline bonds**.
When sheared, bonds break (destructuring); at rest, thermal fluctuations allow
bonds to reform (restructuring). This microscopic picture motivates the kinetic
equations for the evolution of :math:`\lambda`.

For other TEvp materials:

- **Drilling fluids**: The parameter :math:`\lambda` represents the organization of clay platelets and polymer chains
- **Colloidal gels**: The parameter :math:`\lambda` represents the fraction of intact colloidal bonds
- **Greases**: The parameter :math:`\lambda` represents the organization of thickener fibers


Thermokinematic Memory (FIKH Framework)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The **Fractal IKH** framework (Geri et al. 2017) extends the MIKH model (the RheoJAX
``FIKH`` class is a different, *fractional* IKH model; see :doc:`../fikh/index`)
to account for temperature-dependent microstructure. This is critical for
materials like waxy crude oils where thermal history determines the precipitated
wax content.

**Effective Volume Fraction:**

The wax volume fraction depends on temperature history:

.. math::

   \phi(T) = \phi_{\max} \cdot f(\Delta T)

where :math:`\Delta T = T - T_{wax}` is the subcooling below the wax appearance
temperature. The function :math:`f(\Delta T)` captures the precipitation kinetics.

**Thermokinematic Memory:**

The material "remembers" its thermal history through:

1. The precipitated wax morphology (cooling rate affects crystal size/shape)
2. The equilibrium connectivity :math:`\xi_{eq}(T)` at each temperature
3. The effective volume fraction :math:`\phi(T)` determining available wax content

This leads to a modified structure evolution equation:

.. math::

   \frac{d\xi}{dt} = k_1(\xi_{eq} - \xi) - k_2 \xi |\dot{\gamma}^p|

where the equilibrium connectivity :math:`\xi_{eq}(T)` replaces the constant target value of 1.

**Parameter Scaling with Microstructure:**

In the FIKH framework, macroscopic parameters depend on both temperature (via :math:`\phi`)
and structure (via :math:`\xi`):

.. math::

   \mu_p(T, \xi) &= \mu_{p,\infty}(T) \cdot \left[1 - \frac{\xi}{\xi_c}\right]^{-[\eta]\phi} \\
   \sigma_y(\xi) &= \sigma_{y,0} + \Delta\sigma_y \cdot \xi^n \\
   C(\xi) &= C_0 \cdot \xi^p

where :math:`\xi_c` is the critical connectivity for jamming, :math:`[\eta]` is the
intrinsic viscosity, and :math:`n, p` are scaling exponents related to fractal dimension.


Fractal Microstructure Interpretation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The structure parameter :math:`\lambda` can be interpreted as the **normalized fractal connectivity**
:math:`\xi \in [0,\, 1]` of the microstructural network.

**Fractal Connectivity:**

In a fractal network (e.g., wax crystal aggregates), the connectivity :math:`\xi` represents
the fraction of intact bonds relative to a fully percolated network:

.. math::

   \xi = \frac{N_{bonds}}{N_{bonds,max}}

The fractal nature of colloidal aggregates leads to power-law scaling of mechanical
properties with connectivity:

- **Yield stress**: :math:`\sigma_y \propto \xi^n` with :math:`n \approx 2-3`
- **Elastic modulus**: :math:`G \propto \xi^{d_f/(d-d_f)}` where :math:`d_f` is fractal dimension

**The Avalanche Effect:**

The nonlinear coupling between structure (:math:`\xi`) and yield stress (:math:`\sigma_y`) leads to
an important dynamic phenomenon—**delayed yielding** or the "avalanche effect":

1. Under stress :math:`\sigma < \sigma_y(\xi_0)`, the material creeps slowly
2. Slow creep causes gradual structure breakdown: :math:`\xi \downarrow`
3. As :math:`\xi` decreases, :math:`\sigma_y(\xi)` drops, accelerating breakdown
4. Eventually, catastrophic yielding occurs when :math:`\sigma > \sigma_y(\xi)`

This positive feedback loop explains why thixotropic materials can appear
solid for extended periods before suddenly flowing.

**Relationship to Percolation:**

Near the percolation threshold, the network connectivity follows:

.. math::

   \xi \propto (p - p_c)^\beta

where :math:`p` is the bond occupation probability and :math:`p_c \approx 0.25` for bond percolation on a 3D simple cubic lattice.
The critical exponent :math:`\beta` depends on network topology.


Thermodynamic Consistency
~~~~~~~~~~~~~~~~~~~~~~~~~

The MIKH model can be derived within the **Gurtin-Fried-Anand** thermomechanical
framework, ensuring:

1. **Frame invariance**: Constitutive equations are objective (independent of observer)
2. **Second law compliance**: Dissipation inequality is satisfied
3. **Energy balance**: Clear separation of stored (elastic) and dissipated energy

The key thermodynamic quantities are:

- **Free energy**: :math:`\psi(\gamma^e, \alpha, \lambda)` storing elastic energy
- **Dissipation**: :math:`\mathcal{D} = \sigma \dot{\gamma}^p + X \dot{\alpha} + Y \dot{\lambda} \geq 0`

where X and Y are thermodynamic forces conjugate to the internal variables.
This framework guarantees that the model respects fundamental physics while
allowing complex phenomenology.


Physical Foundations
--------------------

Maxwell-Like Framework
~~~~~~~~~~~~~~~~~~~~~~

The MIKH model uses a Maxwell-like viscoelastic element as its foundation.
The Maxwell element consists of a spring (modulus G) in series with a dashpot
(viscosity :math:`\eta`), giving a relaxation time :math:`\tau = \eta / G`:

.. math::

   \frac{d\sigma}{dt} = G(\dot{\gamma} - \dot{\gamma}^p) - \frac{G}{\eta}\sigma

The first term represents elastic loading minus plastic flow. The second term
represents viscoelastic relaxation with characteristic time :math:`\tau = \eta/G`.

**Physical interpretation:**

- At short times (:math:`t \ll \tau`): Elastic response dominates, :math:`\sigma \approx G \cdot \gamma`
- At long times (:math:`t \gg \tau`): Viscous flow, :math:`\sigma \to 0` under constant strain
- The Maxwell element captures the liquid-like long-time behavior of structured fluids

Kinematic Hardening (Armstrong-Frederick)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Kinematic hardening is a plasticity concept that accounts for the Bauschinger effect:
when a material is deformed plastically in one direction, subsequent yield in the
opposite direction occurs at a lower stress than the initial yield stress.

The backstress :math:`\alpha` represents the "center" of the yield surface in stress space.
As plastic deformation accumulates, :math:`\alpha` evolves according to the Armstrong-Frederick
(AF) law:

.. math::

   d\alpha = C \cdot d\gamma^p - \gamma_{dyn} |\alpha|^{m-1} \alpha |d\gamma^p|

**Term 1 (Hardening):** :math:`C \cdot d\gamma^p`

- The backstress increases proportionally to plastic strain increment
- C is the kinematic hardening modulus [Pa]
- This creates a "memory" of the plastic deformation direction

**Term 2 (Dynamic Recovery):** :math:`-\gamma_{\text{dyn}} \cdot |\alpha|^{m-1} \cdot \alpha \cdot |d\gamma^p|`

- Limits backstress saturation (prevents unbounded growth)
- :math:`\gamma_{\text{dyn}}` controls recovery rate
- :math:`m` controls nonlinearity (:math:`m = 1` is linear, :math:`m > 1` accelerates recovery at high :math:`\alpha`)
- Recovery is proportional to :math:`|d\gamma^p|`, so it only occurs during plastic flow

**Steady-state backstress:** At steady plastic flow:

.. math::

   \alpha_{ss} = \left(\frac{C}{\gamma_{dyn}}\right)^{1/m} \cdot \text{sign}(\dot{\gamma}^p)

The ratio :math:`C / \gamma_{\text{dyn}}`, with the exponent :math:`m`, determines the maximum backstress magnitude.

.. note::

   **Reparameterization for** :math:`m \neq 1`: The original Dimitriou & McKinley (2014) paper
   defines backstress recovery through a back-strain :math:`A` with :math:`\sigma_{back} = C \cdot A`
   and recovery function :math:`f(A) = (q|A|)^m \operatorname{sign}(A)`. RheoJAX works directly
   with the backstress :math:`\alpha` and uses :math:`\gamma_{dyn} \cdot |\alpha|^{m-1} \cdot \alpha`.
   For :math:`m = 1`, :math:`\gamma_{dyn} = q` exactly. For :math:`m \neq 1`, the mapping is
   :math:`\gamma_{dyn} = q^m \cdot C^{1-m}`. Both parameterizations are mathematically equivalent;
   fitted parameter values should be interpreted accordingly.

Isotropic Hardening (Thixotropy)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The yield stress evolves with a structural parameter :math:`\lambda \in [0,\, 1]`:

.. math::

   \sigma_y(\lambda) = \sigma_{y,0} + \Delta\sigma_y \cdot \lambda

- :math:`\sigma_{y,0}`: Minimal yield stress when fully destructured (:math:`\lambda = 0`)
- :math:`\Delta\sigma_y`: Additional yield stress from structure
- :math:`\sigma_{y,\max} = \sigma_{y,0} + \Delta\sigma_y`: Maximum yield stress when fully structured (:math:`\lambda = 1`)

The structure evolves according to a first-order kinetic equation:

.. math::

   \frac{d\lambda}{dt} = \frac{1-\lambda}{\tau_{thix}} - \Gamma \lambda |\dot{\gamma}^p|

**Term 1 (Buildup):** :math:`(1 - \lambda) / \tau_{\text{thix}}`

- Structure recovers toward :math:`\lambda = 1` with characteristic time :math:`\tau_{\text{thix}}`
- At rest (:math:`\dot{\gamma}^p = 0`): :math:`\lambda(t) = 1 - (1 - \lambda_0) \exp(-t / \tau_{\text{thix}})`
- Physical origin: Brownian motion, thermal fluctuations allow bond reformation

**Term 2 (Breakdown):** :math:`\Gamma \cdot \lambda \cdot |\dot{\gamma}^p|`

- Structure breaks down proportionally to plastic strain rate
- :math:`\Gamma` is the breakdown efficiency coefficient
- Physical origin: Mechanical work breaks inter-particle bonds

**Steady-state structure:** At constant shear rate:

.. math::

   \lambda_{ss} = \frac{1/\tau_{thix}}{1/\tau_{thix} + \Gamma|\dot{\gamma}|}


Mathematical Formulation
------------------------

Core Equations
~~~~~~~~~~~~~~

**Stress decomposition:**

.. math::

   \sigma_{total} = \sigma + \eta_{\infty} \dot{\gamma}

The total stress consists of the elasto-plastic contribution :math:`\sigma` and a purely
viscous background :math:`\eta_{\infty} \dot{\gamma}`. The latter represents the suspending fluid's viscosity.

**Yield condition:**

.. math::

   f = |\xi| - \sigma_y(\lambda) \leq 0 \quad \text{where} \quad \xi = \sigma - \alpha

The material yields when the relative stress :math:`|\xi| = |\sigma - \alpha|` exceeds the current
yield stress :math:`\sigma_y(\lambda)`. The backstress :math:`\alpha` shifts the yield surface in stress space.

**Plastic flow rule (Perzyna regularization):**

.. math::

   \dot{\gamma}^p = \frac{\langle f \rangle}{\mu_p} \cdot \text{sign}(\xi)

where :math:`\langle \cdot \rangle` denotes Macaulay brackets (positive part function):

.. math::

   \langle f \rangle = \max(f, 0) = \begin{cases} f & \text{if } f > 0 \\ 0 & \text{if } f \leq 0 \end{cases}

The Perzyna regularization parameter :math:`\mu_p` [Pa·s] controls how sharply the material
transitions from elastic to plastic behavior. Small :math:`\mu_p` gives rate-independent
plasticity; larger :math:`\mu_p` smooths the transition.

Complete System of ODEs
~~~~~~~~~~~~~~~~~~~~~~~

The MIKH model comprises three coupled ordinary differential equations:

.. math::

   \frac{d\sigma}{dt} &= G(\dot{\gamma} - \dot{\gamma}^p) - \frac{G}{\eta}\sigma \\
   \frac{d\alpha}{dt} &= C\dot{\gamma}^p - \gamma_{dyn}|\alpha|^{m-1}\alpha|\dot{\gamma}^p| \\
   \frac{d\lambda}{dt} &= \frac{1-\lambda}{\tau_{thix}} - \Gamma\lambda|\dot{\gamma}^p|

With the plastic flow rate determined by:

.. math::

   \dot{\gamma}^p = \frac{\langle |\sigma - \alpha| - \sigma_y(\lambda) \rangle}{\mu_p} \cdot \text{sign}(\sigma - \alpha)

Three Formulations
~~~~~~~~~~~~~~~~~~

The MIKH model uses three formulations depending on the experimental protocol and data:

**1. Maxwell ODE Formulation** (for creep/relaxation)

Suitable for stress-controlled or strain-relaxation experiments where the
full viscoelastic response is needed:

.. code-block:: text

   # State: [sigma, alpha, lambda]
   d(sigma)/dt = G(gamma_dot - gamma_dot_p) - (G/eta)*sigma
   d(alpha)/dt = C*gamma_dot_p - gamma_dyn*|alpha|^(m-1)*alpha*|gamma_dot_p|
   d(lambda)/dt = (1-lambda)/tau_thix - Gamma*lambda*|gamma_dot_p|

This formulation uses adaptive ODE integration (Diffrax) for accurate
time-stepping of the coupled system.

**2. Return Mapping Formulation** (for startup/LAOS)

Suitable for strain-driven experiments with incremental time stepping:

.. code-block:: python

   # Given strain increment Δγ:
   1. Elastic predictor: σ_trial = σ_n + G·Δγ
   2. Check yield: f = |σ_trial - α_n| - σ_y(λ_n)
   3. If f > 0: Radial return with AF correction
   4. Update λ AFTER stress (timing-consistent)

The return mapping algorithm provides:

- Exact stress update (radial return to yield surface)
- Implicit treatment of the plastic corrector
- Efficient JAX scan implementation for long time series

**Critical timing fix:** The structure parameter :math:`\lambda` is updated AFTER the stress
calculation, using the plastic strain rate from the current step. This ensures
consistency with the physical picture where structure responds to the applied
deformation.

**3. Frequency-Domain Law** (for oscillation with complex or ``(N, 2)`` :math:`G^*` data)

The linear Perzyna-Maxwell moduli,

.. math::

   G^*(\omega) = G\,\frac{i\omega\eta/G}{1 + i\omega\eta/G} + i\omega\eta_\infty

Select it explicitly with ``oscillation_mode="frequency_domain"`` (or ``"time_domain"``
for a strain history); otherwise it follows the data representation. A frequency fit
estimates only ``G``, ``eta`` and ``eta_inf``, and ``predict()`` after it returns complex
:math:`G^*`.

Steady-State Analysis
~~~~~~~~~~~~~~~~~~~~~

At steady state (d/dt = 0), the flow curve follows from the equilibrium conditions.

**Structure balance:**

.. math::

   \lambda_{ss} = \frac{k_1}{k_1 + k_2|\dot{\gamma}|}

where :math:`k_1 = 1/\tau_{\text{thix}}` and :math:`k_2 = \Gamma`.

**Backstress saturation** (from :math:`d\alpha/dt = 0` at steady state, :math:`m = 1`):

.. math::

   \alpha_{sat} = \left(\frac{C}{\gamma_{dyn}}\right)^{1/m}

**Steady-state stress** (Dimitriou & McKinley 2014, Eq. 28):

.. math::

   \sigma_{ss} = \frac{C}{\gamma_{dyn}} + \sigma_{y,0} + \Delta\sigma_y \cdot \lambda_{ss} + \eta_{\infty}|\dot{\gamma}|

Substituting the structure balance:

.. math::

   \sigma_{ss}(\dot{\gamma}) = \frac{C}{\gamma_{dyn}} + \sigma_{y,0} + \frac{\Delta\sigma_y}{1 + \Gamma\tau_{thix}|\dot{\gamma}|} + \eta_{\infty}|\dot{\gamma}|

The last two expressions are written for :math:`m = 1`; for other values replace
:math:`C/\gamma_{dyn}` with :math:`\alpha_{sat}`.

.. note::

   This closed form, used by ``test_mode='flow_curve'``, and the return mapping used by
   ``fit`` and ``predict`` for startup contain no :math:`\mu_p` term. ``predict_startup``
   integrates the Perzyna ODE instead, so its steady stress is higher by about
   :math:`\mu_p\dot{\gamma}`. The difference is negligible for the default
   :math:`\mu_p = 10^{-3}` Pa·s.

This produces the characteristic shear-thinning flow curve:

- **Low shear rate (** :math:`\dot{\gamma} \to 0` **):** :math:`\sigma \to C/\gamma_{dyn} + \sigma_{y,0} + \Delta\sigma_y` (backstress + structured yield stress)
- **High shear rate (** :math:`\dot{\gamma} \to \infty` **):** :math:`\sigma \to C/\gamma_{dyn} + \sigma_{y,0} + \eta_\infty \dot{\gamma}` (backstress + linear viscous)

Governing Equations
-------------------

The complete MIKH system comprises three coupled ODEs (see Mathematical Formulation for details):

.. math::

   \frac{d\sigma}{dt} &= G(\dot{\gamma} - \dot{\gamma}^p) - \frac{G}{\eta}\sigma \\
   \frac{d\alpha}{dt} &= C\dot{\gamma}^p - \gamma_{dyn}|\alpha|^{m-1}\alpha|\dot{\gamma}^p| \\
   \frac{d\lambda}{dt} &= \frac{1-\lambda}{\tau_{thix}} - \Gamma\lambda|\dot{\gamma}^p|

With plastic flow rate:

.. math::

   \dot{\gamma}^p = \frac{\langle |\sigma - \alpha| - \sigma_y(\lambda) \rangle}{\mu_p} \cdot \text{sign}(\sigma - \alpha)

Validity and Assumptions
------------------------

**Valid for:**

- **Thixotropic elasto-viscoplastic fluids**: Waxy crude oils, drilling muds, greases, structured emulsions
- **Materials with Bauschinger effect**: Easier reverse flow after forward loading
- **Yield stress evolution**: Rest-time dependent yield stress
- **Moderate shear rates**: Below onset of turbulence or flow instabilities

**Assumptions:**

- **Single structural parameter** :math:`\lambda`: One-dimensional structure kinetics (no multi-scale structure)
- **Isotropic yielding**: von Mises-like yield criterion (no anisotropy)
- **Affine deformation**: No spatial gradients (homogeneous flow)
- **Incompressible**: No density changes
- **Isothermal**: No temperature effects

**Not appropriate for:**

- **Multi-timescale thixotropy**: Use :doc:`ml_ikh` instead
- **Shear banding**: Requires spatial extension (1D or 2D)
- **Viscoelastic effects** dominating over plasticity: Use Maxwell or Oldroyd-B models
- **High-frequency oscillations**: Limited by quasi-static assumption

What You Can Learn
------------------

From fitting Modified IKH to experimental data, you can extract insights about thixotropy, kinematic hardening (Bauschinger effect), and structural evolution in elasto-viscoplastic materials.

Parameter Interpretation
~~~~~~~~~~~~~~~~~~~~~~~~

:math:`\lambda` **(Structure Parameter)**:
   Dimensionless internal variable (:math:`0 \leq \lambda \leq 1`) quantifying microstructural integrity.
   *For graduate students*: :math:`\lambda` represents fraction of intact bonds/aggregates. Evolution: :math:`d\lambda/dt = (1 - \lambda)/\tau_{\text{thix}} - \Gamma \lambda |\dot{\gamma}^p|`. At steady state: :math:`\lambda_{\text{ss}} = 1/(1 + \Gamma \tau_{\text{thix}} |\dot{\gamma}|)`. Couples to yield stress via :math:`\sigma_y(\lambda) = \sigma_{y,0} + \Delta\sigma_y \cdot \lambda`, capturing aging-induced hardening.
   *For practitioners*: :math:`\lambda = 1` (fully aged, maximum strength) vs :math:`\lambda = 0` (fully broken down, minimum strength). Measure indirectly via yield stress recovery tests. Materials with long :math:`\tau_{\text{thix}}` retain flow history.

:math:`\alpha` **(Kinematic Backstress)**:
   Internal stress representing directional anisotropy from flow-induced microstructure.
   *For graduate students*: Armstrong-Frederick kinematic hardening: :math:`d\alpha/dt = C \cdot \dot{\gamma}^p - \gamma_{\text{dyn}} |\alpha|^{m-1} \alpha |\dot{\gamma}^p|`. Produces Bauschinger effect (easier reverse yielding). At steady state: :math:`\alpha_{\text{ss}} = C / \gamma_{\text{dyn}}`. Ratio :math:`(\sigma_y - 2\alpha_{\text{ss}}) / \sigma_y` quantifies asymmetry.
   *For practitioners*: Measure via reverse flow tests. High :math:`C` leads to strong directional memory, pronounced Bauschinger effect. Typical for waxy crude oils, fiber suspensions.

:math:`\tau_{\text{thix}}` **(Thixotropic Rebuilding Time)**:
   Timescale for structural recovery at rest.
   *For graduate students*: First-order kinetics for aging: :math:`\lambda \to 1` with time constant :math:`\tau_{\text{thix}}`. Sets width of hysteresis loops in up-down flow ramps. For thermally-activated processes, :math:`\tau_{\text{thix}} \sim \tau_0 \exp(\Delta E_{\text{build}} / k_B T)`.
   *For practitioners*: Extract from rest-time dependent startup tests or step-strain recovery. Fast aging (:math:`\tau_{\text{thix}} < 10` s) vs slow aging (:math:`\tau_{\text{thix}} > 100` s). Critical for pumping restart protocols.

:math:`\Gamma` **(Breakdown Coefficient)**:
   Efficiency of shear-induced destructuring (dimensionless).
   *For graduate students*: Controls shear-thinning: :math:`\lambda_{\text{ss}} = 1/(1 + \Gamma \tau_{\text{thix}} |\dot{\gamma}|)`. High :math:`\Gamma` means rapid breakdown, low :math:`\Gamma` means persistent structure. Connects to flow curve via :math:`\sigma_{\text{ss}}(\dot{\gamma}) = \alpha_{\text{sat}} + \sigma_{y,0} + \Delta\sigma_y / (1 + \Gamma \tau_{\text{thix}} |\dot{\gamma}|) + \eta_\infty |\dot{\gamma}|`.
   *For practitioners*: Fit from flow curve curvature. :math:`\Gamma \tau_{\text{thix}} \sim 1` at characteristic shear rate where structure is half-broken.

**C,** :math:`\gamma_{\text{dyn}}` **, m (Kinematic Hardening Parameters)**:
   Control backstress evolution and Bauschinger effect magnitude.
   *For graduate students*: :math:`C` is hardening modulus, :math:`\gamma_{\text{dyn}}` is dynamic recovery rate, :math:`m` is recovery exponent (:math:`m = 1` linear, :math:`m > 1` nonlinear). Armstrong-Frederick model with :math:`m = 1` widely used. Steady :math:`\alpha_{\text{ss}} = (C / \gamma_{\text{dyn}})^{1/m}`.
   *For practitioners*: Identify from cyclic loading or reverse flow tests. :math:`C / \gamma_{\text{dyn}}` sets saturation backstress (typ. 10-50% of :math:`\sigma_y`).

Material Classification
~~~~~~~~~~~~~~~~~~~~~~~

.. list-table:: Material Classification from Modified IKH Parameters
   :header-rows: 1
   :widths: 20 20 30 30

   * - Parameter Range
     - Material Behavior
     - Typical Materials
     - Processing Implications
   * - :math:`\tau_{\text{thix}} < 10` s, :math:`\Gamma \tau_{\text{thix}} < 1`
     - Fast aging, weak shear-thinning
     - Soft gels, cosmetics, paints
     - Rapid recovery, moderate thixotropy
   * - :math:`\tau_{\text{thix}} = 10\text{--}100` s, :math:`\Gamma \tau_{\text{thix}} = 1\text{--}10`
     - Moderate aging, strong shear-thinning
     - Drilling muds, greases, emulsions
     - Pronounced thixotropy, history-dependent
   * - :math:`\tau_{\text{thix}} > 100` s, :math:`\Gamma \tau_{\text{thix}} > 10`
     - Slow aging, extreme shear-thinning
     - Waxy crude oils, cement pastes
     - Long memory, pumping challenges
   * - :math:`C / \gamma_{\text{dyn}} < 0.1 \sigma_y`
     - Weak Bauschinger effect
     - Isotropic gels, simple colloids
     - Symmetric yielding
   * - :math:`C / \gamma_{\text{dyn}} > 0.3 \sigma_y`
     - Strong Bauschinger effect
     - Waxy crude oils, fiber suspensions
     - Directional flow history, asymmetric yielding

- **Connection to SAOS**: :math:`G \approx G'` (storage modulus) at high frequency

**5. Stress Overshoot Magnitude**

- **Overshoot ratio**: :math:`(\sigma_{\max} - \sigma_{\text{ss}}) / \sigma_{\text{ss}}`
- Controlled by interplay of :math:`G`, :math:`C`, and :math:`\lambda_0` (initial structure)
- **Physical signature**: Thixotropic materials show overshoot; purely viscoplastic do not

**6. Yield Stress Aging**

- **Time dependence**: :math:`\sigma_y(t_{\text{rest}}) = \sigma_{y,0} + \Delta\sigma_y \cdot (1 - \exp(-t_{\text{rest}} / \tau_{\text{thix}}))`
- **Aging rate**: :math:`1 / \tau_{\text{thix}}`
- **Maximum recoverable yield stress**: :math:`\sigma_{y,0} + \Delta\sigma_y`

Dimensionless Groups
--------------------

The model behavior can be characterized by several dimensionless numbers:

**Weissenberg Number (Wi):**

.. math::

   Wi = \dot{\gamma} \tau_{thix}

Ratio of shear rate to structure buildup rate. :math:`\text{Wi} \gg 1` means structure breaks
down faster than it recovers (destructured regime).

**Deborah Number (De):**

.. math::

   De = \frac{\tau}{\tau_{exp}} = \frac{\eta/G}{t_{exp}}

Ratio of relaxation time to experimental time scale. :math:`\text{De} \gg 1` means elastic
response dominates; :math:`\text{De} \ll 1` means viscous response dominates.

**Bingham Number (Bi):**

.. math::

   Bi = \frac{\sigma_y}{\eta_{\infty}\dot{\gamma}}

Ratio of yield stress to viscous stress. :math:`\text{Bi} \gg 1` means yield-dominated;
:math:`\text{Bi} \ll 1` means viscous-dominated.

**Structure Number (Sn):**

.. math::

   Sn = \Gamma \tau_{thix} |\dot{\gamma}|

Relative efficiency of breakdown versus buildup. :math:`\text{Sn} \gg 1` means structure
breaks down efficiently under shear.


Industrial Applications
-----------------------

The MIKH model was developed for and validated against industrial thixotropic
materials. This section provides application-specific guidance with typical
parameter ranges from field studies and laboratory characterization.

Waxy Crude Oil Pipeline Operations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The MIKH model was originally developed for waxy crude oils (Dimitriou & McKinley 2014),
making it the reference model for pipeline flow assurance applications.

**Pipeline Restart After Shutdown:**

When a pipeline shuts down, wax precipitates and forms a gel network.
Key parameter ranges from field applications:

- :math:`\tau_{\text{thix}}` **= 100--10,000 s**: Long aging times for gelled pipelines
- :math:`\sigma_{y,0} + \Delta\sigma_y` **= 50--500 Pa**: Gel strength depends on cooling rate and rest time
- :math:`\Gamma \cdot \tau_{\text{thix}}` **> 10**: Extreme shear-thinning for pipeline restart

**Engineering implications:**

- Restart pressure scales with :math:`\sigma_y(t_{\text{rest}})` where :math:`t_{\text{rest}}` can span hours to days
- Monitor thermokinematic memory (FIKH framework) for temperature-cycled systems
- Stress overshoot during restart indicates incomplete gel breakdown

**Cold Flow Assurance:**

For subsea pipelines below wax appearance temperature (WAT):

- Continuous low-shear flow prevents complete gelation
- Target operating shear rate: :math:`\dot{\gamma} > 1/(\Gamma \cdot \tau_{\text{thix}})` to maintain destructured state
- Thermal cycling protocols require FIKH framework with temperature-dependent :math:`\phi`

Drilling Fluids and Muds
~~~~~~~~~~~~~~~~~~~~~~~~

Water-based drilling fluids exhibit pronounced IKH behavior due to clay platelet
aggregation and polymer interactions.

**Typical parameter ranges:**

- :math:`\tau_{\text{thix}}` **= 1--100 s**: Faster recovery than crude oils due to smaller particles
- :math:`\sigma_{y,0}` **= 5--15 Pa**: API barite suspension requirements for cutting transport
- :math:`C/\gamma_{\text{dyn}} \approx 0.1\text{--}0.3\,\sigma_y`: Moderate Bauschinger effect from clay orientation

**Borehole Stability:**

- Gel strength must exceed cutting particle buoyancy: :math:`\sigma_y > \Delta\rho \cdot g \cdot d_{\text{particle}}`
- Thixotropic recovery prevents fluid loss into formation during connections
- API 6rpm/300rpm readings map to MIKH parameters via flow curve fitting

**Pump Circulation Restart:**

After pipe connections or trips:

- Initial startup pressure :math:`\propto \sigma_y(t_{\text{connection}})` where :math:`t_{\text{connection}} \sim 30\text{--}300` s
- Stress overshoot magnitude indicates gel breakdown efficiency
- Design pumping rate to achieve :math:`\dot{\gamma} > 1/(\Gamma \cdot \tau_{\text{thix}})` throughout annulus

Greases and Lubricants
~~~~~~~~~~~~~~~~~~~~~~

Grease consistency (NLGI grades) correlates with MIKH parameters through the
yield stress and thixotropic timescales.

**NLGI Grade Correlation:**

.. list-table::
   :widths: 15 25 30 30
   :header-rows: 1

   * - NLGI Grade
     - Application
     - :math:`\sigma_y` (Pa)
     - :math:`\tau_thix` (s)
   * - 000-00
     - Centralized systems
     - 50-150
     - 1-10
   * - 0-1
     - Enclosed gears
     - 100-300
     - 5-30
   * - 2
     - General purpose
     - 200-500
     - 10-100
   * - 3-6
     - High-consistency
     - 400-2000
     - 50-500

**Bearing Startup Applications:**

- Stress overshoot magnitude indicates grease breakdown risk under initial loading
- Kinematic hardening (C parameter) critical for reversing loads in oscillating bearings
- Channeling behavior: permanent structure breakdown when :math:`\dot{\gamma}` peak > critical value

**Kinematic Hardening in Reversing Loads:**

The Bauschinger effect (controlled by :math:`C / \gamma_{\text{dyn}}` ratio) is particularly important
for greases in oscillating applications:

.. code-block:: python

   # Reverse flow simulation for oscillating bearing
   model = MIKH()
   model.parameters.set_value("C", 100.0)      # Kinematic hardening
   model.parameters.set_value("gamma_dyn", 5.0) # Recovery rate
   # Backstress saturation: α_max = C/γ_dyn = 20 Pa

   # Simulate LAOS to observe Bauschinger effect
   sigma_laos = model.predict_laos(t, gamma_0=0.5, omega=1.0)

Thixotropic Cements and Pastes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Cementitious materials exhibit structure evolution from early hydration and
particle flocculation.

**Pumping and Placement:**

- :math:`\tau_{\text{thix}}` **= 10--1000 s**: Depending on formulation and admixtures
- Structure recovery must match placement window for self-leveling vs. vertical stability
- High :math:`\Gamma` values enable rapid breakdown for pumping, but may compromise build-up

**Self-Leveling vs. Non-Sag Behavior:**

.. list-table::
   :widths: 25 25 50
   :header-rows: 1

   * - Application
     - Parameter Requirement
     - Physical Interpretation
   * - Self-leveling floors
     - Low :math:`\tau_{\text{thix}}`, high :math:`\Gamma`
     - Fast breakdown, moderate recovery
   * - Vertical surfaces
     - Low :math:`\tau_{\text{thix}}`, moderate :math:`\Gamma`
     - Moderate breakdown, fast recovery
   * - 3D printing
     - Very high :math:`\sigma_{y,0} + \Delta\sigma_y`
     - Immediate yield on deposition

**Yield Stress Aging for Formwork Removal:**

The time-dependent yield stress evolution determines safe formwork removal:

.. math::

   \sigma_y(t_{cure}) = \sigma_{y,0} + \Delta\sigma_y \cdot (1 - e^{-t_{cure}/\tau_{thix}})

For critical structural applications, :math:`\tau_{\text{thix}}` must be characterized at the
curing temperature to predict strength development.


Parameters
----------

.. list-table::
   :widths: 12 10 10 68
   :header-rows: 1

   * - Parameter
     - Symbol
     - Units
     - Description
   * - ``G``
     - G
     - Pa
     - Elastic shear modulus. Controls initial stiffness and stress overshoot amplitude.
       Typical range: :math:`10^2 - 10^6` Pa for structured fluids.
   * - ``eta``
     - :math:`\eta`
     - Pa·s
     - Maxwell viscosity. Relaxation time :math:`\tau = \eta / G`. Large values = elastic solid.
       Setting :math:`\eta \to \infty` removes the viscous relaxation below yield; rate-independent
       plasticity also needs :math:`\mu_p \to 0`.
   * - ``C``
     - C
     - Pa
     - Kinematic hardening modulus. Controls backstress buildup rate.
       Larger C = stronger Bauschinger effect.
   * - ``gamma_dyn``
     - :math:`\gamma_{\text{dyn}}`
     - --
     - Dynamic recovery parameter. Limits backstress saturation.
       Saturation: :math:`\alpha_{\max} = (C / \gamma_{\text{dyn}})^{1/m}`.
   * - ``m``
     - :math:`m`
     - --
     - AF exponent (typically 1.0). Controls nonlinearity of recovery.
       :math:`m = 1`: linear AF; :math:`m > 1`: accelerated recovery at high :math:`\alpha`.
   * - ``sigma_y0``
     - :math:`\sigma_{y0}`
     - Pa
     - Minimal yield stress (fully destructured state, :math:`\lambda = 0`).
       This is the "dynamic" yield stress after prolonged shearing.
   * - ``delta_sigma_y``
     - :math:`\Delta\sigma_y`
     - Pa
     - Structural yield stress contribution. :math:`\sigma_{y,\max} = \sigma_{y0} + \Delta\sigma_y` when :math:`\lambda = 1`.
       Controls strength of aging effect.
   * - ``tau_thix``
     - :math:`\tau_{\text{thix}}`
     - s
     - Thixotropic rebuilding time. Time for structure recovery at rest.
       Typical: :math:`10^{-1}` -- :math:`10^4` s depending on material.
   * - ``Gamma``
     - :math:`\Gamma`
     - –
     - Breakdown coefficient. Efficiency of shear-induced destructuring.
       Higher :math:`\Gamma` = faster breakdown under shear.
   * - ``eta_inf``
     - :math:`\eta_{\infty}`
     - Pa·s
     - High-shear viscosity (solvent contribution).
       Dominates at high shear rates where structure is destroyed.
   * - ``mu_p``
     - :math:`\mu_p`
     - Pa·s
     - Plastic viscosity (Perzyna regularization parameter).
       Small :math:`\mu_p` = sharp yield; large :math:`\mu_p` = smoothed transition.


Fitting Guidance
----------------

Initialization Strategy
~~~~~~~~~~~~~~~~~~~~~~~

1. **Flow curve first**: Fit :math:`\sigma_{y0}`, :math:`\Delta\sigma_y`, :math:`\tau_{\text{thix}}`, :math:`\Gamma`, :math:`\eta_\infty` from steady-state data
2. **Startup second**: Fix flow curve params, fit :math:`G`, :math:`C`, :math:`\gamma_{\text{dyn}}` from transient
3. **Relaxation/creep**: Fine-tune :math:`\eta` (Maxwell viscosity)

Protocol Selection
~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 20 80
   :header-rows: 1

   * - Protocol
     - Best for
   * - ``flow_curve``
     - Steady-state parameters (:math:`\sigma_{y0}`, :math:`\Delta\sigma_y`, :math:`\eta_\infty`)
   * - ``startup``
     - Elasticity (:math:`G`) and hardening (:math:`C`, :math:`\gamma_{\text{dyn}}`)
   * - ``relaxation``
     - Maxwell viscosity (:math:`\eta`)
   * - ``creep``
     - Combined viscoelastic-plastic response
   * - ``laos``
     - Full nonlinear characterization

Troubleshooting
~~~~~~~~~~~~~~~

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Issue
     - Solution
   * - Poor flow curve fit
     - Check :math:`\sigma_{y0}` initialization; ensure :math:`\dot{\gamma}` range spans structure transition
   * - No stress overshoot
     - Increase :math:`\Gamma` or :math:`\Delta\sigma_y` (more structure lost between peak and steady state); check that :math:`C/\gamma_{\text{dyn}}` does not dominate the stress
   * - Overshoot too sharp
     - Increase :math:`\mu_p` (affects ``predict_startup`` only, not startup fits)
   * - No Bauschinger effect
     - Increase :math:`C` (hardening) or decrease :math:`\gamma_{\text{dyn}}` (less recovery)
   * - Stress doesn't relax
     - Decrease :math:`\eta` (Maxwell viscosity); check :math:`\tau = \eta / G` vs experiment time


Parameter Estimation Methods
----------------------------

The MIKH model's 11 parameters span different experimental timescales and
phenomena. Advanced estimation methods improve identifiability and uncertainty
quantification beyond basic curve fitting.

Sequential Fitting Strategy
~~~~~~~~~~~~~~~~~~~~~~~~~~~

A sequential approach exploits the separation of timescales in the MIKH model
to improve parameter identifiability:

**Stage 1: Flow Curve (Steady State)**

From flow curve data :math:`\sigma(\dot{\gamma})`, fit the steady-state parameters:

- :math:`\sigma_{y,0}`, :math:`\Delta\sigma_y` (yield stress bounds)
- :math:`\eta_\infty` (high-shear viscosity)
- :math:`\Gamma \cdot \tau_{\text{thix}}` product (controls shear-thinning curvature)

.. code-block:: python

   from rheojax.models import MIKH

   model = MIKH()

   # Fix elastic/hardening params, fit thixotropic. A flow curve determines only the
   # sum (C/gamma_dyn)**(1/m) + sigma_y0, so sigma_y0 is right only if C, gamma_dyn
   # and m are set to the right values first.
   for name in ['G', 'C', 'gamma_dyn', 'm', 'eta', 'mu_p']:
       model.parameters.fix(name)
   model.fit(gamma_dot, sigma_ss, test_mode='flow_curve')

   # Extract fitted values
   sigma_y0_fit = model.parameters.get_value('sigma_y0')
   delta_sigma_y_fit = model.parameters.get_value('delta_sigma_y')

**Stage 2: Startup Transients**

From startup stress overshoot :math:`\sigma(t; \dot{\gamma}_0)`, fit:

- :math:`G` (controls initial slope and overshoot magnitude)
- :math:`C`, :math:`\gamma_{\text{dyn}}` (kinematic hardening, Bauschinger effect)
- :math:`\tau_{\text{thix}}` (recovery timescale, now separated from :math:`\Gamma`)

.. code-block:: python

   # Fit startup data with the viscosities fixed
   for name in ['G', 'C', 'gamma_dyn']:
       model.parameters.unfix(name)
   model.fit(t_startup, sigma_startup, test_mode='startup',
             strain=gamma_dot_0 * t_startup)  # gamma_dot_0: imposed rate

**Stage 3: Relaxation/Creep**

From stress relaxation :math:`\sigma(t)|_{\gamma=\text{const}}`, fit:

- :math:`\eta` (Maxwell viscosity, determines :math:`\tau_{\text{relax}} = \eta / G`)
- :math:`\mu_p` (Perzyna regularization, yield transition sharpness)

.. code-block:: python

   for name in ['eta', 'mu_p']:
       model.parameters.unfix(name)
   model.fit(t_relax, sigma_relax, test_mode='relaxation',
             sigma_0=sigma_0)  # sigma_0: stress right after the step

Multi-Start Global Optimization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For datasets spanning wide parameter ranges or with multiple local minima:
``MIKH.fit`` has no built-in multi-start. Refit from several starting values
(``model.parameters.set_value``) and keep the fit with the smallest residual.

**When to use multi-start:**

- Flow curves spanning >3 decades of shear rate
- Combined protocol fitting (flow + startup + relaxation)
- Initial fits show residual structure (systematic over/under-prediction)
- Materials with unusual parameter combinations (e.g., very high :math:`\tau_{\text{thix}}`)

**Global optimization for multi-modal problems:**

.. code-block:: python

   from rheojax.utils.optimization import nlsq_optimize

   # Global search for challenging parameter landscapes. Bounds come from
   # initial_params (a ParameterSet) itself, not a separate argument.
   result = nlsq_optimize(
       objective_fn,
       initial_params,
       workflow="auto_global",
   )

Bayesian Inference with MCMC
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For uncertainty quantification, use NumPyro NUTS with NLSQ warm-start:

.. code-block:: python

   # Stage 1: Point estimate (fast, provides good initialization)
   model.fit(X, y, test_mode='startup')

   # Stage 2: Bayesian inference (4 chains for reliable R-hat)
   result = model.fit_bayesian(
       X, y,
       num_warmup=1000,
       num_samples=2000,
       num_chains=4,         # Production: 4 chains for R-hat diagnostics
       seed=42               # Reproducibility
   )

   # Check convergence diagnostics
   print(f"R-hat: {result.diagnostics['r_hat']}")   # Target: <1.01
   print(f"ESS: {result.diagnostics['ess']}")       # Target: >400

**Prior Selection Guidance:**

The choice of priors significantly affects Bayesian inference for the MIKH model:

.. list-table::
   :widths: 20 40 40
   :header-rows: 1

   * - Parameter
     - Recommended Prior
     - Rationale
   * - :math:`\tau_{\text{thix}}`
     - LogNormal(:math:`\mu = \log(10)`, :math:`\sigma = 1`)
     - Spans 1--100 s; positive, heavy-tailed
   * - :math:`\Gamma`
     - HalfNormal(:math:`\sigma = 10`)
     - Positive breakdown coefficient
   * - :math:`\sigma_{y,0}`, :math:`\Delta\sigma_y`
     - TruncatedNormal or Uniform
     - Material-dependent bounds
   * - :math:`G`
     - LogNormal(:math:`\mu = \log(1000)`, :math:`\sigma = 1`)
     - Typical modulus range for soft materials
   * - :math:`C / \gamma_{\text{dyn}}` ratio
     - LogNormal(:math:`\mu = \log(10)`, :math:`\sigma = 0.5`)
     - Backstress saturation constraint

Regularization for Ill-Conditioned Problems
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When parameters are correlated (common for :math:`G`-:math:`C`, :math:`\tau_{\text{thix}}`-:math:`\Gamma` pairs), use:

**1. Bounds Tightening:**

Physically constrain parameter ranges based on material knowledge:

.. code-block:: python

   # Constrain based on material class
   model.parameters.set_bounds('tau_thix', (1.0, 1000.0))  # Drilling fluid
   model.parameters.set_bounds('sigma_y0', (5.0, 50.0))   # API spec range

**2. Combined Protocol Fitting:**

Using several test modes reduces parameter correlation by providing orthogonal
constraints. ``fit`` takes one protocol per call (there is no joint fit), so fit
them in sequence and fix the parameters each one determines.

Sensitivity Analysis
~~~~~~~~~~~~~~~~~~~~

Identify which parameters most influence predictions to guide experimental design:

**Local Sensitivity (Jacobian-based):**

.. code-block:: python

   from rheojax.core.jax_config import safe_import_jax
   jax, jnp = safe_import_jax()

   def compute_sensitivity(model, X, test_mode='flow_curve'):
       """Jacobian ∂σ/∂θ; columns follow model.parameters.keys()."""
       theta = jnp.array([
           model.parameters.get_value(name) for name in model.parameters.keys()
       ])
       return jax.jacobian(
           lambda p: model.model_function(X, p, test_mode=test_mode)
       )(theta)

**Sensitivity interpretation:**

- High sensitivity: Parameter strongly influences predictions (well-constrained by data)
- Low sensitivity: Parameter weakly influences predictions (may be poorly identifiable)
- Correlated sensitivities: Parameters are coupled (consider reparameterization)

**Practical recommendations:**

1. Compute sensitivities at the fitted parameter values
2. Focus experimental design on regimes where target parameters have high sensitivity
3. For :math:`\tau_{\text{thix}}`: use startup/recovery data at :math:`t \sim \tau_{\text{thix}}`
4. For :math:`G`: use early-time startup data (:math:`t \ll \tau_{\text{thix}}`)
5. For :math:`\Gamma`: use flow curve data near :math:`\dot{\gamma} \sim 1/(\Gamma \cdot \tau_{\text{thix}})`


Usage
-----

The MIKH model is available via:

.. code-block:: python

   from rheojax.models import MIKH

**Common workflows**:

1. **Flow curve fitting**: Determine :math:`\sigma_{y0}`, :math:`\Delta\sigma_y`, :math:`\eta_\infty` from steady-state data
2. **Startup fitting**: Extract :math:`G`, :math:`C`, :math:`\gamma_{\text{dyn}}` from transient stress overshoot
3. **Creep/relaxation**: Constrain :math:`\eta` (Maxwell viscosity) and :math:`\mu_p` (plastic viscosity)
4. **Bayesian inference**: Quantify uncertainty in thixotropic timescales

**Integration with Pipeline**:

.. code-block:: python

   from rheojax.pipeline import BayesianPipeline

   # Fluent API for complete workflow
   (BayesianPipeline()
    .load('flow_curve.csv', x_col='shear_rate', y_col='stress')
    .fit_nlsq('mikh', test_mode='flow_curve')
    .fit_bayesian(num_samples=2000)
    .plot_trace()
    .save('mikh_results.hdf5'))

Usage Examples
--------------

Basic Usage
~~~~~~~~~~~

.. code-block:: python

   import numpy as np
   from rheojax.models import MIKH

   # Initialize model
   model = MIKH()

   # Set parameters
   model.parameters.set_value("G", 1000.0)
   model.parameters.set_value("sigma_y0", 20.0)
   model.parameters.set_value("eta_inf", 0.1)

Flow Curve
~~~~~~~~~~

.. code-block:: python

   # Predict steady-state flow curve
   gamma_dot = np.logspace(-2, 2, 50)
   sigma = model.predict_flow_curve(gamma_dot)

Startup Shear
~~~~~~~~~~~~~

.. code-block:: python

   # Predict startup response
   t = np.linspace(0, 10, 200)
   sigma_startup = model.predict_startup(t, gamma_dot=1.0)

Stress Relaxation
~~~~~~~~~~~~~~~~~

.. code-block:: python

   # Predict relaxation from initial stress
   t = np.linspace(0, 100, 200)
   sigma_relax = model.predict_relaxation(t, sigma_0=100.0)

Creep
~~~~~

.. code-block:: python

   # Predict creep under constant stress
   t = np.linspace(0, 100, 200)
   strain = model.predict_creep(t, sigma_applied=50.0)

LAOS
~~~~

.. code-block:: python

   # Large amplitude oscillatory shear
   t = np.linspace(0, 20, 500)
   sigma_laos = model.predict_laos(t, gamma_0=1.0, omega=1.0)

Fitting
~~~~~~~

.. code-block:: python

   # Fit to experimental data
   model.fit(gamma_dot, sigma_data, test_mode='flow_curve')

   # Bayesian inference with NLSQ warm-start
   result = model.fit_bayesian(
       X_data, sigma_data,
       num_warmup=1000, num_samples=2000,
       test_mode='startup'
   )


Relation to Other Models
------------------------

.. list-table::
   :widths: 30 70
   :header-rows: 1

   * - Model
     - Relationship to MIKH
   * - Bingham
     - MIKH reduces to Bingham at steady state without kinematic hardening (:math:`C = 0`)
       and without structure (:math:`\Delta\sigma_y = 0`)
   * - Saramito EVP
     - Similar framework but without kinematic hardening; uses Oldroyd-B
       instead of Maxwell for viscoelasticity
   * - de Souza Mendes TEvp
     - Different structure kinetics formulation; uses viscosity-based
       approach rather than yield stress
   * - :doc:`ml_ikh`
     - Multi-mode extension with N parallel structural elements


References
----------

.. [1] Dimitriou, C. J. and McKinley, G. H. "A comprehensive constitutive law for
   waxy crude oil: a thixotropic yield stress fluid." *Soft Matter*, 10(35),
   6619-6644 (2014).
   DOI: `10.1039/C4SM00578C <https://doi.org/10.1039/C4SM00578C>`_
   :download:`PDF <../../../reference/dimitriou_mckinley_2014_waxy_crude.pdf>`

.. [2] Geri, M., Venkatesan, R., Sambath, K., and McKinley, G. H. "Thermokinematic
   memory and the thixotropic elasto-viscoplasticity of waxy crude oils."
   *Journal of Rheology*, 61(3), 427-454 (2017).
   DOI: `10.1122/1.4978259 <https://doi.org/10.1122/1.4978259>`_
   :download:`PDF <../../../reference/geri_2017_thermokinematic_memory.pdf>`

.. [3] Saramito, P. "A new elastoviscoplastic model based on the Herschel-Bulkley
   viscoplastic model." *Journal of Non-Newtonian Fluid Mechanics*, 158, 154-161
   (2009). https://doi.org/10.1016/j.jnnfm.2008.12.001

.. [5] Armstrong, P. J. and Frederick, C. O. "A mathematical representation of the
   multiaxial Bauschinger effect." *CEGB Report RD/B/N731* (1966).
   https://doi.org/10.3184/096034007X207589

.. [6] Mewis, J. and Wagner, N. J. "Thixotropy." *Advances in Colloid and Interface
   Science*, 147-148, 214-227 (2009). https://doi.org/10.1016/j.cis.2008.09.005

.. [7] Chaboche, J. L. "Constitutive equations for cyclic plasticity and cyclic
   viscoplasticity." *International Journal of Plasticity*, 5(3), 247-302 (1989).
   https://doi.org/10.1016/0749-6419(89)90015-6

.. [8] Larson, R. G. and Wei, Y. "A review of thixotropy and its rheological modeling."
   *Journal of Rheology*, 63(3), 477-501 (2019). https://doi.org/10.1122/1.5055031

.. [9] Dullaert, K. and Mewis, J. "A structural kinetics model for thixotropy."
   *Journal of Non-Newtonian Fluid Mechanics*, 139(1-2), 21-30 (2006).
   https://doi.org/10.1016/j.jnnfm.2006.06.002

.. [10] Prager, W. "A new method of analyzing stresses and strains in work-hardening
   plastic solids." *Journal of Applied Mechanics*, 23, 493-496 (1956).
   https://doi.org/10.1115/1.4011389

See Also
--------

- :doc:`ml_ikh` — Multi-mode extension for distributed thixotropic timescales
- :doc:`/models/dmt/dmt` — Alternative thixotropic formulation (de Souza Mendes-Thompson)
- :doc:`/models/fluidity/saramito_evp` — Fluidity-Saramito EVP models with thixotropy
- :doc:`/user_guide/03_advanced_topics/index` — Advanced thixotropic modeling workflows
