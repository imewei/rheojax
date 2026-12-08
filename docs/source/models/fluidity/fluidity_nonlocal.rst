.. _model-fluidity-nonlocal:

=================================================================
Fluidity Nonlocal (Coussot-Ovarlez Cooperative Model) — Handbook
=================================================================

Quick Reference
---------------

- **Use when:** Modelling confinement and non-homogeneous flow in yield-stress fluids (the shipped protocols start from a uniform fluidity, see the scope note below)
- **Parameters:** 10 (:math:`G`, :math:`\tau_y`, :math:`K`, :math:`n_{\text{flow}}`, :math:`f_{\text{eq}}`, :math:`f_\infty`, :math:`\theta`, :math:`a`, :math:`n_{\text{rejuv}}`, :math:`\xi`); gap_width is a constructor arg
- **Key equation:** :math:`\partial_t f = (f_{\rm loc}(\sigma) - f)/\theta + (\xi^2/\theta) \nabla^2 f`
- **Test modes:** Rotation, startup, creep, oscillation (with spatial profiles)
- **Material examples:** Concentrated emulsions, Carbopol gels, colloidal pastes, suspensions in microchannels

Notation Guide
--------------

.. list-table::
   :widths: 15 85
   :header-rows: 1

   * - Symbol
     - Meaning
   * - :math:`f(y, t)`
     - Fluidity field (spatially varying)
   * - :math:`\xi`
     - Cooperativity length (microstructure size)
   * - :math:`\theta`
     - Structural reorganization time
   * - :math:`f_{\rm loc}(\sigma)`
     - Local fluidity function (from HB law)
   * - :math:`\Sigma(t)`
     - Uniform shear stress (momentum balance)
   * - :math:`\dot{\gamma}(y, t)`
     - Local shear rate profile
   * - :math:`\bar{\dot{\gamma}}`
     - Gap-averaged shear rate
   * - :math:`H`
     - Gap width
   * - :math:`\tau_y`
     - Yield stress

Overview
--------

The Nonlocal Fluidity Model extends local constitutive laws for yield-stress fluids to account for **spatial heterogeneity**. The key insight from Goyon, Colin, and Bocquet [1]_ [2]_ is that local plastic rearrangements induce flow in neighboring regions over a characteristic **cooperativity length** :math:`\xi`. This leads to a diffusive coupling between adjacent material elements.

The model resolves fundamental paradoxes in local rheology:

1. **Shear banding**: Smooth transitions between yielded and unyielded regions
2. **Wall slip**: Enhanced fluidity near boundaries
3. **Confinement effects**: Gap-width dependence of flow curves
4. **Finite shear rate in "unyielded" zones**: Due to fluidity diffusion

.. note::

   **Scope of the shipped implementation.** Every public protocol starts from a spatially
   uniform fluidity with zero-flux (Neumann) walls and has no wall-fluidity, noise or
   heterogeneity input. The field therefore stays uniform to round-off (a spread of about
   :math:`2.5\times10^{-17}` in start-up with the default parameters), the diffusion term vanishes
   identically, and :math:`\xi` has no effect on ``predict`` or ``fit`` beyond the ODE-solver tolerance (the model's identifiability map
   lists ``xi`` as inactive in all six protocols). The banding, wall-nucleation and confinement behaviour
   described below belongs to the nonlocal PDE class and appears only if a non-uniform initial fluidity is
   supplied to the internal kernels; it is not an output of the public prediction paths.
   ``is_banding``, ``get_shear_banding_metric`` and
   ``get_banding_ratio`` inspect the last simulated fluidity field and report homogeneous flow.

Historical Context
~~~~~~~~~~~~~~~~~~

The nonlocal fluidity framework emerged from experiments on concentrated emulsions in microfluidic geometries (Goyon et al., 2008) and was formalized theoretically by Bocquet, Colin, and Ajdari (2009). Key contributions:

   - **Goyon et al. (2008)** [1]_: Measured velocity profiles in confined emulsions, found finite shear rates in nominally unyielded regions
   - **Bocquet et al. (2009)** [2]_: Developed kinetic theory linking cooperativity to plastic rearrangements
   - **Coussot, Ovarlez et al. (2009-2012)** [3]_ [4]_: Extended to wide-gap Couette, thixotropy, and transient flows

The model has been validated extensively for:
   - Dense emulsions (droplet diameter :math:`d` → :math:`\xi \sim 3-5d`)
   - Carbopol microgels
   - Colloidal suspensions near jamming

----

Physical Foundations
--------------------

Cooperativity in Soft Glasses
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In soft glassy materials, plastic deformation occurs through local rearrangements of mesoscopic "elements" (droplets, particles, bubbles). Unlike in crystalline solids, these rearrangements are **cooperative**: a yielding event in one region induces stress perturbations that can trigger rearrangements in neighbors.

The cooperativity length :math:`\xi` characterizes this coupling:

.. math::

   \xi \sim 3-10 \times (\text{particle size})

For example:
   - Emulsions with 10 :math:`\mu\text{m}` droplets: :math:`\xi \sim 30\text{--}100~\mu\text{m}`
   - Colloidal glasses with 1 :math:`\mu\text{m}` particles: :math:`\xi \sim 3\text{--}10~\mu\text{m}`

When the flow geometry (gap :math:`H`) is comparable to :math:`\xi`, strong confinement effects emerge.

Stress Homogeneity in Planar Shear
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In low Reynolds number flows (creeping limit), momentum balance requires:

.. math::

   \nabla \cdot \boldsymbol{\sigma} = 0

For simple shear in a planar geometry (gap direction :math:`y`):

.. math::

   \frac{\partial \sigma}{\partial y} = 0 \quad \Rightarrow \quad \sigma(y, t) = \Sigma(t) \quad \text{(uniform)}

**The stress is spatially uniform**, even when the material is heterogeneous. Spatial heterogeneity arises only in the shear rate:

.. math::

   \dot{\gamma}(y, t) = f(y, t) \cdot \Sigma(t)

This decoupling is central to the model: the fluidity field :math:`f(y, t)` carries all spatial information.

Local Fluidity Function
~~~~~~~~~~~~~~~~~~~~~~~

The **local fluidity** :math:`f_{\rm loc}(\sigma)` represents what the fluidity would be at stress :math:`\sigma` in a homogeneous, infinitely large sample. It is typically derived from the Herschel-Bulkley law:

.. math::

   f_{\rm loc}(\sigma) = \left(\frac{|\sigma| - \tau_y}{k}\right)^{1/n} \cdot \frac{\Theta(|\sigma| - \tau_y)}{|\sigma|}

For a Bingham fluid (:math:`n = 1`):

.. math::

   f_{\rm loc}(\sigma) = \frac{|\sigma| - \tau_y}{\eta_{\rm bg} \cdot |\sigma|} \cdot \Theta(|\sigma| - \tau_y)

where :math:`\Theta` is the Heaviside function, :math:`\tau_y` is the yield stress, and :math:`\eta_{\rm bg}` is the background (plastic) viscosity.

.. tip:: **Key Physical Intuition**

   Think of :math:`\xi` as the "communication range" of the microstructure:

   - **Small** :math:`\xi` (or large gap :math:`H/\xi \gg 1`): Flow approaches the local (bulk) behavior
   - **Large** :math:`\xi` (or narrow gap :math:`H/\xi \sim 1`): Strong nonlocal effects, homogenization

----

Mathematical Formulation
------------------------

Governing PDE
~~~~~~~~~~~~~

The nonlocal fluidity model consists of a reaction-diffusion equation for :math:`f(y, t)`:

.. math::
   :label: nonlocal-pde

   \frac{\partial f}{\partial t} = \underbrace{\frac{f_{\rm loc}(\Sigma) - f}{\theta}}_{\text{local relaxation}} + \underbrace{\frac{\xi^2}{\theta} \frac{\partial^2 f}{\partial y^2}}_{\text{cooperativity diffusion}}

where:
   - :math:`\theta` is the structural reorganization time (analogous to :math:`\tau_{\rm age}`)
   - :math:`\xi^2/\theta` is the fluidity diffusivity :math:`D_f` (equivalently :math:`\theta\,\partial_t f = f_{\rm loc}-f+\xi^2\partial_y^2 f`); a linear Neumann mode :math:`\cos(m\pi y/H)` decays at rate :math:`(1+\xi^2 m^2\pi^2/H^2)/\theta`

Strain Rate Field
~~~~~~~~~~~~~~~~~

Given the fluidity profile :math:`f(y, t)` and uniform stress :math:`\Sigma(t)`:

.. math::
   :label: strain-rate-field

   \dot{\gamma}(y, t) = f(y, t) \cdot \Sigma(t)

Global Constraints
~~~~~~~~~~~~~~~~~~

**Rate-controlled** (imposed global shear rate :math:`\bar{\dot{\gamma}}`):

The gap-averaged shear rate must match the imposed value:

.. math::

   \bar{\dot{\gamma}}(t) = \frac{1}{H} \int_0^H \dot{\gamma}(y, t) \, dy = \Sigma(t) \cdot \bar{f}(t)

where :math:`\bar{f}(t) = \frac{1}{H} \int_0^H f(y, t) \, dy`. Thus:

.. math::
   :label: rate-control

   \Sigma(t) = \frac{\bar{\dot{\gamma}}(t)}{\bar{f}(t)}

**Stress-controlled** (imposed stress :math:`\Sigma_0`):

The stress is given directly; the shear rate follows from :math:`\dot{\gamma} = f \Sigma_0`.

Boundary Conditions
~~~~~~~~~~~~~~~~~~~

**Neumann (no-flux):**

.. math::

   \left.\frac{\partial f}{\partial y}\right|_{y=0, H} = 0

Physical meaning: No fluidity transport across walls. Used for idealized smooth boundaries.

**Dirichlet (wall fluidity):**

.. math::

   f(0, t) = f_w, \quad f(H, t) = f_w

Physical meaning: Enhanced fluidity at walls due to boundary slip or wall roughness effects. Captures apparent slip in concentrated systems.

**Mixed conditions** are possible (e.g., Dirichlet at one wall, Neumann at the other).

Steady-State BVP
~~~~~~~~~~~~~~~~

At steady state (:math:`\partial_t f = 0`), the PDE becomes an elliptic boundary value problem:

.. math::
   :label: steady-bvp

   \xi^2 \frac{d^2 f}{d y^2} + f_{\rm loc}(\Sigma) - f = 0

with appropriate BCs. The stress :math:`\Sigma` is determined self-consistently from the rate constraint.

**Solution form** (for Neumann BCs and constant :math:`f_{\rm loc}`):

.. math::

   f(y) = f_{\rm loc} + (f_w - f_{\rm loc}) \cdot \frac{\cosh((y - H/2)/\xi)}{\cosh(H/(2\xi))}

The fluidity profile interpolates between :math:`f_{\rm loc}` in the bulk and :math:`f_w` at walls, with boundary layer thickness :math:`\sim \xi`.

----

Protocol-Specific Equations
---------------------------

Rotation (Steady-State Flow Curve)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Protocol:** Constant imposed global shear rate :math:`\bar{\dot{\gamma}}`. Wait for steady state.

**Equations:**

.. math::

   \xi^2 \frac{d^2 f}{d y^2} = f - f_{\rm loc}(\Sigma)

with boundary conditions (e.g., Neumann or Dirichlet).

**Constraint:**

.. math::

   \Sigma = \frac{\bar{\dot{\gamma}}}{\bar{f}}

**Behavior:**
   - For :math:`H/\xi \gg 1`: Approaches local (bulk) flow curve
   - For :math:`H/\xi \sim 1`: Enhanced apparent fluidity, reduced apparent yield stress
   - **Apparent slip**: At low :math:`\bar{\dot{\gamma}}`, fluidity near walls exceeds bulk, creating velocity jumps
   - **No sharp yielding**: Smooth transition from solid-like to flowing

Shear Banding
~~~~~~~~~~~~~

**When can banding occur?** In the nonlocal PDE class, if the local constitutive curve
:math:`\sigma_{\rm loc}(\dot{\gamma})` is **non-monotonic** and the fluidity field is non-uniform,
coexisting bands with different local shear rates can form, with an interface of width
:math:`\sim \xi` and no velocity discontinuity.

The shipped model does not realise this: the local closure is Herschel-Bulkley (monotonic) and the
initial fluidity is uniform, so the public protocols return homogeneous flow, and
``is_banding()`` reports no band.

Start-Up Shear
~~~~~~~~~~~~~~

**Protocol:** Apply constant :math:`\bar{\dot{\gamma}} = \dot{\gamma}_0` at :math:`t = 0` from rest.

**PDE:**

.. math::

   \partial_t f = \frac{f_{\rm loc}(\Sigma(t)) - f}{\theta} + \frac{\xi^2}{\theta} \partial_y^2 f

with :math:`\Sigma(t)` determined from the rate constraint at each time step.

**Initial condition:** :math:`f(y, 0) = f_{\rm eq}` (uniform, solid-like)

**Behavior:**
   - The shipped model keeps :math:`f(y,t)` uniform (uniform initial condition, no-flux walls), so this reduces
     to the local fluidity ODE
   - **Stress overshoot** if :math:`\theta` is large
   - A non-uniform initial fluidity would not give a heterogeneous steady profile either: every non-uniform mode decays (at least at :math:`1/\theta`). A steady heterogeneous profile needs spatially varying forcing (wall fluidity, a non-uniform local fluidity), which the shipped PDE does not include

Stress Relaxation
~~~~~~~~~~~~~~~~~

**Protocol:** Step strain :math:`\gamma_0` at :math:`t = 0`, then :math:`\bar{\dot{\gamma}} = 0`.

**PDE for** :math:`t > 0`:

.. math::

   \partial_t f = -\frac{f}{\theta} + \frac{\xi^2}{\theta} \partial_y^2 f \quad \text{(assuming } f_{\rm loc}(\sigma < \tau_y) = 0\text{)}

**Behavior:**
   - Fluidity decays (aging)
   - **Non-exponential relaxation** due to diffusion smoothing
   - Stress decay: :math:`\Sigma(t) \sim \exp\left(-\int_0^t \bar{f}(s) \, ds\right)`

.. note::

   Nonlocal fluidity models are primarily designed for driven shear flows.
   For pure relaxation, the homogeneous (local) model is often sufficient
   unless spatial pre-history (e.g., banded initial state) is important.

Creep
~~~~~

**Protocol:** Constant stress :math:`\Sigma_0` applied at :math:`t = 0`.

**PDE:**

.. math::

   \partial_t f = \frac{f_{\rm loc}(\Sigma_0) - f}{\theta} + \frac{\xi^2}{\theta} \partial_y^2 f

**Strain rate and strain:**

.. math::

   \bar{\dot{\gamma}}(t) = \Sigma_0 \cdot \bar{f}(t), \qquad
   \gamma(t) = \frac{\Sigma_0}{G} + \Sigma_0 \int_0^t \bar{f}(s)\,ds

The :math:`\Sigma_0/G` term is the instantaneous elastic strain of the step stress; ``G``
enters creep fits only through it.

**Behavior:**
   - **Bifurcation**:
      - :math:`\Sigma_0 < \tau_y`: :math:`f \to 0` everywhere (arrest)
      - :math:`\Sigma_0 > \tau_y`: :math:`f \to f_{\rm loc}(\Sigma_0)` (flow)
   - **Delayed fluidization** near :math:`\tau_y`: long induction time from the local fluidity dynamics
   - Spatial heterogeneity (walls yielding before the centre) needs a non-uniform initial fluidity and does
     not occur in the shipped protocols

Oscillatory Shear (SAOS and LAOS)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Protocol:**

.. math::

   \bar{\dot{\gamma}}(t) = \gamma_0 \omega \cos(\omega t)

**Full time-space PDE** must be integrated numerically.

.. _fluidity-nonlocal-saos-scope:

**SAOS (Small Amplitude): what the** ``oscillation`` **fit estimates**
   - The ``oscillation`` kernel is a Maxwell law with :math:`\lambda = 1/(G f_{\rm eq})`:
     :math:`G^* = G\, i\omega\lambda/(1 + i\omega\lambda)`. It uses only ``G`` and ``f_eq``; ``theta``,
     ``xi`` and the HB parameters do not enter, and the fit optimises ``(G, f_eq)`` only.
   - Reference state: the uniform initial field :math:`f = f_{\rm eq}`. Under the PDE, at stress far
     below :math:`\tau_y`, the field relaxes toward :math:`f_{\rm loc}(\sigma \approx 0) = 0` on the time
     scale :math:`\theta`. The kernel is therefore the response of a test that lasts much less than
     :math:`\theta`. With the default parameters (:math:`\theta = 10` s) and a below-yield amplitude
     (:math:`G\gamma_0 = 1` Pa :math:`< \tau_y`), the first ``laos`` cycle at :math:`\omega = 100` rad/s agrees
     with the kernel within 0.1%.
   - For tests longer than :math:`\theta` the PDE gives an elastic solid, not the Maxwell kernel: at
     :math:`\omega = 0.01` rad/s the third ``laos`` cycle gives :math:`G' \approx G`, :math:`G'' \approx 80` Pa,
     where the kernel gives :math:`G' \approx 100` Pa, :math:`G'' \approx 10^4` Pa. There is no diffusive :math:`\sqrt{\omega}` loss term in the
     shipped model (the field stays uniform).
   - Parameter transfer: ``G`` is the same modulus in every protocol. ``f_eq`` from a SAOS fit describes
     the initial field only; it does not set the long-time or transient fluidity, which relax toward
     :math:`f_{\rm loc}(\sigma)` and are governed by ``theta`` and the HB parameters.

**LAOS (Large Amplitude):**
   - Intracycle fluidity variations in time (uniform in :math:`y` in the shipped model)
   - Intracycle banding would need a non-uniform fluidity field and is not produced by the shipped protocols
   - At high amplitudes: Cooperativity homogenizes flow
   - Higher harmonics in stress response

.. note::

   **Protocol inputs.** ``startup`` needs ``gamma_dot`` and ``creep`` needs ``sigma_applied``, passed to
   ``predict``/``fit`` or cached by a previous fit of the same protocol; otherwise ``FluidityNonlocal`` raises
   ``ValueError`` (an explicit ``0.0`` is a valid load).

Timescale Hierarchy and Regime Classification
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The transient behavior of the nonlocal fluidity model is governed by the competition
between two characteristic timescales:

**Characteristic Timescales:**

1. **Thixotropic time** :math:`\theta` (reorganization time):

   - Timescale for local fluidity to relax toward :math:`f_{\rm loc}(\sigma)`
   - Governs how fast the microstructure responds to stress changes
   - Typical values: :math:`\theta \sim 0.1-100` s

2. **Diffusion time** :math:`t_{\rm diff} = H^2/D_f = \theta\,(H/\xi)^2`:

   - Timescale for fluidity gradients to homogenize across the gap
   - Derived from the diffusivity :math:`D_f = \xi^2/\theta` acting over distance :math:`H`
   - :math:`\xi` is a length, so :math:`\xi^2/\theta` has units :math:`\mathrm{m^2/s}`

3. **Observation timescale** :math:`t_{\rm obs}`:

   - Protocol-dependent: startup time, oscillation period :math:`2\pi/\omega`, creep duration
   - Determines which physical processes are observable

**Dimensionless Control Parameter:**

Because the diffusivity :math:`D_f=\xi^2/\theta` carries the same :math:`1/\theta` as the local
relaxation, :math:`\theta` cancels from every ratio of the two processes. The diffusion time is always
:math:`t_{\rm diff} = \theta\,(H/\xi)^2`, and the spatial character is set by the gap in units of the
cooperativity length alone:

.. math::

   \frac{t_{\rm diff}}{\theta} = \left(\frac{H}{\xi}\right)^2

**Linearised decay of a non-uniform profile.** At fixed stress a deviation
:math:`\delta f = \sum_n a_n(t)\cos(n\pi y/H)` obeys

.. math::

   \dot a_n = -\frac{1}{\theta}\left[1 + \left(\frac{n\pi\xi}{H}\right)^2\right] a_n ,

so every mode decays at least as fast as the local rate :math:`1/\theta`; diffusion only speeds up
short wavelengths (the :math:`n`-th mode by the factor :math:`1+(n\pi\xi/H)^2`). A non-uniform initial
profile therefore **decays** on a time of order :math:`\theta` and does not persist; sustained spatial
structure needs forcing (a non-uniform local fluidity, wall fluidity), which the shipped protocols do not
supply.

**Regime Classification (by** :math:`H/\xi` **only):**

.. list-table::
   :header-rows: 1
   :widths: 20 35 45

   * - Regime
     - Condition
     - Physical Behavior
   * - **Local (wide gap)**
     - :math:`H/\xi \gg 1`
     - Diffusion changes the fluidity only within :math:`\sim\xi` of boundaries or of imposed
       inhomogeneities; the bulk follows the local model.
   * - **Cooperative (narrow gap)**
     - :math:`H/\xi \lesssim 1`
     - Diffusion acts across the whole gap within one :math:`\theta`; the fluidity is quasi-uniform
       and confinement alters the apparent flow curve.

**Practical Implications:**

For a typical experiment with :math:`\xi = 50~\mu\text{m}` and :math:`H = 1` mm,
:math:`H/\xi = 20` and :math:`t_{\rm diff} = 400\,\theta` for **any** :math:`\theta` (400 s for
:math:`\theta = 1` s, 40 000 s for :math:`\theta = 100` s). The diffusive contribution to the
decay rate of the slowest mode is :math:`(\pi\xi/H)^2 \approx 0.025` of the local rate
:math:`1/\theta`, so the gap behaves as a wide-gap (local) system whatever the value of :math:`\theta`.

**Protocol-Specific Considerations:**

- **Startup, creep, relaxation**: the shipped protocols start from a uniform fluidity, so there is
  nothing for diffusion to act on and the evolution is that of the local fluidity ODE.

- **Oscillatory at** :math:`\omega \gg 1/\theta`: the fluidity cannot follow the oscillation and stays
  near its previous value (uniform in the shipped protocols).

- **Oscillatory at** :math:`\omega \ll 1/\theta`: the fluidity tracks the stress quasi-statically and
  approaches local equilibrium each cycle.

----

Numerical Implementation
------------------------

Spatial Discretization
~~~~~~~~~~~~~~~~~~~~~~

The implementation uses finite differences on a vertex-centred grid whose end nodes sit on the walls, with :math:`N_y` grid points:

.. math::

   y_i = i\,\Delta y, \quad i = 0,\dots,N_y-1, \quad \Delta y = H / (N_y - 1)

**Laplacian with Neumann BCs:**

.. code-block:: python

   def laplacian_neumann(f, dy):
       # interior: (f[i+1] - 2 f[i] + f[i-1]) / dy^2
       lap = (jnp.roll(f, -1) - 2*f + jnp.roll(f, 1)) / dy**2
       # walls (nodes 0 and N-1): ghost points reflect, f[-1]=f[1], f[N]=f[N-2]
       lap = lap.at[0].set(2*(f[1] - f[0]) / dy**2)
       return lap.at[-1].set(2*(f[-2] - f[-1]) / dy**2)

**Resolution requirement:** :math:`\Delta y < \xi / 3` to resolve boundary layers.

Time Integration
~~~~~~~~~~~~~~~~

The implementation integrates the stress and fluidity-field system with the adaptive explicit
Diffrax ``Dopri5`` solver and a PID step-size controller (``rtol=1e-5``, ``atol=1e-7``). The
fixed-step explicit Euler update below is illustrative only (it is not what the model runs):

.. code-block:: python

   @jax.jit
   def step_nonlocal(f, dt, Sigma, params, dy):
       f_target = f_loc_bingham(Sigma, params)
       reaction = (f_target - f) / params.theta
       diffusion = (params.xi**2 / params.theta) * laplacian_neumann(f, dy)
       f_new = f + dt * (reaction + diffusion)
       return f_new

**Stability of the illustrative Euler update** at fixed stress: the reaction and diffusion terms add,
the largest eigenvalue of the wall-reflected Laplacian is :math:`4/\Delta y^2`, so
:math:`\Delta t < 2/\left(1/\theta + 4D_f/\Delta y^2\right) = 2\theta/(1 + 4\xi^2/\Delta y^2)`,
which reduces to :math:`\theta\,\Delta y^2/(2\xi^2)` for :math:`\Delta y \ll \xi`. This bound belongs to the
illustrative Euler update only. The shipped solver is adaptive Diffrax Dopri5, which has a different stability
region and chooses its own steps from the error tolerances; the Euler bound is shown only to indicate the
stiffness scale of the stencil.

Self-Consistent Rate Control
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For rate-controlled protocols, :math:`\Sigma(t)` must be updated at each step:

.. code-block:: python

   def update_stress(f, gdot_bar, G):
       f_bar = jnp.mean(f)
       return G * gdot_bar / jnp.maximum(f_bar, 1e-12)

----

Governing Equations
-------------------

Core PDE System
~~~~~~~~~~~~~~~

The Nonlocal Fluidity Model is governed by a reaction-diffusion partial differential equation coupled to the momentum balance:

**Fluidity Evolution PDE:**

.. math::

   \frac{\partial f(y, t)}{\partial t} = \frac{f_{\rm loc}(\Sigma(t)) - f(y, t)}{\theta} + \frac{\xi^2}{\theta} \frac{\partial^2 f(y, t)}{\partial y^2}

**Momentum Balance (Stress Uniformity):**

.. math::

   \frac{\partial \sigma}{\partial y} = 0 \quad \Rightarrow \quad \sigma(y, t) = \Sigma(t) \quad \text{(uniform)}

**Constitutive Relation:**

.. math::

   \dot{\gamma}(y, t) = f(y, t) \cdot \Sigma(t)

**Boundary Conditions** (Neumann no-flux):

.. math::

   \left.\frac{\partial f}{\partial y}\right|_{y=0, H} = 0

**Global Constraint** (rate-controlled):

.. math::

   \bar{\dot{\gamma}}(t) = \frac{1}{H} \int_0^H \dot{\gamma}(y, t) \, dy = \Sigma(t) \bar{f}(t) \quad \Rightarrow \quad \Sigma(t) = \frac{\bar{\dot{\gamma}}(t)}{\bar{f}(t)}

These equations couple spatial diffusion (:math:`(\xi^2/\theta) \nabla^2 f`) with local relaxation dynamics, producing spatial heterogeneity in flow even under uniform stress.

----

What You Can Learn
------------------

From fitting Nonlocal Fluidity to experimental data, you can extract insights about cooperativity, confinement effects, shear banding, and spatial heterogeneity in yield-stress fluids.

Parameter Interpretation
~~~~~~~~~~~~~~~~~~~~~~~~

:math:`\xi` **(Cooperativity Length)**:
   Characteristic length scale over which plastic rearrangements induce cooperative flow in neighboring regions.
   *For graduate students*: :math:`\xi \sim 3`-10 × d_particle (colloidal cage size, droplet diameter). Governs fluidity diffusion via :math:`\partial f/\partial t = \ldots + (\xi^2/\theta) \nabla^2 f`. Dimensionless confinement ratio :math:`H/\xi` controls bulk (:math:`H/\xi \gg 10`) vs nonlocal (:math:`H/\xi \sim 1`-10) regimes. Shear band interface width :math:`\sim \xi`. Relates to correlation length of yielding events.
   *For practitioners*: Measure from gap-dependent flow curves: :math:`\sigma_{y,\text{app}}(H) = \sigma_{y,\text{bulk}} \cdot [1 - c(\xi/H)]`. Typical values: emulsions (10 :math:`\mu\text{m}` droplets) :math:`\xi \sim 30\text{--}50` :math:`\mu\text{m}`, colloidal glasses :math:`\xi \sim 1\text{--}10` :math:`\mu\text{m}`. Critical for microfluidic design (:math:`H < 10\xi` shows strong confinement).

:math:`\theta` **(Reorganization Time)**:
   Timescale for local structural equilibration, analogous to :math:`\tau_{age}` in local model.
   *For graduate students*: Competes with the diffusive timescale :math:`t_{\text{diff}} = H^2/D_f = \theta\,(H/\xi)^2`. Because :math:`D_f` carries the same :math:`1/\theta`, the ratio :math:`t_{\text{diff}}/\theta = (H/\xi)^2` does not depend on :math:`\theta`. Non-uniform modes decay at least at the local rate :math:`1/\theta`; diffusion adds a factor :math:`1+(n\pi\xi/H)^2`, which is negligible for :math:`H/\xi \gg 1` and substantial for :math:`H/\xi \lesssim 1`. Fluidity diffusivity :math:`D_f = \xi^2/\theta`.
   *For practitioners*: Extract from startup dynamics. Typical: :math:`\theta = 0.1\text{--}100` s. Changing :math:`\theta` alone rescales every time (local relaxation and diffusion) by the same factor and does not change how far the profile homogenizes; the degree of homogenization is set by :math:`(\xi/H)^2` (and by the observation time measured in units of :math:`\theta`).

**H (Gap Width)**:
   Geometric parameter controlling confinement effects via dimensionless ratio H/:math:`\xi`.
   *For graduate students*: Key control parameter. :math:`H/\xi \gg 10` recovers bulk/local behavior. :math:`H/\xi \sim 1\text{--}10` exhibits enhanced apparent fluidity, reduced yield stress. :math:`H/\xi < 1` = fully cooperative homogenized flow. Universal confinement scaling: :math:`\sigma_{y,\text{app}}/\sigma_{y,\text{bulk}} \sim f(H/\xi)`.
   *For practitioners*: Perform gap-dependent measurements to extract :math:`\xi`. For processing, :math:`H > 10\xi` ensures bulk-like behavior. Narrower gaps (microfluidics, thin films) require nonlocal modeling.

**f_w (Wall Fluidity, Dirichlet BC)**:
   Enhanced fluidity at walls due to boundary slip or roughness effects.
   *For graduate students*: Boundary condition: f(y=0,H) = f_w. Physical origin: wall-particle interactions, reduced coordination at boundaries. Creates fluidity boundary layers with thickness :math:`\sim \xi`. Controls apparent slip velocity :math:`v_{\text{slip}} \sim \xi \cdot f_w \cdot \sigma`.
   *For practitioners*: Fit from velocity profiles or apparent slip measurements. f_w = 0 (no-flux Neumann BC) vs f_w > 0 (slip). Roughness or surfactants modify f_w.

Material Classification
~~~~~~~~~~~~~~~~~~~~~~~

.. list-table:: Material Classification from Nonlocal Fluidity Parameters
   :header-rows: 1
   :widths: 20 20 30 30

   * - Parameter Range
     - Material Behavior
     - Typical Materials
     - Processing Implications
   * - H/:math:`\xi` > 10
     - Bulk regime (local model sufficient)
     - Concentrated emulsions in wide gaps
     - Standard rheometry applicable
   * - H/:math:`\xi` = 1-10
     - Nonlocal regime (strong confinement)
     - Colloidal pastes in microchannels, thin films
     - Gap-dependent yield stress, apparent slip
   * - H/:math:`\xi` < 1
     - Fully cooperative (homogenized)
     - Nanofluidics, ultra-thin coatings
     - No true yielding, enhanced flow
   * - :math:`\xi` = 10-100 :math:`\mu\text{m}`
     - Mesoscale cooperativity
     - Emulsions, foams, microgels
     - Moderate confinement sensitivity
   * - :math:`\xi` < 1 :math:`\mu\text{m}`
     - Microscale cooperativity
     - Dense colloidal glasses, molecular gels
     - Weak confinement (bulk-like at macro scale)

Confinement Effects and :math:`\xi` Extraction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When the gap width :math:`H` becomes comparable to the cooperativity length :math:`\xi`,
strong confinement effects emerge that modify both the apparent yield stress and the
overall flow behavior. These effects provide a direct route to measuring :math:`\xi`
experimentally.

**Confinement Scaling Laws:**

The apparent yield stress depends on the confinement ratio :math:`H/\xi`:

.. math::

   \sigma_{y,\text{app}}(H) = \sigma_{y,\text{bulk}} \cdot g\left(\frac{H}{\xi}\right)

where the scaling function :math:`g(x)` captures the crossover:

- :math:`H/\xi \gg 1` (bulk limit): :math:`g \to 1`, recovers intrinsic yield stress
- :math:`H/\xi \sim 1` (strong confinement): :math:`g < 1`, reduced apparent yield
- :math:`H/\xi \ll 1` (fully cooperative): Flow approaches plug-like (no true yielding)

A practical approximation for intermediate confinement:

.. math::

   \sigma_{y,\text{app}}(H) \approx \sigma_{y,\text{bulk}} \left(1 - c\frac{\xi}{H}\right)

where :math:`c \approx 1-2` is a geometry-dependent constant.

**Flow Curve Modification:**

The full flow curve is modified in confinement. At fixed global shear rate
:math:`\bar{\dot{\gamma}}`, the measured stress :math:`\Sigma` deviates from
bulk predictions when :math:`H \lesssim 10\xi`:

.. math::

   \Sigma(H) = \frac{\bar{\dot{\gamma}}}{\bar{f}(H)}

where the gap-averaged fluidity :math:`\bar{f}(H)` exceeds the local (bulk) value
due to enhanced fluidity at walls and boundary layers of thickness :math:`\sim \xi`.

**Experimental Protocol for** :math:`\xi` **Extraction:**

1. **Multi-gap measurements**: Acquire steady-state flow curves at 3-5 gap widths
   spanning :math:`H = 0.1-10` mm (or :math:`H/\xi \approx 1-100`)

2. **Extract apparent yield stress**: For each gap, fit the low-shear plateau or
   use extrapolation (e.g., from :math:`\sigma(\dot{\gamma} \to 0)`)

3. **Plot** :math:`\sigma_{y,\text{app}}` vs. :math:`1/H`:

   .. code-block:: python

      import numpy as np
      from scipy.optimize import curve_fit

      # Data: gap widths (m) and apparent yield stresses (Pa)
      H_values = np.array([0.1e-3, 0.3e-3, 0.5e-3, 1e-3, 5e-3])
      sigma_y_app = np.array([45, 52, 58, 63, 68])

      # Fit: σ_y,app = σ_y,bulk * (1 - c*ξ/H)
      def confinement_model(H, sigma_bulk, c_xi):
          return sigma_bulk * (1 - c_xi / H)

      popt, _ = curve_fit(confinement_model, H_values, sigma_y_app,
                          p0=[70, 50e-6], bounds=([0, 0], [200, 1e-3]))
      sigma_y_bulk, c_times_xi = popt
      xi_estimate = c_times_xi / 1.5  # Assuming c ≈ 1.5 for Couette
      print(f"Bulk yield stress: {sigma_y_bulk:.1f} Pa")
      print(f"Cooperativity length: {xi_estimate*1e6:.1f} μm")

4. **Validate**: Compare extracted :math:`\xi` with particle/droplet size
   (expect :math:`\xi \approx 3-10 \times d`)

**Typical** :math:`\xi` **Values by Material:**

.. list-table::
   :header-rows: 1
   :widths: 35 25 25 15

   * - Material
     - Particle/Droplet Size
     - Expected :math:`\xi`
     - :math:`\xi`/d Ratio
   * - Concentrated emulsions
     - 1-20 :math:`\mu\text{m}`
     - 5-100 :math:`\mu\text{m}`
     - 3-5
   * - Colloidal glasses
     - 0.1-1 :math:`\mu\text{m}`
     - 0.5-5 :math:`\mu\text{m}`
     - 3-10
   * - Microgels (Carbopol)
     - 1-10 :math:`\mu\text{m}`
     - 5-50 :math:`\mu\text{m}`
     - 3-8
   * - Foams
     - 50-500 :math:`\mu\text{m}`
     - 200-2000 :math:`\mu\text{m}`
     - 3-5

**Geometric Considerations:**

The scaling function :math:`g(H/\xi)` and constant :math:`c` depend on geometry:

- **Planar channel (parallel plates)**: Stress is exactly uniform; :math:`c \approx 1-2`
- **Cylindrical Couette**: Curvature introduces stress gradient :math:`\sigma \propto 1/r^2`.
  For narrow gaps (:math:`(R_o - R_i)/R_i \ll 1`), planar approximation is valid.
  For wide gaps, explicit curvature corrections are needed.
- **Curvature threshold**: Curvature matters when :math:`(R_o - R_i)/R_i > 0.1`

.. note::

   When using Couette geometry with significant curvature, the stress varies across
   the gap by :math:`\Delta\sigma/\sigma \approx 2(R_o - R_i)/R_i`. For accurate
   :math:`\xi` extraction, either use narrow-gap approximation or full 2D modeling.

----

Parameters
----------

.. list-table:: Parameters
   :header-rows: 1
   :widths: 12 12 10 16 50

   * - Name
     - Symbol
     - Units
     - Bounds
     - Notes
   * - ``G``
     - :math:`G`
     - Pa
     - :math:`G > 0`
     - Elastic modulus
   * - ``tau_y``
     - :math:`\tau_y`
     - Pa
     - :math:`\tau_y \geq 0`
     - Yield stress
   * - ``K``
     - :math:`K`
     - Pa·s\ :sup:`n`
     - :math:`K > 0`
     - Flow consistency (Herschel-Bulkley K parameter)
   * - ``n_flow``
     - :math:`n_{\rm flow}`
     - —
     - :math:`0.1 \leq n \leq 2`
     - Flow exponent (Herschel-Bulkley n parameter)
   * - ``f_eq``
     - :math:`f_{\rm eq}`
     - 1/(Pa·s)
     - :math:`f_{\rm eq} \geq 0`
     - Equilibrium fluidity at rest
   * - ``f_inf``
     - :math:`f_\infty`
     - 1/(Pa·s)
     - :math:`f_\infty > 0`
     - Infinite-shear fluidity (rejuvenation limit)
   * - ``theta``
     - :math:`\theta`
     - s
     - :math:`\theta > 0`
     - Structural reorganization time (aging timescale)
   * - ``a``
     - :math:`a`
     - —
     - :math:`a \geq 0`
     - Rejuvenation amplitude
   * - ``n_rejuv``
     - :math:`n_{\rm rejuv}`
     - —
     - :math:`0 \leq n \leq 2`
     - Rejuvenation exponent
   * - ``xi``
     - :math:`\xi`
     - m
     - :math:`\xi > 0`
     - Cooperativity length; typically 3-10x particle size

.. note::

   The gap width ``H`` is a **constructor argument** (``gap_width``), not a fittable
   parameter. Pass it when creating the model: ``FluidityNonlocal(N_y=64, gap_width=1e-3)``.

Parameter Interpretation
~~~~~~~~~~~~~~~~~~~~~~~~

**xi (Cooperativity Length):**
   - **Physical meaning**: Range of cooperative rearrangements
   - **Estimation**: :math:`\xi \approx 3-5d` where :math:`d` is particle/droplet diameter
   - **Typical values**:
      - Emulsions (10 :math:`\mu\text{m}` droplets): :math:`\xi \sim 30\text{--}50~\mu\text{m}`
      - Colloidal glasses: :math:`\xi \sim 1\text{--}10~\mu\text{m}`
   - **Measurement**: From confinement experiments (flow curve vs. gap width)

**theta (Reorganization Time):**
   - **Physical meaning**: Timescale for local structural equilibration
   - **Relation to aging**: :math:`\theta \sim \tau_{\rm age}` in kinetic models
   - **Typical values**: :math:`0.1 - 100` s

**H (Gap Width) and Confinement Ratio:**
   - Key dimensionless group: :math:`H / \xi`
   - :math:`H/\xi \gg 10`: Bulk behavior
   - :math:`H/\xi \sim 1-10`: Strong nonlocal effects
   - :math:`H/\xi < 1`: Fully cooperative (homogenized)

----

Validity and Assumptions
------------------------

Model Assumptions
~~~~~~~~~~~~~~~~~

1. **1D planar shear**: Gap direction :math:`y` only (Couette approximation)
2. **Stress homogeneity**: Momentum balance → uniform :math:`\sigma(y) = \Sigma`
3. **Constant cooperativity**: :math:`\xi` is stress-independent (simplification)
4. **Isotropic diffusion**: Same cooperativity in all directions
5. **Quasistatic deformation**: Inertia neglected

Data Requirements
~~~~~~~~~~~~~~~~~

- **Flow curves at multiple gaps**: :math:`\sigma(\bar{\dot{\gamma}})` for :math:`H = H_1, H_2, \ldots`
- **Velocity profiles** (if available): From NMR, PIV, or ultrasound velocimetry
- **Transient data**: Start-up curves, creep tests

Limitations
~~~~~~~~~~~

**Constant** :math:`\xi` **assumption:**
   In reality, :math:`\xi` may be stress-dependent [5]_:
   :math:`\xi(\sigma) \sim (|\sigma| - \tau_y)^{-\nu}`
   near the yield point.

**2D/3D geometries:**
   The model extends naturally, but computational cost increases.
   For Couette cells with curvature, stress is not strictly uniform.

**Temperature effects:**
   Thermal fluctuations may modify :math:`\xi` and :math:`\theta`.
   Temperature-dependent parameters are not included.

**Thixotropy:**
   For strongly thixotropic systems, couple to a structural parameter
   :math:`\lambda` (as in the local model).

----

Fitting Guidance
----------------

Parameter Initialization
~~~~~~~~~~~~~~~~~~~~~~~~

**Method 1: From confinement experiments**

**Step 1**: Measure flow curves :math:`\sigma(\bar{\dot{\gamma}})` at gaps :math:`H_1, H_2, \ldots`

**Step 2**: Plot apparent yield stress :math:`\sigma_y^{\rm app}(H)` vs. :math:`H`

**Step 3**: Fit to confinement scaling:
   :math:`\sigma_y^{\rm app}(H) = \sigma_y^{\rm bulk} \cdot [1 - c(\xi/H)]`

**Step 4**: Extract :math:`\xi` from the fitting constant :math:`c`

**Method 2: From velocity profiles**

**Step 1**: Measure :math:`v(y)` in wide-gap Couette or channel flow

**Step 2**: Compute shear rate :math:`\dot{\gamma}(y) = dv/dy`

**Step 3**: Invert local constitutive law to get :math:`f(y)` at known stress

**Step 4**: Fit exponential decay of :math:`f(y)` from walls → :math:`\xi`

Optimization Strategy
~~~~~~~~~~~~~~~~~~~~~

**Two-stage fitting:**

1. **Bulk parameters first**: Fit :math:`\tau_y, \eta_{\rm bg}` from wide-gap data
2. **Nonlocal parameters second**: Fit :math:`\xi, \theta, f_w` from narrow-gap or transient data

**Bayesian approach recommended** for :math:`\xi` due to strong correlations with other parameters.

Troubleshooting
~~~~~~~~~~~~~~~

.. list-table:: Fitting diagnostics
   :header-rows: 1
   :widths: 28 36 36

   * - Problem
     - Diagnostic
     - Solution
   * - Fitted :math:`\xi` too large
     - Comparable to gap :math:`H`
     - Include wider gap data
   * - Poor transient fits
     - Wrong :math:`\theta` or BCs
     - Try Dirichlet BCs with fitted :math:`f_w`
   * - Flow curve mismatch at low :math:`\dot{\gamma}`
     - BC effects dominant
     - Increase :math:`N_y` resolution; check :math:`f_w`
   * - Numerical instability
     - CFL violation
     - Reduce :math:`\Delta t`; use implicit solver
   * - No gap dependence observed
     - :math:`H/\xi \gg 10`
     - Material is in bulk limit; use local model

----

Usage
-----

Basic Example
~~~~~~~~~~~~~

.. code-block:: python

   import numpy as np
   from rheojax.models import FluidityNonlocal

   # Create model with geometry
   model = FluidityNonlocal(N_y=64, gap_width=1e-3)

   # Set physical parameters
   model.parameters.set_value("xi", 50e-6)     # 50 micron cooperativity length
   model.parameters.set_value("theta", 10.0)   # 10 s reorganization time
   model.parameters.set_value("tau_y", 50.0)   # 50 Pa yield stress
   model.parameters.set_value("K", 10.0)       # Consistency index

   # Compute flow curve
   gamma_dot = np.logspace(-3, 2, 50)
   sigma = model.predict(gamma_dot, test_mode='steady_shear')

   # Fluidity profile at the end of a transient run
   t = np.linspace(0, 50, 100)
   model.predict(t, test_mode='startup', gamma_dot=1.0)
   f_profile = model.get_fluidity_profile(-1)
   y_grid = np.linspace(0, 1e-3, f_profile.size)

Gap-Dependence Study
~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rheojax.models import FluidityNonlocal
   import numpy as np

   # Multiple gap widths
   gaps = [0.1e-3, 0.5e-3, 1e-3, 5e-3]  # 0.1 to 5 mm

   gamma_dot = np.logspace(-3, 2, 50)
   flow_curves = {}

   for H in gaps:
       model = FluidityNonlocal(N_y=64, gap_width=H)
       model.parameters.set_value("xi", 50e-6)
       model.parameters.set_value("theta", 10.0)
       model.parameters.set_value("tau_y", 50.0)
       model.parameters.set_value("K", 10.0)
       sigma = model.predict(gamma_dot, test_mode='steady_shear')
       flow_curves[H] = sigma
       print(f"Gap {H*1e3:.1f} mm: apparent yield stress = {sigma.min():.1f} Pa")

Transient Start-Up with Profiles
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rheojax.models import FluidityNonlocal
   import numpy as np
   import matplotlib.pyplot as plt

   model = FluidityNonlocal(N_y=64, gap_width=1e-3)

   # Start-up at constant shear rate
   t = np.linspace(0, 100, 1000)
   sigma = model.predict(t, test_mode='startup', gamma_dot=1.0)

   # Plot stress evolution
   plt.figure(figsize=(10, 6))
   plt.subplot(2, 1, 1)
   plt.plot(t, sigma)
   plt.xlabel('Time (s)')
   plt.ylabel('Stress (Pa)')
   plt.title('Startup Stress')

   # Final fluidity profile across the gap
   plt.subplot(2, 1, 2)
   f_final = model.get_fluidity_profile(-1)
   y_mm = np.linspace(0, 1e-3, f_final.size) * 1e3
   plt.plot(y_mm, f_final)
   plt.xlabel('y (mm)')
   plt.ylabel('Fluidity')
   plt.tight_layout()

Shear Banding Analysis
~~~~~~~~~~~~~~~~~~~~~~

``is_banding()``, ``get_shear_banding_metric()`` and ``get_banding_ratio()`` report on the last
simulated fluidity field. As a second check, compare the predictions at several
values of :math:`\xi`: because the fluidity stays uniform, the predictions do not depend on it.

----

See Also
--------

- :doc:`fluidity_local` — Homogeneous fluidity model (no spatial effects)
- :doc:`../sgr/sgr_conventional` — Soft Glassy Rheology with aging dynamics
- :doc:`../hl/hebraud_lequeux` — Hébraud-Lequeux diffusion-based model
- :doc:`../flow/herschel_bulkley` — Underlying local constitutive law

----

API References
--------------

- Module: :mod:`rheojax.models`
- Class: :class:`rheojax.models.FluidityNonlocal`

----

References
----------

.. [1] Goyon, J., Colin, A., Ovarlez, G., Ajdari, A., & Bocquet, L. "Spatial cooperativity in soft glassy flows."
   *Nature*, **454**, 84-87 (2008).
   https://doi.org/10.1038/nature07026

.. [2] Bocquet, L., Colin, A., & Ajdari, A. "Kinetic theory of plastic flow in soft glassy materials."
   *Physical Review Letters*, **103**, 036001 (2009).
   https://doi.org/10.1103/PhysRevLett.103.036001

.. [3] Goyon, J., Colin, A., & Bocquet, L. "How does a soft glassy material flow: finite size effects, non local rheology, and flow cooperativity."
   *Soft Matter*, **6**, 2668-2678 (2010).
   https://doi.org/10.1039/c001930e

.. [4] Ovarlez, G., Rodts, S., Chateau, X., & Coussot, P. "Phenomenology and physical origin of shear localization and shear banding in complex fluids."
   *Rheologica Acta*, **48**\ (8), 831-844 (2009).
   https://doi.org/10.1007/s00397-008-0344-6

.. [5] Kamani, K., Donley, G. J., & Rogers, S. A. "Unification of the rheological physics of yield stress fluids."
   *Physical Review Letters*, **126**, 218002 (2021).
   https://doi.org/10.1103/PhysRevLett.126.218002
.. [6] Picard, G., Ajdari, A., Lequeux, F., & Bocquet, L. "Slow flows of yield stress fluids: Complex spatiotemporal behavior within a simple elastoplastic model."
   *Physical Review E*, **71**, 010501(R) (2005).
   https://doi.org/10.1103/PhysRevE.71.010501

.. [7] Kamrin, K. & Koval, G. "Nonlocal constitutive relation for steady granular flow."
   *Physical Review Letters*, **108**, 178301 (2012).
   https://doi.org/10.1103/PhysRevLett.108.178301

.. [8] Henann, D. L. & Kamrin, K. "A predictive, size-dependent continuum model for dense granular flows."
   *Proceedings of the National Academy of Sciences*, **110**, 6730-6735 (2013).
   https://doi.org/10.1073/pnas.1219153110

.. [9] Balmforth, N. J., Frigaard, I. A., & Ovarlez, G. "Yielding to stress: Recent developments in viscoplastic fluid mechanics."
   *Annual Review of Fluid Mechanics*, **46**, 121-146 (2014).
   https://doi.org/10.1146/annurev-fluid-010313-141424

.. [10] Nicolas, A., Ferrero, E. E., Martens, K., & Barrat, J.-L. "Deformation and flow of amorphous solids: Insights from elastoplastic models."
   *Reviews of Modern Physics*, **90**, 045006 (2018).
   https://doi.org/10.1103/RevModPhys.90.045006


Further Reading
~~~~~~~~~~~~~~~

- Picard, G., Ajdari, A., Lequeux, F., & Bocquet, L. "Elastic consequences of a single plastic event."
  *European Physical Journal E*, **15**\ (4), 371-381 (2004).

- Jop, P., Mansard, V., Chaudhuri, P., Bocquet, L., & Colin, A. "Microscale rheology of a soft glassy material close to yielding."
  *Physical Review Letters*, **108**, 148301 (2012).

- Nicolas, A., Ferrero, E. E., Martens, K., & Barrat, J.-L. "Deformation and flow of amorphous solids: Insights from elastoplastic models."
  *Reviews of Modern Physics*, **90**, 045006 (2018).

- Benzi, R., Divoux, T., Barentin, C., Manneville, S., Aime, S., Cipelletti, L., Rosti, M. E., & Toschi, F.
  "Unified theoretical and experimental view on transient shear banding."
  *Physical Review Letters*, **123**, 248001 (2019).

- Fielding, S. M. "Triggers and signatures of shear banding in steady and time-dependent flows."
  *Journal of Rheology*, **60**\ (5), 821-834 (2016).
