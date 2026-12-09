.. _polymer_network_models:

=====================================================
Transient Polymer Network Models (TNT + VLB)
=====================================================

**Dynamic Crosslink Models for Associative Polymers, Micelles, and Gels**

Overview
========

Transient polymer networks are materials where crosslinks dynamically break and reform
on experimental timescales. Unlike permanent networks (rubbers), these materials exhibit
complex time-dependent behavior combining solid-like elasticity and liquid-like flow.

.. admonition:: Key Insight
   :class: tip

   Transient networks are characterized by two competing timescales:

   - **Network relaxation time** (:math:`\tau_{\text{net}}`): How quickly crosslinks reform
   - **Applied deformation rate** (:math:`1/\dot{\gamma}`): How quickly the material is deformed

   When :math:`\tau_{\text{net}} \ll 1/\dot{\gamma}`, the network relaxes faster than deformation → **liquid-like**

   When :math:`\tau_{\text{net}} \gg 1/\dot{\gamma}`, the network is frozen on deformation timescale → **solid-like**

RheoJAX provides two complementary theoretical frameworks with 9 total model variants:

**TNT Framework (5 variants)** — Discrete chain populations with kinetic equations

**VLB Framework (4 variants)** — Distribution tensor approach with continuum mechanics

Both frameworks predict identical phenomena (stress overshoot, shear thinning, non-Newtonian
flow) but use different mathematical formalisms. Choose based on your physical intuition
and modeling needs.

When to Use Transient Network Models
-------------------------------------

**Ideal for:**

- **Associative polymers**: Ionomers, hydrogels, supramolecular polymers
- **Wormlike micelles**: Surfactant solutions with reversible micellar scission
- **Telechelic polymers**: End-functionalized chains with reversible sticker associations
- **Vitrimers**: Covalent adaptable networks (see HVM/HVNM for dedicated vitrimer models)
- **Biological gels**: Protein networks with dynamic crosslinks (actin, fibrin)
- **Stress overshoot**: Materials showing transient stress peaks during startup shear
- **Shear thinning**: Viscosity decreasing with shear rate due to bond rupture

**Choose TNT when:**

- You think in terms of **discrete chain populations** (loops, bridges, etc.)
- You need **multiple relaxation modes** (multi-species networks)
- Your material has **distinct kinetic processes** (reptation + breakage in micelles)
- You want **simple analytical expressions** for SAOS

**Choose VLB when:**

- You prefer **tensor formulations** (continuum mechanics intuition)
- You need **force-sensitive kinetics** (Bell model for bond rupture)
- Your material shows **chain extensibility limits** (FENE stiffening)
- You want to model **spatial heterogeneity** (nonlocal variant)

Material Classification
-----------------------

.. list-table:: Transient Network Material Types
   :header-rows: 1
   :widths: 25 30 45

   * - Material Class
     - Crosslink Type
     - Example Systems
   * - **Associative Polymers**
     - Reversible physical bonds
     - Ionomers, supramolecular polymers, hydrogels
   * - **Wormlike Micelles**
     - Reversible scission/recombination
     - CTAB, CPyCl surfactant solutions
   * - **Telechelic Polymers**
     - End-group stickers
     - PEO-PPO-PEO (Pluronics), HEUR thickeners
   * - **Vitrimers**
     - Exchangeable covalent bonds
     - Polyester vitrimers (see HVM/HVNM for specialized models)
   * - **Biological Gels**
     - Protein crosslinks
     - Actin networks, fibrin gels

Theoretical Foundations
=======================

The Transient Network Concept
------------------------------

A transient network consists of polymer chains connected by **temporary crosslinks**
that can break and reform. Each crosslink has a characteristic **lifetime** :math:`\tau` before
detaching, and a characteristic **attachment time** before reforming.

.. math::

   \text{Network lifetime: } \tau_{\text{net}} = \frac{1}{k_d} \quad \text{where } k_d = \text{detachment rate}

The network's rheological behavior depends on how :math:`\tau_{\text{net}}` compares to experimental timescales:

**Small Amplitude Oscillatory Shear (SAOS):**

At low frequencies (:math:`\omega \ll k_d`): Material flows like a liquid, :math:`G'' > G'`

At high frequencies (:math:`\omega \gg k_d`): Network is frozen, elastic response, :math:`G' > G''`

Crossover frequency: :math:`\omega_c \approx k_d`

**Steady Shear Flow:**

At low shear rates (:math:`\dot{\gamma} \ll k_d`): Newtonian plateau viscosity

At high shear rates (:math:`\dot{\gamma} \gg k_d`): Shear thinning, if stretch accelerates bond breakage

**Startup Shear:**

Initial elastic response → stress overshoot (needs stretch-dependent breakage) → steady state flow

Overshoot magnitude controlled by chain stretch before bond rupture

Distribution Tensor Concept (VLB Framework)
-------------------------------------------

The VLB framework uses a **distribution tensor** :math:`\mu(t)` to represent the ensemble-averaged
end-to-end vector distribution of network chains:

.. math::

   \mu_{ij}(t) = \frac{\langle R_i R_j \rangle}{R_0^2}

where :math:`R` is the end-to-end vector and :math:`R_0` is the equilibrium length. The stress is:

.. math::

   \sigma = G_0 (\mu - I)

For an equilibrium network: :math:`\mu = I` (isotropic distribution)

Under deformation: :math:`\mu \neq I` (chains stretch/orient)

**Evolution equation** (stationary chains):

.. math::

   \frac{D\mu}{Dt} = \kappa \cdot \mu + \mu \cdot \kappa^T + k_d(I - \mu)

where:
   - :math:`D\mu/Dt`: Material derivative (advection with flow)
   - :math:`\kappa`: Velocity gradient tensor
   - :math:`k_d`: Detachment rate (broken chains reform unstretched at the same rate)

Attachment vs Detachment Kinetics
----------------------------------

**Constant Rate Model** (simplest):

.. math::

   k_d = \text{constant}

Suitable for: Weak forces, low strain rates, thermoactivated processes.
With linear chains this gives a constant steady shear viscosity and no startup overshoot.

**Force-Enhanced Detachment (Bell Model)**:

.. math::

   k_d = k_{d,0} \exp\left[\nu \left(\sqrt{\mathrm{tr}\,\mu / 3} - 1\right)\right]

where :math:`\nu` is the force sensitivity. Higher stretch → faster detachment → shear thinning

Suitable for: Load-bearing networks, materials with force-sensitive bonds

**FENE-P Extensibility Limit**:

.. math::

   \sigma = G_0 \, \frac{L_{\max}^2}{L_{\max}^2 - \mathrm{tr}\,\mu + 3} (\mu - I)

Chains stiffen as :math:`\mathrm{tr}\,\mu - 3` approaches :math:`L_{\max}^2`. In ``VLBVariant`` the
prefactor of :math:`(\mu - I)` also enters the relaxation term, :math:`k_d (I - f\mu)`.

Suitable for: Materials showing strain stiffening at large deformations

TNT Framework (5 Variants)
===========================

TNT models describe the network as **discrete populations** of chains with different
states or kinetics. Total stress is the sum over all populations.

TNT SingleMode — Basic Transient Network
-----------------------------------------

The simplest transient network model: one population of chains with a constant bond
lifetime by default. Stretch-dependent breakage is selected with ``breakage=``.

.. code-block:: python

   from rheojax.models import TNTSingleMode

   model = TNTSingleMode()
   model.fit(omega, G_star, test_mode='oscillation')

   G = model.parameters.get_value('G')
   tau_b = model.parameters.get_value('tau_b')

   print(f"Network relaxation time: {tau_b:.2f} s")

**Parameters:**

- **G** (Pa): Network modulus (number density :math:`\times k_B T`)
- **tau_b** (s): Bond lifetime
- **eta_s** (Pa·s): Solvent viscosity
- Variant-dependent: **nu** (``breakage="bell"``), **m_break** (``"power_law"``),
  **kappa** (``"stretch_creation"``), **L_max** (``stress_type="fene"``)

**Physics:**

With constant breakage, the conformation tensor :math:`S` evolves as:

.. math::

   \frac{dS}{dt} = \kappa \cdot S + S \cdot \kappa^T + \frac{I - S}{\tau_b}

and the stress is :math:`\sigma = G (S - I)` plus the solvent term
:math:`\eta_s \dot{\gamma}` in shear.

**Use for:**

- Quick screening of transient network behavior
- Understanding basic network dynamics
- Materials with single dominant relaxation process

**Notebooks**: ``examples/tnt/01-06``

TNT Cates — Wormlike Micelles (Living Polymers)
------------------------------------------------

Specialized model for **living polymers** where chain length fluctuates via reversible
scission and recombination. Key feature: **geometric mean relaxation time**.

.. code-block:: python

   from rheojax.models import TNTCates

   model = TNTCates()
   model.fit(omega, G_star, test_mode='oscillation')

   tau_rep = model.parameters.get_value('tau_rep')
   tau_break = model.parameters.get_value('tau_break')

   # Effective relaxation from competition of processes
   tau_eff = np.sqrt(tau_rep * tau_break)
   print(f"Reptation time: {tau_rep:.2f} s")
   print(f"Breakage time: {tau_break:.2f} s")
   print(f"Effective relaxation: {tau_eff:.2f} s (geometric mean)")

**Parameters:**

- :math:`G_0` (Pa): Plateau modulus
- **tau_rep** (s): Reptation time (chain sliding along tube)
- **tau_break** (s): Breakage time (scission/recombination)

**Physics:**

Chains relax via two competing mechanisms:

1. **Reptation**: Chain diffuses along its contour (slow)
2. **Breakage**: Chain breaks and reforms into shorter segments (fast)

When :math:`\tau_{\text{break}} \ll \tau_{\text{rep}}`: Breakage dominates → :math:`\tau_{\text{eff}} \approx \sqrt{\tau_{\text{rep}} \times \tau_{\text{break}}}`

This gives **single effective mode** despite two processes.

**Characteristic features:**

- Single Maxwell peak in :math:`G'`, :math:`G''` vs :math:`\omega`
- ``TNTCates`` predicts a linear (Newtonian) steady flow curve, with no shear thinning
- Stress plateau in startup shear

**Use for:**

- CTAB, CPyCl, and other wormlike micellar solutions
- Systems showing single-exponential relaxation despite complex microstructure
- Materials where reptation and scission compete

**Notebooks**: ``examples/tnt/07-12``

.. note::

   The Cates model predicts a **single exponential relaxation** for living polymers,
   unlike typical polymers that show multi-mode spectra. This is a signature prediction
   validated by extensive experimental data on wormlike micelles.

TNT LoopBridge — Telechelic Polymers
-------------------------------------

Model for **telechelic polymers** (end-functionalized chains) where chains can exist as
**loops** (both ends attached to same micelle) or **bridges** (ends on different micelles).
Only bridges contribute to stress.

.. code-block:: python

   from rheojax.models import TNTLoopBridge

   model = TNTLoopBridge()
   model.fit(omega, G_star, test_mode='oscillation')

   f_B_eq = model.parameters.get_value('f_B_eq')
   tau_b = model.parameters.get_value('tau_b')
   tau_a = model.parameters.get_value('tau_a')

   print(f"Equilibrium bridge fraction: {f_B_eq:.2f}")
   print(f"Bridge conformation relaxation time: {tau_b:.2f} s")
   print(f"Loop attachment time: {tau_a:.2f} s")

**Parameters:**

- **G** (Pa): Network modulus of the fully bridged state
- **tau_b** (s): Relaxation time of the bridge conformation (the bridge-to-loop rate at rest
  is set by ``tau_a`` and ``f_B_eq``, see below)
- **tau_a** (s): Loop → bridge attachment time
- **nu** (dimensionless): Bell force sensitivity
- **f_B_eq** (dimensionless): Equilibrium bridge fraction
- **eta_s** (Pa·s): Solvent viscosity

**Physics:**

Two populations with interconversion:

.. math::

   \frac{df_B}{dt} = \frac{1 - f_B}{\tau_a}
   - f_B \, \frac{1 - f_B^{eq}}{f_B^{eq} \tau_a} \, e^{\nu (\lambda - 1)},
   \quad \lambda = \sqrt{\mathrm{tr}\,S / 3}

Under flow:

- Bridges stretch → higher stress-assisted detachment
- Loops convert to bridges to replace detached bridges
- Steady state: balance of conversion rates

**Characteristic features:**

- Single Maxwell mode in SAOS (modulus :math:`G f_B^{eq}`, time :math:`\tau_b`);
  loop/bridge exchange appears only at finite deformation
- Stronger shear thinning than single-mode TNT
- Stress overshoot in startup more pronounced

**Use for:**

- Pluronics (PEO-PPO-PEO triblock copolymers)
- HEUR associative thickeners
- End-functionalized polymers with sticker groups
- Hydrogels with reversible crosslinks

**Notebooks**: ``examples/tnt/13-18``

TNT MultiSpecies — Multi-Population Networks
---------------------------------------------

General framework for :math:`N` **distinct chain populations** with different kinetics. Captures
broad relaxation spectra without assuming specific microstructure.

.. code-block:: python

   from rheojax.models import TNTMultiSpecies

   model = TNTMultiSpecies(n_species=3)
   model.fit(omega, G_star, test_mode='oscillation')

   for i in range(3):
       G_i = model.parameters.get_value(f'G_{i}')
       tau_i = model.parameters.get_value(f'tau_b_{i}')
       print(f"Species {i}: G = {G_i:.1f} Pa, τ = {tau_i:.2e} s")

**Parameters:**

- **G_i** (Pa): Modulus contribution of species :math:`i`
- **tau_b_i** (s): Bond lifetime of species :math:`i`
- **eta_s** (Pa·s): Shared solvent viscosity

Total: :math:`2N + 1` parameters for :math:`N` species

**Physics:**

Each species evolves independently:

.. math::

   \frac{dS_i}{dt} = \kappa \cdot S_i + S_i \cdot \kappa^T + \frac{I - S_i}{\tau_{b,i}}

Total stress: :math:`\sigma = \sum_i G_i (S_i - I)`, plus :math:`\eta_s \dot{\gamma}` in shear

**Use for:**

- Polydisperse networks (distribution of chain lengths)
- Multi-component systems (different polymer types)
- Materials with broad relaxation spectra
- Fitting complex frequency-dependent data

**Notebooks**: ``examples/tnt/19-24``

.. warning::

   Multi-species models have many parameters (:math:`2N+1`). Use Bayesian inference to
   quantify parameter uncertainty and avoid overfitting. Start with :math:`N=2\text{--}3` species
   and increase only if diagnostics show clear improvement.

TNT StickyRouse — Sticky Rouse Chains
--------------------------------------

Combines **Rouse dynamics** (chain internal modes) with **reversible stickers** along
the backbone. Captures both chain relaxation and association/dissociation.

.. code-block:: python

   from rheojax.models import TNTStickyRouse

   model = TNTStickyRouse(n_modes=3)
   model.fit(omega, G_star, test_mode='oscillation')

   for k in range(3):
       G_k = model.parameters.get_value(f'G_{k}')
       tau_R_k = model.parameters.get_value(f'tau_R_{k}')
       print(f"Mode {k}: G = {G_k:.1f} Pa, Rouse time = {tau_R_k:.2e} s")

   tau_s = model.parameters.get_value('tau_s')
   print(f"Sticker lifetime: {tau_s:.2e} s")

**Parameters:**

- **G_k** (Pa): Modulus of Rouse mode :math:`k`
- **tau_R_k** (s): Rouse relaxation time of mode :math:`k`
- **tau_s** (s): Sticker association lifetime
- **eta_s** (Pa·s): Solvent viscosity

**Physics:**

A multi-mode Maxwell model in which the sticker lifetime adds to every Rouse time:

.. math::

   \tau_{\text{eff},k} = \tau_{R,k} + \tau_s

**Characteristic features:**

- Multi-mode relaxation spectrum
- Fast modes: chain internal dynamics
- Slow modes: sticker association/dissociation
- Rubbery plateau at intermediate frequencies

**Use for:**

- Ionomers (ion-pair associations along backbone)
- Supramolecular polymers with side-group interactions
- Hydrogels with hydrogen bonding
- Materials showing Rouse-like dynamics with associations

**Notebooks**: ``examples/tnt/25-30``

VLB Framework (4 Variants)
===========================

VLB models use a **distribution tensor** :math:`\mu` to describe chain end-to-end vector statistics.
More mathematically sophisticated than TNT but provides unified treatment of force effects.

VLB Local — Basic Distribution Tensor
--------------------------------------

The foundational VLB model for **homogeneous flow** (no spatial variations). All VLB
variants extend this base model.

.. code-block:: python

   from rheojax.models import VLBLocal

   model = VLBLocal()
   model.fit(omega, G_star, test_mode='oscillation')

   G0 = model.parameters.get_value('G0')
   k_d = model.parameters.get_value('k_d')

   print(f"Network modulus: {G0:.1f} Pa")
   print(f"Detachment time: {1.0 / k_d:.2f} s")

**Parameters:**

- **G0** (Pa): Network modulus
- **k_d** (:math:`\text{s}^{-1}`): Detachment rate

**Governing equations:**

Distribution tensor evolution:

.. math::

   \frac{D\mu}{Dt} = \kappa \cdot \mu + \mu \cdot \kappa^T + k_d(I - \mu)

Stress:

.. math::

   \sigma = G_0 (\mu - I)

For SAOS at frequency :math:`\omega`:

.. math::

   G^*(\omega) = \frac{G_0 i\omega}{i\omega + k_d}

This gives single Maxwell mode with :math:`\tau = 1/k_d`

**Use for:**

- Homogeneous transient networks
- Comparison with TNT SingleMode (should give similar predictions)
- Foundation for more complex VLB variants
- Materials without force-sensitive kinetics

**Notebooks**: ``examples/vlb/01-06``

.. note::

   VLB Local is mathematically equivalent to TNT SingleMode with constant breakage,
   :math:`\tau_b = 1/k_d` and :math:`\eta_s = 0`.

VLB MultiNetwork — Multiple Parallel Networks
----------------------------------------------

Extension to :math:`N` **independent networks**, each with its own distribution tensor. Useful
for polydisperse systems or multi-component materials.

.. code-block:: python

   from rheojax.models import VLBMultiNetwork

   model = VLBMultiNetwork(n_modes=3)
   model.fit(omega, G_star, test_mode='oscillation')

   for i in range(3):
       G_i = model.parameters.get_value(f'G_{i}')
       k_d_i = model.parameters.get_value(f'k_d_{i}')
       tau_i = 1.0 / k_d_i
       print(f"Network {i}: G = {G_i:.1f} Pa, τ = {tau_i:.2e} s")

**Parameters:**

- **G_i** (Pa): Modulus of network :math:`i`
- **k_d_i** (:math:`\text{s}^{-1}`): Detachment rate of network :math:`i`
- **eta_s** (Pa·s): Solvent viscosity
- **G_e** (Pa): Permanent network modulus (only with ``include_permanent=True``)

Total: :math:`2N+1` parameters for :math:`N` networks (:math:`2N+2` with the permanent network)

**Physics:**

Each network :math:`i` has independent :math:`\mu_i` evolving according to VLB equation.

Total stress: :math:`\sigma = \sum_i G_i (\mu_i - I)`, plus the optional permanent and solvent terms

**Use for:**

- Same applications as TNT MultiSpecies
- Multi-modal relaxation spectra
- Polydisperse chain length distributions

**Notebooks**: ``examples/vlb/07`` (included in basic tutorials)

VLB Variant — Force-Sensitive Kinetics
---------------------------------------

Advanced VLB with **Bell force-enhanced detachment** and/or **FENE extensibility limit**.
Captures shear thinning and strain stiffening.

.. code-block:: python

   from rheojax.models import VLBVariant

   # Bell model only
   model = VLBVariant(breakage="bell")
   model.fit(gamma_dot, sigma, test_mode='flow_curve')

   nu = model.parameters.get_value('nu')
   print(f"Bell force sensitivity: {nu:.2f}")

   # FENE model only
   model_fene = VLBVariant(stress_type="fene")
   model_fene.fit(gamma_dot, sigma, test_mode='flow_curve')

   L_max = model_fene.parameters.get_value('L_max')
   print(f"FENE extensibility: {L_max:.1f} (dimensionless)")

   # Combined Bell + FENE
   model_full = VLBVariant(breakage="bell", stress_type="fene")

**Parameters** (base: ``G0``, ``k_d_0``, ``eta_s``):

- **nu** (dimensionless): Bell force sensitivity
- **L_max** (dimensionless): FENE-P maximum extensibility

**Bell model physics:**

Detachment rate: :math:`k_d = k_{d,0} \exp[\nu (\lambda - 1)]` with
:math:`\lambda = \sqrt{\mathrm{tr}\,\mu / 3}`

Higher stretch → faster detachment → shear thinning

**FENE-P physics:**

.. math::

   \sigma = G_0 f (\mu - I), \quad f = \frac{L_{\max}^2}{L_{\max}^2 - \mathrm{tr}\,\mu + 3}

As :math:`\mathrm{tr}\,\mu - 3 \to L_{\max}^2`, :math:`f` diverges → strain stiffening. In ``VLBVariant``
:math:`f` also enters the relaxation term:
:math:`D\mu/Dt = \kappa \cdot \mu + \mu \cdot \kappa^T + k_d(I - f\mu)`

**Characteristic features:**

- **Bell only**: Shear thinning in flow curves, stress plateau at high :math:`\dot{\gamma}`
- **FENE only**: Strain stiffening at large deformations
- **Bell + FENE**: Both shear thinning (low :math:`\dot{\gamma}`) and stiffening (large strain)

**Use for:**

- Load-bearing biological networks (force-sensitive bonds)
- Materials showing pronounced shear thinning
- Systems with finite chain extensibility
- Strain-stiffening gels (FENE)

**Notebooks**: ``examples/vlb/08-09``

VLB Nonlocal — Spatial PDE
--------------------------

PDE extension with **spatial coupling** to resolve flow across the gap.

.. code-block:: python

   from rheojax.models import VLBNonlocal

   model = VLBNonlocal(breakage="bell", n_points=51, gap_width=1e-3)

   # Simulate steady shear
   result = model.simulate_steady_shear(
       gamma_dot_avg=5.0,
       t_end=100.0
   )

   # Extract spatial profiles (result['gamma_dot'] has shape (n_times, n_points))
   y_coords = result['y']
   gamma_dot_profile = result['gamma_dot'][-1]

   # Check uniformity across the gap
   banding = model.detect_banding(result, threshold=0.1)
   print(f"Banding: {banding['is_banding']}")

**Settings and parameters:**

- **n_points** (int, constructor): Spatial discretization (default: 51)
- **gap_width** (m, constructor): Gap width for spatial domain
- **D_mu** (:math:`\text{m}^2/\text{s}`, parameter): Distribution tensor diffusivity

``VLBNonlocal`` is simulation-only: ``fit()`` and ``predict()`` raise ``NotImplementedError``.

**Physics:**

Distribution tensor varies in space: :math:`\mu(y, t)`

PDE evolution:

.. math::

   \frac{\partial \mu}{\partial t} = \ldots + D_\mu \frac{\partial^2 \mu}{\partial y^2}

The diffusion term couples neighboring spatial points.

Steady shear banding needs a non-monotonic flow curve (:math:`d\sigma/d\dot{\gamma} < 0`).
The VLB flow curve is monotonic for every :math:`\nu`, with linear or FENE-P stress, so
``VLBNonlocal`` does not predict steady shear bands.

**Use for:**

- Spatially-resolved predictions (not just bulk averages)

**Notebooks**: ``examples/vlb/10``

.. warning::

   Nonlocal simulations are computationally expensive (PDE solve at each timestep).
   Use coarse spatial discretization (n_points=21-51) for exploratory work, refine
   (n_points=101-201) for quantitative predictions.

Practical Implementation
========================

Multi-Protocol Workflow
-----------------------

Use the same model to predict all rheological tests:

.. code-block:: python

   from rheojax.models import TNTSingleMode
   import numpy as np

   model = TNTSingleMode()

   # 1. Fit to SAOS data
   omega = np.logspace(-2, 2, 50)
   G_star_data = ...  # Complex modulus data
   model.fit(omega, G_star_data, test_mode='oscillation')

   # 2. Predict stress relaxation after cessation of steady shear
   t = np.logspace(-2, 2, 100)
   sigma_relax = model.predict(t, test_mode='relaxation', gamma_dot=1.0)

   # 3. Predict flow curve
   gamma_dot = np.logspace(-3, 2, 50)
   sigma = model.predict(gamma_dot, test_mode='flow_curve')

   # 4. Predict startup shear
   t_startup = np.linspace(0, 50, 500)
   sigma_startup = model.predict(
       t_startup,
       test_mode='startup',
       gamma_dot=1.0
   )

   # 5. Predict LAOS
   t_laos = np.linspace(0, 50, 1000)
   sigma_laos = model.predict(
       t_laos,
       test_mode='laos',
       gamma_0=0.5,
       omega=1.0
   )

Extracting Network Relaxation Time
-----------------------------------

The network relaxation time is a key physical parameter:

.. code-block:: python

   from rheojax.models import VLBLocal

   model = VLBLocal()
   model.fit(omega, G_star, test_mode='oscillation')

   k_d = model.parameters.get_value('k_d')
   tau_net = 1.0 / k_d

   print(f"Network relaxation time: {tau_net:.2f} s")

   # Compare to crossover frequency from SAOS
   omega_c = k_d
   print(f"Crossover frequency: {omega_c:.2f} rad/s")

   # Verify: at ω = ω_c, G' = G''
   G_star_crossover = model.predict(np.array([omega_c]), test_mode='oscillation')[0]
   print(f"G' = {np.real(G_star_crossover):.1f} Pa")
   print(f"G'' = {np.imag(G_star_crossover):.1f} Pa")

Understanding Stress Overshoot
-------------------------------

Transient networks show **stress overshoot** during startup shear: stress rises initially
(elastic loading), peaks, then decays to steady flow. The overshoot magnitude and time
depend on network kinetics.

.. code-block:: python

   from rheojax.models import TNTSingleMode
   import numpy as np
   import matplotlib.pyplot as plt

   # Overshoot needs stretch-dependent breakage; constant breakage gives none
   model = TNTSingleMode(breakage="bell")
   model.parameters.set_value('G', 1000.0)
   model.parameters.set_value('tau_b', 1.0)
   model.parameters.set_value('nu', 3.0)

   # Simulate startup at different shear rates
   t = np.linspace(0, 10, 500)

   fig, axes = plt.subplots(1, 2, figsize=(12, 5))

   for gamma_dot in [0.1, 1.0, 10.0]:
       sigma = model.predict(t, test_mode='startup', gamma_dot=gamma_dot)

       # Find overshoot
       idx_max = np.argmax(sigma)
       t_overshoot = t[idx_max]
       sigma_max = sigma[idx_max]
       sigma_steady = sigma[-1]

       overshoot_ratio = sigma_max / sigma_steady

       # Plot stress vs time
       axes[0].plot(t, sigma, label=f'γ̇ = {gamma_dot} s⁻¹')
       axes[0].scatter([t_overshoot], [sigma_max], color='red', s=50, zorder=5)

       # Plot stress vs strain (removes time effect)
       strain = gamma_dot * t
       axes[1].plot(strain, sigma, label=f'γ̇ = {gamma_dot} s⁻¹')

       print(f"γ̇ = {gamma_dot} s⁻¹: overshoot at t = {t_overshoot:.2f} s, "
             f"ratio = {overshoot_ratio:.2f}")

   axes[0].set_xlabel('Time (s)')
   axes[0].set_ylabel('Stress (Pa)')
   axes[0].set_title('Stress Overshoot vs Time')
   axes[0].legend()

   axes[1].set_xlabel('Strain')
   axes[1].set_ylabel('Stress (Pa)')
   axes[1].set_title('Stress Overshoot vs Strain (Strain Softening)')
   axes[1].legend()

   plt.tight_layout()
   plt.savefig('stress_overshoot_analysis.png', dpi=150)

**Key insights:**

- Overshoot needs :math:`\dot{\gamma} \tau_b \gtrsim 1`; at 0.1 s⁻¹ the stress is monotonic and the
  printed "peak" is just the last point
- Higher shear rate → larger overshoot (more chain stretch before breaking)
- In strain-space (not time), the peaks fall at a strain of a few units (about 2 to 3 here)

Bayesian Inference for Network Parameters
==========================================

Network parameters (:math:`k_d`, :math:`G_0`) often exhibit correlations. Bayesian inference
quantifies parameter uncertainty and identifies non-identifiability.

Basic Bayesian Workflow
------------------------

.. code-block:: python

   from rheojax.models import VLBLocal
   from rheojax.pipeline.bayesian import BayesianPipeline

   # 1. NLSQ point estimation (fast, GPU-accelerated)
   model = VLBLocal()
   model.fit(omega, G_star, test_mode='oscillation')

   # 2. Bayesian inference
   result = model.fit_bayesian(
       omega, G_star,
       test_mode='oscillation',
       num_warmup=1000,
       num_samples=2000,
       num_chains=4
   )

   # 3. Check convergence
   print(f"R-hat: {result.diagnostics['r_hat']}")
   print(f"ESS: {result.diagnostics['ess']}")
   print(f"Divergences: {result.diagnostics['divergences']}")

   # 4. Get credible intervals
   intervals = model.get_credible_intervals(
       result.posterior_samples,
       credibility=0.95
   )

   for param, (low, high) in intervals.items():
       mean = np.mean(result.posterior_samples[param])
       print(f"{param}: {mean:.2e} [{low:.2e}, {high:.2e}]")

Using BayesianPipeline for Complete Workflow
---------------------------------------------

.. code-block:: python

   from rheojax.pipeline.bayesian import BayesianPipeline

   pipeline = (BayesianPipeline()
       .load('wormlike_micelles.csv', x_col='omega',
             y_cols=['G_prime', 'G_double_prime'], test_mode='oscillation')
       .fit_nlsq('tnt_cates')
       .fit_bayesian(num_samples=2000, num_warmup=1000))

   # Generate all diagnostic plots
   (pipeline
       .plot_pair(divergences=True, show=False).save_figure('pair.pdf')
       .plot_forest(hdi_prob=0.95, show=False).save_figure('forest.pdf')
       .plot_autocorr(show=False).save_figure('autocorr.pdf')
       .plot_rank(show=False).save_figure('rank.pdf')
       .plot_ess(kind='local', show=False).save_figure('ess.pdf'))

   # Save the pipeline data
   pipeline.save('bayesian_data.hdf5')

Detecting Parameter Correlations
---------------------------------

Network parameters often show correlations:

.. code-block:: python

   import numpy as np

   # Extract posterior samples
   # `result` is the VLBLocal fit_bayesian result from above
   G0_samples = result.posterior_samples['G0']
   k_d_samples = result.posterior_samples['k_d']

   # Compute correlation
   correlation = np.corrcoef(G0_samples, k_d_samples)[0, 1]
   print(f"Correlation(G0, k_d): {correlation:.3f}")

   # Pair plot for the TNT Cates pipeline above
   pipeline.plot_pair(var_names=['G_0', 'tau_break'], divergences=True)

**Interpretation:**

- :math:`|\rho| < 0.5`: Parameters well-identified
- :math:`0.5 < |\rho| < 0.8`: Moderate correlation (acceptable)
- :math:`|\rho| > 0.8`: Strong correlation (consider reparameterization)

**Common correlations:**

- :math:`G_0` and :math:`k_d`: Both affect modulus magnitude and timescale

Visualization and Analysis
===========================

Flow Curve Analysis
-------------------

Plot steady-shear flow curves showing shear thinning:

.. code-block:: python

   from rheojax.models import VLBVariant
   import numpy as np
   import matplotlib.pyplot as plt

   # Model with Bell force-enhanced detachment
   model = VLBVariant(breakage="bell")
   model.parameters.set_value('G0', 1000.0)
   model.parameters.set_value('k_d_0', 1.0)
   model.parameters.set_value('nu', 3.0)  # Bell force sensitivity

   gamma_dot = np.logspace(-3, 3, 100)
   sigma = model.predict(gamma_dot, test_mode='flow_curve')

   # Compute apparent viscosity
   eta_app = sigma / gamma_dot

   fig, axes = plt.subplots(1, 2, figsize=(12, 5))

   # Flow curve
   axes[0].loglog(gamma_dot, sigma)
   axes[0].set_xlabel('Shear Rate (s⁻¹)')
   axes[0].set_ylabel('Shear Stress (Pa)')
   axes[0].set_title('Flow Curve (Bell Model)')
   axes[0].grid(True, alpha=0.3)

   # Viscosity curve
   axes[1].loglog(gamma_dot, eta_app)
   axes[1].set_xlabel('Shear Rate (s⁻¹)')
   axes[1].set_ylabel('Apparent Viscosity (Pa·s)')
   axes[1].set_title('Shear Thinning')
   axes[1].grid(True, alpha=0.3)

   # Add power-law fit at high rates
   idx_high = gamma_dot > 10.0
   log_eta = np.log(eta_app[idx_high])
   log_rate = np.log(gamma_dot[idx_high])
   n_fit = np.polyfit(log_rate, log_eta, 1)[0]

   axes[1].text(0.05, 0.95, f'Power-law index: n = {n_fit:.2f}',
                transform=axes[1].transAxes, verticalalignment='top')

   plt.tight_layout()
   plt.savefig('flow_curve_analysis.png', dpi=150)

SAOS Master Curves
------------------

Compare multiple TNT/VLB models on same data:

.. code-block:: python

   from rheojax.models import TNTSingleMode, TNTCates, VLBLocal
   import numpy as np
   import matplotlib.pyplot as plt

   omega = np.logspace(-2, 2, 50)
   G_star_data = ...  # Your experimental data

   models = {
       'TNT SingleMode': TNTSingleMode(),
       'TNT Cates': TNTCates(),
       'VLB Local': VLBLocal()
   }

   fig, ax = plt.subplots(figsize=(8, 6))

   # Plot data
   ax.loglog(omega, np.real(G_star_data), 'o', label="G' data", color='C0')
   ax.loglog(omega, np.imag(G_star_data), 's', label="G'' data", color='C1')

   # Fit and plot each model
   for name, model in models.items():
       model.fit(omega, G_star_data, test_mode='oscillation')
       G_fit = model.predict(omega, test_mode='oscillation')

       ax.loglog(omega, np.real(G_fit), '-', label=f"{name} G'", alpha=0.7)
       ax.loglog(omega, np.imag(G_fit), '--', label=f"{name} G''", alpha=0.7)

       # Report R²
       r_squared = model.get_nlsq_result().r_squared
       print(f"{name}: R² = {r_squared:.4f}")

   ax.set_xlabel('ω (rad/s)')
   ax.set_ylabel('G\', G\'\' (Pa)')
   ax.set_title('Model Comparison (SAOS)')
   ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
   ax.grid(True, alpha=0.3)

   plt.tight_layout()
   plt.savefig('saos_model_comparison.png', dpi=150)

Spatial Profile Visualization (Nonlocal)
-----------------------------------------

.. code-block:: python

   from rheojax.models import VLBNonlocal
   import numpy as np
   import matplotlib.pyplot as plt

   model = VLBNonlocal(breakage="bell", n_points=51, gap_width=1e-3)

   # The flow curve is monotonic, so the profile stays uniform (no banding)
   model.parameters.set_value('G0', 1000.0)
   model.parameters.set_value('k_d_0', 1.0)
   model.parameters.set_value('nu', 5.0)

   # Simulate steady shear
   result = model.simulate_steady_shear(
       gamma_dot_avg=5.0,
       t_end=200.0
   )

   y = result['y']
   gamma_dot_profile = result['gamma_dot'][-1]  # final profile

   fig, axes = plt.subplots(1, 2, figsize=(12, 5))

   # Shear rate profile
   axes[0].plot(y * 1e3, gamma_dot_profile)
   axes[0].set_xlabel('Position y (mm)')
   axes[0].set_ylabel('Local Shear Rate (s⁻¹)')
   axes[0].set_title('Shear Rate Profile')
   axes[0].grid(True, alpha=0.3)

   # Wall stress vs time (spatially uniform across the gap)
   axes[1].plot(result['t'], result['stress'])
   axes[1].set_xlabel('Time (s)')
   axes[1].set_ylabel('Stress (Pa)')
   axes[1].set_title('Stress Evolution')
   axes[1].grid(True, alpha=0.3)

   # Check uniformity across the gap
   banding = model.detect_banding(result, threshold=0.1)
   print(f"Banding: {banding['is_banding']}")
   print(f"Shear rate contrast: {banding['band_contrast']:.2f}")

   plt.tight_layout()
   plt.savefig('shear_rate_profile.png', dpi=150)

Model Comparison Table
======================

.. list-table:: TNT vs VLB Framework Comparison
   :header-rows: 1
   :widths: 20 35 35

   * - Feature
     - TNT Framework
     - VLB Framework
   * - **Formalism**
     - Discrete chain populations
     - Distribution tensor (continuum)
   * - **Mathematical Level**
     - ODEs for populations
     - Tensor PDEs
   * - **Physical Intuition**
     - Chain populations (loops, bridges)
     - End-to-end vector distribution
   * - **Force Effects**
     - Stretch-dependent rates
     - Bell model, FENE extensibility
   * - **Spatial Variation**
     - Not available
     - Nonlocal PDE variant
   * - **Parameter Count**
     - 3--5 (single mode), :math:`2N+1` (multi-species)
     - 2 (local), 3--7 (variants), :math:`2N+1` (multi-network)
   * - **Best For**
     - Discrete microstructures
     - Continuum mechanics, force sensitivity

.. list-table:: Model Selection by Material Type
   :header-rows: 1
   :widths: 30 35 35

   * - Material Type
     - Recommended Model
     - Key Features Needed
   * - **Wormlike Micelles**
     - TNT Cates
     - Scission/recombination, single mode
   * - **Telechelic Polymers**
     - TNT LoopBridge
     - Loop/bridge interconversion
   * - **Load-Bearing Networks**
     - VLB Variant (Bell)
     - Force-enhanced detachment
   * - **Strain-Stiffening Gels**
     - VLB Variant (FENE)
     - Finite extensibility
   * - **Polydisperse Networks**
     - TNT MultiSpecies or VLB MultiNetwork
     - Multiple relaxation times
   * - **Ionomers**
     - TNT StickyRouse
     - Rouse + associations

Limitations and Caveats
========================

Mean-Field Approximations
-------------------------

Both TNT and VLB are **mean-field models**: they average over all chains and neglect
spatial correlations between neighboring chains. This breaks down when:

- **Chain-chain interactions** are strong (e.g., entanglements)
- **Cooperative effects** occur (avalanche dynamics)
- **Spatial heterogeneity** is important (except VLB Nonlocal)

For entangled systems, consider constitutive models like Giesekus or Rolie-Poly.

Single Relaxation Time Assumption
----------------------------------

Most variants (except MultiSpecies/MultiNetwork) assume a **single characteristic
relaxation time**. Real materials often have:

- **Broad relaxation spectra** (chain length polydispersity)
- **Multiple kinetic processes** (fast + slow associations)

Use MultiSpecies/MultiNetwork for materials with broad :math:`G'`, :math:`G''` peaks.

No Steady Shear Banding
------------------------

The VLB flow curve is monotonic, so ``VLBNonlocal`` has no constitutive instability and
does not predict steady shear bands. For banding materials, use a model with a
non-monotonic flow curve.

No Entanglement Effects
------------------------

Transient network models do not include **reptation/entanglement** physics. For
entangled transient networks (e.g., entangled wormlike micelles), use:

- **TNT Cates**: Includes reptation time :math:`\tau_{\text{rep}}` explicitly
- **Hybrid approaches**: Combine transient network + tube model

Parameter Identifiability
--------------------------

Network parameters (:math:`G_0`, :math:`k_d`) can be **correlated**, especially from SAOS data alone.

**Best practices:**

1. Use **multiple test modes** (SAOS + startup + flow curve)
2. Run **Bayesian inference** to quantify uncertainty
3. Check **pair plots** for correlations
4. Use **informative priors** if parameters known approximately

Tutorial Notebooks
==================

RheoJAX provides 36 comprehensive tutorial notebooks for TNT models (30) and VLB models (10):

TNT Framework Tutorials
------------------------

**TNT SingleMode** (6 notebooks): ``examples/tnt/01-06``

1. Flow curve fitting and prediction
2. Startup shear (stress overshoot analysis)
3. Stress relaxation
4. Creep compliance
5. SAOS (frequency sweep)
6. LAOS (nonlinear oscillatory shear)

**TNT Cates** (6 notebooks): ``examples/tnt/07-12``

Same structure as SingleMode, with emphasis on wormlike micelle physics

**TNT LoopBridge** (6 notebooks): ``examples/tnt/13-18``

Same structure, with analysis of loop/bridge populations

**TNT MultiSpecies** (6 notebooks): ``examples/tnt/19-24``

Fitting multi-modal data with :math:`N=2\text{--}4` species

**TNT StickyRouse** (6 notebooks): ``examples/tnt/25-30``

Rouse modes + sticker dynamics, multi-mode spectra

VLB Framework Tutorials
------------------------

**VLB Basic** (7 notebooks): ``examples/vlb/01-07``

1-6: Same protocol structure as TNT
7: MultiNetwork variant (polydisperse systems)

**VLB Advanced** (3 notebooks):

8. Bell model (force-enhanced detachment, shear thinning)
9. FENE model (finite extensibility, strain stiffening)
10. Nonlocal PDE

Each notebook includes:

- **Data loading** (synthetic or experimental)
- **NLSQ fitting** (fast point estimation)
- **Bayesian inference** (uncertainty quantification)
- **Visualization** (diagnostic plots)
- **Physical interpretation** (parameter meaning)

References
==========

**TNT Framework:**

- Tanaka, F., & Edwards, S. F. (1992). "Viscoelastic properties of physically crosslinked
  networks: Transient network theory." *J. Non-Newtonian Fluid Mech.* 43(2-3), 247-271.
  https://doi.org/10.1016/0377-0257(92)80027-U

- Tanaka, F., & Edwards, S. F. (1992). "Viscoelastic properties of physically crosslinked
  networks: Part 3. Time-dependent phenomena." *J. Non-Newtonian Fluid Mech.* 43(2-3), 289-309.
  https://doi.org/10.1016/0377-0257(92)80029-W

**Wormlike Micelles (Cates Model):**

- Cates, M. E. (1987). "Reptation of living polymers: Dynamics of entangled polymers in
  the presence of reversible chain-scission reactions." *Macromolecules* 20(9), 2289-2296.
  https://doi.org/10.1021/ma00175a038

- Cates, M. E. (1990). "Nonlinear viscoelasticity of wormlike micelles (and other
  reversibly breakable polymers)." *J. Phys. Chem.* 94(1), 371-375.
  https://doi.org/10.1021/j100364a063

**Telechelic Polymers (Loop-Bridge):**

- Rubinstein, M., & Semenov, A. N. (1998). "Thermoreversible gelation in solutions of
  associating polymers. 2. Linear dynamics." *Macromolecules* 31(4), 1386-1397.
  https://doi.org/10.1021/ma970617+

**VLB Framework:**

- Vernerey, F. J., Long, R., & Brighenti, R. (2017). "A statistically-based continuum
  theory for polymers with transient networks." *J. Mech. Phys. Solids* 107, 1-20.
  https://doi.org/10.1016/j.jmps.2017.05.016

- Long, R., Mayumi, K., Creton, C., Narita, T., & Hui, C.-Y. (2014). "Time dependent
  behavior of a dual cross-link self-healing gel." *Macromolecules* 47(20), 7243-7250.
  https://doi.org/10.1021/ma501290h

**Force-Sensitive Kinetics:**

- Bell, G. I. (1978). "Models for the specific adhesion of cells to cells." *Science*
  200(4342), 618-627. https://doi.org/10.1126/science.347575

- Evans, E., & Ritchie, K. (1997). "Dynamic strength of molecular adhesion bonds."
  *Biophys. J.* 72(4), 1541-1555.
  https://doi.org/10.1016/S0006-3495(97)78802-7

**Shear Banding:**

- Olmsted, P. D. (2008). "Perspectives on shear banding in complex fluids." *Rheol. Acta*
  47(3), 283-300. https://doi.org/10.1007/s00397-008-0260-9

- Fielding, S. M. (2007). "Complex dynamics of shear banded flows." *Soft Matter* 3(10),
  1262-1279. https://doi.org/10.1039/B707980J

**Bayesian Inference for Rheology:**

- Boudara, V. A. H., Read, D. J., & Ramirez, J. (2019). "Nonlinear rheology of polydisperse blends of
  entangled linear polymers." *J. Rheol.*, 63(1), 71-91. https://doi.org/10.1122/1.5052320

See Also
========

Model Documentation
-------------------

- :doc:`/models/tnt/index` — TNT model family reference
- :doc:`/models/vlb/index` — VLB model family reference
- :doc:`/models/vlb/vlb_variant` — Bell and FENE extensions
- :doc:`/models/vlb/vlb_nonlocal` — Spatial PDE

Related Topics
--------------

- :doc:`vitrimer_models` — HVM/HVNM (extends VLB for vitrimers)
- :doc:`constitutive_ode_models` — Giesekus, Rolie-Poly (differential constitutive models)
- :doc:`bayesian_inference` — Uncertainty quantification workflow
- :doc:`multi_technique_fitting` — Combining SAOS + startup + flow curve data

Transforms
----------

- :doc:`/transforms/srfs` — Strain-Rate Frequency Superposition (flow curve mastercurves)

Examples
--------

- `TNT examples <https://github.com/imewei/rheojax/tree/main/examples/tnt>`__ — 30 TNT tutorial notebooks
- `VLB examples <https://github.com/imewei/rheojax/tree/main/examples/vlb>`__ — 10 VLB tutorial notebooks
