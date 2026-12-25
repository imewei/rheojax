.. _model-tnt-non-affine:

=======================================================================
TNT Non-Affine (Gordon-Schowalter) — Handbook
=======================================================================

.. contents:: Table of Contents
   :local:
   :depth: 3

Quick Reference
---------------

**Use when:**
  - Materials show reduced normal stresses compared to UCM predictions
  - Non-zero second normal stress difference :math:`N_2` is observed
  - Polymer solutions with significant hydrodynamic interaction
  - Networks with imperfect chain-flow coupling
  - Materials exhibit slip effects relative to bulk flow
  - Intermediate between upper-convected and corotational behavior

**Parameters:**
  4 parameters: :math:`G` (network modulus, Pa), :math:`\tau_b` (bond lifetime, s),
  :math:`\eta_s` (solvent viscosity, Pa·s), :math:`\xi` (slip parameter, dimensionless 0-1)

**Key equation:**
  .. math::

     \frac{d\mathbf{S}}{dt} = (1-\xi)(\boldsymbol{\kappa} \cdot \mathbf{S} + \mathbf{S} \cdot \boldsymbol{\kappa}^T)
     + \xi(\mathbf{W} \cdot \mathbf{S} - \mathbf{S} \cdot \mathbf{W})
     - \frac{\mathbf{S} - \mathbf{I}}{\tau_b}

**Test modes:**
  All 6 protocols (FLOW_CURVE, OSCILLATION, RELAXATION, STARTUP, CREEP, LAOS)

**Material examples:**
  - Polymer solutions with chain slip (e.g., dilute PEO in water)
  - Networks with imperfect crosslinks (partial entanglements)
  - Micellar solutions with slip at micelle-solvent interface
  - Colloidal suspensions with hydrodynamic slip
  - Fiber suspensions with non-affine orientation

**Key characteristics:**
  - Non-zero second normal stress difference :math:`N_2 \neq 0` (negative for :math:`\xi > 0`)
  - Normal stress ratio: :math:`N_2/N_1 = -\xi/2` (Johnson-Segalman relation)
  - Shear-thinning flow curve for :math:`\xi > 0`, even with constant breakage
  - Linear response scaled by :math:`1-\xi` in theory; the RheoJAX SAOS prediction omits this factor (see `SAOS Response`_)
  - Slip parameter controls degree of non-affine deformation

**Notation Guide:**
  :math:`\xi` (slip parameter, 0=upper-convected, 1=corotational),
  :math:`\mathbf{D}` (rate of deformation tensor),
  :math:`\mathbf{W}` (vorticity tensor),
  Gordon-Schowalter derivative (mixed convected derivative)

Overview
--------

The Non-Affine variant of the Tanaka-Edwards model replaces the upper-convected derivative
with the **Gordon-Schowalter (mixed) derivative**, introducing a slip parameter :math:`\xi \in [0, 1]`
that controls how chains respond to flow. This modification accounts for the physical
observation that polymer chains in solution do not always deform affinely (i.e., as
material line elements) with the bulk flow.

**Physical Motivation:**

In the classical Tanaka-Edwards model (upper-convected, :math:`\xi = 0`), chains are
assumed to deform **affinely** with the flow: the end-to-end vector :math:`\mathbf{R}`
of a network chain transforms exactly as a material line element embedded in the fluid.
This assumption is valid when:

- Chains are strongly coupled to the surrounding flow
- Hydrodynamic interactions are negligible
- Crosslinks are permanent or very long-lived

However, real polymer chains in solution exhibit **non-affine deformation** due to:

1. **Hydrodynamic interaction**: The solvent flow around chain segments creates a local
   velocity field that differs from the bulk flow, causing chains to slip relative to
   the fluid.

2. **Imperfect coupling**: Physical crosslinks may allow some chain motion relative to
   the network (e.g., partial entanglements, slip at sticker-chain junctions).

3. **Internal degrees of freedom**: Chain conformations can change independently of the
   bulk deformation through internal rearrangements (Rouse modes, breathing modes).

**The Gordon-Schowalter Derivative:**

Gordon and Schowalter (1972) introduced the **mixed derivative** to interpolate between
affine (upper-convected) and non-affine (corotational) chain deformation:

.. math::

   \frac{d\mathbf{S}}{dt}_{\text{GS}} = (1-\xi)(\boldsymbol{\kappa} \cdot \mathbf{S} + \mathbf{S} \cdot \boldsymbol{\kappa}^T)
   + \xi(\mathbf{W} \cdot \mathbf{S} - \mathbf{S} \cdot \mathbf{W})

where:

- :math:`\boldsymbol{\kappa} = \nabla \mathbf{v}` is the velocity gradient tensor
- :math:`\mathbf{D} = (\boldsymbol{\kappa} + \boldsymbol{\kappa}^T)/2` is the rate of deformation tensor (symmetric)
- :math:`\mathbf{W} = (\boldsymbol{\kappa} - \boldsymbol{\kappa}^T)/2` is the vorticity tensor (antisymmetric)
- :math:`\xi \in [0, 1]` is the **slip parameter**

This can equivalently be written as:

.. math::

   \frac{d\mathbf{S}}{dt}_{\text{GS}} = \mathbf{W} \cdot \mathbf{S} - \mathbf{S} \cdot \mathbf{W}
   + a(\mathbf{D} \cdot \mathbf{S} + \mathbf{S} \cdot \mathbf{D})

where :math:`a = 1 - \xi` is the **slip coefficient**.

**Physical Interpretation of ξ:**

- :math:`\xi = 0`: **Upper-convected** (affine deformation)

  Chains deform with the flow. The conformation tensor evolves as
  :math:`d\mathbf{S}/dt = \boldsymbol{\kappa} \cdot \mathbf{S} + \mathbf{S} \cdot \boldsymbol{\kappa}^T - (\mathbf{S} - \mathbf{I})/\tau_b`.
  This gives the standard Tanaka-Edwards (UCM) model.

- :math:`0 < \xi < 1`: **Partial slip**

  Chains rotate with the flow but stretch with reduced coupling :math:`1-\xi`. This is the
  usual regime for polymer solutions with hydrodynamic interaction. Typical values: :math:`\xi = 0.1-0.3`.

- :math:`\xi = 1`: **Corotational** (Jaumann derivative)

  Chains rotate with the fluid vorticity but do not stretch with the rate of deformation.
  The conformation tensor evolves as :math:`d\mathbf{S}/dt = \mathbf{W} \cdot \mathbf{S} - \mathbf{S} \cdot \mathbf{W} - (\mathbf{S} - \mathbf{I})/\tau_b`.
  Starting from :math:`\mathbf{S} = \mathbf{I}`, the network carries no stress.

**Key Prediction: Non-Zero N₂:**

The most important experimental signature of non-affine deformation is a **non-zero second
normal stress difference** :math:`N_2 = \sigma_{yy} - \sigma_{zz}`. The upper-convected
model (ξ=0) predicts :math:`N_2 = 0`, whereas the Gordon-Schowalter model predicts:

.. math::

   N_2 = -\frac{\xi}{2} N_1 \quad \text{(Johnson-Segalman relation)}

In simple shear started from rest, this model obeys the relation at every :math:`Wi`. Experimental
measurement of :math:`N_2/N_1` provides a direct estimate of the slip parameter :math:`\xi`.

**Historical Context:**

The Gordon-Schowalter derivative was introduced in:

- **Gordon RJ, Schowalter WR (1972)** *Anisotropic fluid theory: a different approach to the
  dumbbell theory of dilute polymer solutions*, Trans. Soc. Rheol. 16:79-97.

This framework was later incorporated into constitutive models by:

- **Johnson MW, Segalman D (1977)** *A model for viscoelastic fluid behavior which allows
  non-affine deformation*, J. Non-Newtonian Fluid Mech. 2:255-270. (The "Johnson-Segalman model")

- **Phan-Thien N, Tanner RI (1977)** *A new constitutive equation derived from network
  theory*, J. Non-Newtonian Fluid Mech. 2:353-365. (PTT model with Gordon-Schowalter derivative)

The Johnson-Segalman model is mathematically equivalent to TNT with Gordon-Schowalter
derivative and constant breakage. Its steady flow curve is **non-monotonic** when the
solvent viscosity is small, :math:`\eta_s < G\tau_b(1-\xi)/8`, for any :math:`0 < \xi < 1`.
Homogeneous flow on the decreasing branch is unstable, which leads to **shear banding**.

**When to Use This Model:**

Use TNT Non-Affine when:

1. Experimental :math:`N_2` is measurably negative (typically :math:`|N_2|/N_1 = 0.05-0.2`)
2. Materials show lower :math:`N_1` than predicted by UCM at the same :math:`G` and :math:`\tau_b`
3. Polymer solutions with significant solvent content (hydrodynamic interactions important)
4. Networks with imperfect crosslinks or partial entanglements

If the measured flow curve is monotonic but the fitted model is not, add solvent viscosity
(see `Steady-State Solutions`_) or consider an alternative model (e.g., Giesekus, PTT).

Physical Foundations
--------------------

Decomposition of Velocity Gradient
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The velocity gradient tensor :math:`\boldsymbol{\kappa} = \nabla \mathbf{v}` can be
uniquely decomposed into symmetric and antisymmetric parts:

.. math::

   \boldsymbol{\kappa} = \mathbf{D} + \mathbf{W}

where:

**Rate of deformation tensor** (symmetric):

.. math::

   \mathbf{D} = \frac{1}{2}(\boldsymbol{\kappa} + \boldsymbol{\kappa}^T)

This describes the **pure straining** component of the flow (stretching and compression
along principal axes).

**Vorticity tensor** (antisymmetric):

.. math::

   \mathbf{W} = \frac{1}{2}(\boldsymbol{\kappa} - \boldsymbol{\kappa}^T)

This describes the **pure rotation** component of the flow (vorticity :math:`\boldsymbol{\omega} = \nabla \times \mathbf{v}` is the dual of :math:`\mathbf{W}`).

**For simple shear flow:**

With velocity :math:`\mathbf{v} = \dot{\gamma} y \mathbf{e}_x`, the tensors are:

.. math::

   \boldsymbol{\kappa} = \begin{pmatrix}
   0 & \dot{\gamma} & 0 \\
   0 & 0 & 0 \\
   0 & 0 & 0
   \end{pmatrix}, \quad
   \mathbf{D} = \frac{\dot{\gamma}}{2} \begin{pmatrix}
   0 & 1 & 0 \\
   1 & 0 & 0 \\
   0 & 0 & 0
   \end{pmatrix}, \quad
   \mathbf{W} = \frac{\dot{\gamma}}{2} \begin{pmatrix}
   0 & 1 & 0 \\
   -1 & 0 & 0 \\
   0 & 0 & 0
   \end{pmatrix}

Upper-Convected vs. Gordon-Schowalter
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Upper-convected derivative:**

.. math::

   \frac{d\mathbf{S}}{dt}_{\text{UC}} = \boldsymbol{\kappa} \cdot \mathbf{S} + \mathbf{S} \cdot \boldsymbol{\kappa}^T
   = \mathbf{D} \cdot \mathbf{S} + \mathbf{S} \cdot \mathbf{D} + \mathbf{W} \cdot \mathbf{S} - \mathbf{S} \cdot \mathbf{W}

This has both straining (:math:`\mathbf{D}`) and rotational (:math:`\mathbf{W}`) contributions.
Physically, the conformation tensor :math:`\mathbf{S}` evolves as if the end-to-end vector
:math:`\mathbf{R}` were a **material line element** embedded in the fluid.

**Gordon-Schowalter derivative:**

.. math::

   \frac{d\mathbf{S}}{dt}_{\text{GS}} = a(\mathbf{D} \cdot \mathbf{S} + \mathbf{S} \cdot \mathbf{D})
   + (\mathbf{W} \cdot \mathbf{S} - \mathbf{S} \cdot \mathbf{W})

where :math:`a = 1 - \xi`. The straining contribution is **reduced by factor** :math:`a`,
while the rotation is unchanged. This represents chains that:

- Rotate with the fluid vorticity :math:`\mathbf{W}` (full coupling)
- Stretch with the rate of deformation :math:`\mathbf{D}` but with reduced coupling factor :math:`a`

**Physical mechanism:**

For a polymer chain in solution, the **hydrodynamic drag** on chain segments creates a
local flow field that opposes the bulk straining. The net result is that the chain
stretches less than a material line element would. The parameter :math:`\xi` quantifies
the degree of this slip.

Alternatively, in network systems, :math:`\xi > 0` can arise from:

- **Imperfect crosslinks**: Stickers that allow some chain motion relative to the junction
- **Entanglements**: Topological constraints that couple chains to local environment rather than bulk flow
- **Slip at interfaces**: Chain ends or loops that can slide along aggregates or surfaces

Simple Shear Components
~~~~~~~~~~~~~~~~~~~~~~~

For simple shear with :math:`\boldsymbol{\kappa} = \dot{\gamma} \mathbf{e}_x \otimes \mathbf{e}_y`,
the Gordon-Schowalter derivative gives:

.. math::

   \left(\frac{d\mathbf{S}}{dt}\right)_{\text{GS}} =
   \begin{pmatrix}
   (2-\xi) \dot{\gamma} S_{xy} & \dot{\gamma} S_{yy} - \frac{\xi}{2} \dot{\gamma} (S_{xx} + S_{yy}) & 0 \\
   \dot{\gamma} S_{yy} - \frac{\xi}{2} \dot{\gamma} (S_{xx} + S_{yy}) & -\xi \dot{\gamma} S_{xy} & 0 \\
   0 & 0 & 0
   \end{pmatrix}

Extracting the relevant components:

.. math::

   \frac{dS_{xx}}{dt} &= (2-\xi) \dot{\gamma} S_{xy} - \frac{S_{xx} - 1}{\tau_b}

   \frac{dS_{yy}}{dt} &= -\xi \dot{\gamma} S_{xy} - \frac{S_{yy} - 1}{\tau_b}

   \frac{dS_{zz}}{dt} &= -\frac{S_{zz} - 1}{\tau_b}

   \frac{dS_{xy}}{dt} &= \dot{\gamma} S_{yy} - \frac{\xi}{2} \dot{\gamma} (S_{xx} + S_{yy}) - \frac{S_{xy}}{\tau_b}

Simplifying the :math:`S_{xy}` equation:

.. math::

   \frac{dS_{xy}}{dt} = \dot{\gamma} \left[S_{yy} - \frac{\xi}{2}(S_{xx} + S_{yy})\right] - \frac{S_{xy}}{\tau_b}
   = \dot{\gamma} \left[(1 - \frac{\xi}{2}) S_{yy} - \frac{\xi}{2} S_{xx}\right] - \frac{S_{xy}}{\tau_b}

**Key observations:**

1. **S_yy evolution**: For :math:`\xi > 0`, :math:`dS_{yy}/dt` now has a term
   :math:`-\xi \dot{\gamma} S_{xy}` that couples to shear. This makes :math:`S_{yy} \neq 1`
   at steady state, unlike the upper-convected case.

2. **S_xy evolution**: The effective "creation" of shear conformation is reduced by the
   factor :math:`(1 - \xi/2)` on :math:`S_{yy}` and an additional :math:`-\xi/2` term
   on :math:`S_{xx}`.

3. **S_zz uncoupled**: The vorticity direction component is unaffected by slip in 2D shear.

Effect on Normal Stresses
~~~~~~~~~~~~~~~~~~~~~~~~~~

The stress tensor is still :math:`\boldsymbol{\sigma} = G(\mathbf{S} - \mathbf{I})`, so:

.. math::

   \sigma_{xx} = G(S_{xx} - 1), \quad \sigma_{yy} = G(S_{yy} - 1), \quad \sigma_{zz} = G(S_{zz} - 1)

Normal stress differences:

.. math::

   N_1 &= \sigma_{xx} - \sigma_{yy} = G(S_{xx} - S_{yy})

   N_2 &= \sigma_{yy} - \sigma_{zz} = G(S_{yy} - S_{zz})

For :math:`\xi = 0` (upper-convected), at steady state :math:`S_{yy} = S_{zz} = 1`, so :math:`N_2 = 0`.

For :math:`\xi > 0`, the coupling term :math:`-\xi \dot{\gamma} S_{xy}` in :math:`dS_{yy}/dt`
causes :math:`S_{yy}` to deviate from 1, leading to :math:`N_2 \neq 0`.

The **sign** of :math:`N_2` is determined by the sign of :math:`S_{yy} - 1`. Since
:math:`dS_{yy}/dt = -\xi \dot{\gamma} S_{xy} - (S_{yy} - 1)/\tau_b` and :math:`S_{xy} > 0`
for :math:`\dot{\gamma} > 0`, the steady-state value of :math:`S_{yy}` will be **less than 1**
(chains are compressed in the gradient direction), giving :math:`N_2 < 0`.

This is a universal feature of the Gordon-Schowalter model and is consistent with
experimental observations for many polymer solutions.

Governing Equations
-------------------

Constitutive Equation
~~~~~~~~~~~~~~~~~~~~~

The full evolution equation for the conformation tensor with Gordon-Schowalter derivative is:

.. math::

   \frac{d\mathbf{S}}{dt} = (1-\xi)(\boldsymbol{\kappa} \cdot \mathbf{S} + \mathbf{S} \cdot \boldsymbol{\kappa}^T)
   + \xi(\mathbf{W} \cdot \mathbf{S} - \mathbf{S} \cdot \mathbf{W})
   - \frac{\mathbf{S} - \mathbf{I}}{\tau_b}

Alternatively, using :math:`a = 1 - \xi`:

.. math::

   \frac{d\mathbf{S}}{dt} = \mathbf{W} \cdot \mathbf{S} - \mathbf{S} \cdot \mathbf{W}
   + a(\mathbf{D} \cdot \mathbf{S} + \mathbf{S} \cdot \mathbf{D})
   - \frac{\mathbf{S} - \mathbf{I}}{\tau_b}

**For simple shear:**

.. math::

   \frac{dS_{xx}}{dt} &= (2-\xi) \dot{\gamma} S_{xy} - \frac{S_{xx} - 1}{\tau_b}

   \frac{dS_{yy}}{dt} &= -\xi \dot{\gamma} S_{xy} - \frac{S_{yy} - 1}{\tau_b}

   \frac{dS_{zz}}{dt} &= -\frac{S_{zz} - 1}{\tau_b}

   \frac{dS_{xy}}{dt} &= \dot{\gamma} \left[(1 - \frac{\xi}{2}) S_{yy} - \frac{\xi}{2} S_{xx}\right] - \frac{S_{xy}}{\tau_b}

**Total stress:**

.. math::

   \sigma_{xy} &= G S_{xy} + \eta_s \dot{\gamma}

   N_1 &= G(S_{xx} - S_{yy})

   N_2 &= G(S_{yy} - S_{zz})

Steady-State Solutions
~~~~~~~~~~~~~~~~~~~~~~~

At steady state, :math:`d\mathbf{S}/dt = \mathbf{0}`. Solving the ODEs for simple shear:

From :math:`dS_{zz}/dt = 0`:

.. math::

   S_{zz} = 1

From :math:`dS_{xy}/dt = 0`:

.. math::

   \dot{\gamma} \left[(1 - \frac{\xi}{2}) S_{yy} - \frac{\xi}{2} S_{xx}\right] = \frac{S_{xy}}{\tau_b}

   \Rightarrow S_{xy} = \tau_b \dot{\gamma} \left[(1 - \frac{\xi}{2}) S_{yy} - \frac{\xi}{2} S_{xx}\right]

From :math:`dS_{yy}/dt = 0`:

.. math::

   -\xi \dot{\gamma} S_{xy} = \frac{S_{yy} - 1}{\tau_b}

   \Rightarrow S_{yy} = 1 - \xi \tau_b \dot{\gamma} S_{xy}

From :math:`dS_{xx}/dt = 0`:

.. math::

   (2-\xi) \dot{\gamma} S_{xy} = \frac{S_{xx} - 1}{\tau_b}

   \Rightarrow S_{xx} = 1 + (2-\xi) \tau_b \dot{\gamma} S_{xy}

Substituting :math:`S_{yy}` and :math:`S_{xx}` into the expression for :math:`S_{xy}`:

.. math::

   S_{xy} = \tau_b \dot{\gamma} \left[(1 - \frac{\xi}{2})(1 - \xi \tau_b \dot{\gamma} S_{xy})
   - \frac{\xi}{2}(1 + (2-\xi) \tau_b \dot{\gamma} S_{xy})\right]

Expanding:

.. math::

   S_{xy} = \tau_b \dot{\gamma} \left[(1 - \frac{\xi}{2}) - (1 - \frac{\xi}{2}) \xi \tau_b \dot{\gamma} S_{xy}
   - \frac{\xi}{2} - \frac{\xi}{2}(2-\xi) \tau_b \dot{\gamma} S_{xy}\right]

.. math::

   S_{xy} = \tau_b \dot{\gamma} \left[1 - \xi - \xi \tau_b \dot{\gamma} S_{xy} \left[(1 - \frac{\xi}{2})
   + \frac{2-\xi}{2}\right]\right]

.. math::

   S_{xy} = \tau_b \dot{\gamma} \left[1 - \xi - \xi \tau_b \dot{\gamma} S_{xy} \left[\frac{2 - \xi + 2 - \xi}{2}\right]\right]

.. math::

   S_{xy} = \tau_b \dot{\gamma} \left[1 - \xi - \xi \tau_b \dot{\gamma} S_{xy} (2 - \xi)\right]

Rearranging:

.. math::

   S_{xy} \left[1 + \xi (2-\xi) (\tau_b \dot{\gamma})^2\right] = \tau_b \dot{\gamma} (1 - \xi)

   \Rightarrow S_{xy} = \frac{\tau_b \dot{\gamma} (1 - \xi)}{1 + \xi (2-\xi) (\tau_b \dot{\gamma})^2}

With :math:`Wi = \tau_b \dot{\gamma}`, the steady-state results are exact for constant breakage:

.. math::

   \sigma_{xy} &= \frac{G (1-\xi)\, Wi}{1 + \xi(2-\xi)\, Wi^2} + \eta_s \dot{\gamma}

   N_1 &= \frac{2 G (1-\xi)\, Wi^2}{1 + \xi(2-\xi)\, Wi^2}

   N_2 &= -\frac{\xi}{2} N_1

**Consequences:**

- The zero-shear viscosity is :math:`\eta_0 = G\tau_b(1-\xi) + \eta_s`, so it depends on :math:`\xi`.
- The model **shear thins** for :math:`0 < \xi < 1`, even with constant breakage. Only
  :math:`\xi = 0` is Newtonian.
- The network stress has a maximum at :math:`Wi = 1/\sqrt{\xi(2-\xi)}`. The total stress stays
  monotonic only if :math:`\eta_s \ge G\tau_b(1-\xi)/8`. With the default :math:`\eta_s = 0`,
  the flow curve is always non-monotonic for :math:`0 < \xi < 1`, and shear banding can occur.
- :math:`N_1` is quadratic at low rates and levels off at :math:`2G(1-\xi)/[\xi(2-\xi)]`.

SAOS Response
~~~~~~~~~~~~~

Linearizing about :math:`\mathbf{S} = \mathbf{I}`, the shear component obeys

.. math::

   \frac{dS_{xy}}{dt} = (1-\xi)\dot{\gamma} - \frac{S_{xy}}{\tau_b}

because :math:`S_{xx} - 1` and :math:`S_{yy} - 1` are second order in strain. The linear moduli
of the constitutive equation are therefore the base TNT moduli multiplied by :math:`1-\xi`:

.. math::

   G'(\omega) &= G(1-\xi) \frac{(\omega\tau_b)^2}{1 + (\omega\tau_b)^2}

   G''(\omega) &= G(1-\xi) \frac{\omega\tau_b}{1 + (\omega\tau_b)^2} + \eta_s \omega

.. warning::

   **The RheoJAX SAOS prediction omits the factor** :math:`1-\xi`. ``predict_saos`` and
   ``test_mode='oscillation'`` use the base TNT formula for every :math:`\xi`, whereas the flow
   curve, startup, creep, relaxation and LAOS calculations include the slip. For :math:`\xi > 0`
   the predicted :math:`|\eta^*|` at low frequency is therefore larger than the predicted
   zero-shear viscosity. A modulus :math:`G_{SAOS}` fitted to SAOS data corresponds to
   :math:`G(1-\xi)`: use :math:`G = G_{SAOS}/(1-\xi)` in the other protocols.

Relaxation
~~~~~~~~~~

For stress relaxation after cessation of shear, the evolution equation with :math:`\dot{\gamma} = 0` is:

.. math::

   \frac{d\mathbf{S}}{dt} = -\frac{\mathbf{S} - \mathbf{I}}{\tau_b}

This is identical to the upper-convected case, since the Gordon-Schowalter terms vanish
when :math:`\boldsymbol{\kappa} = \mathbf{0}`. Therefore:

.. math::

   \mathbf{S}(t) = \mathbf{I} + [\mathbf{S}(0) - \mathbf{I}] e^{-t/\tau_b}

For cessation of steady shear, the network stress is

.. math::

   \sigma(t) = \sigma(0)\, e^{-t/\tau_b}, \qquad
   \sigma(0) = \frac{G(1-\xi)\,\tau_b\dot{\gamma}}{1 + \xi(2-\xi)(\tau_b\dot{\gamma})^2}

**The relaxation time is independent of ξ**, but the initial stress is not, because the slip
parameter affects the flow before cessation.

Parameters
----------

.. list-table:: TNT Non-Affine Model Parameters
   :widths: 15 10 10 15 10 40
   :header-rows: 1

   * - Parameter
     - Symbol
     - Default
     - Bounds
     - Units
     - Description
   * - **G**
     - :math:`G`
     - 1000
     - (1, 10\ :sup:`8`)
     - Pa
     - Network elastic modulus
   * - **tau_b**
     - :math:`\tau_b`
     - 1.0
     - (10\ :sup:`-6`, 10\ :sup:`4`)
     - s
     - Mean bond lifetime
   * - :math:`\eta_s`
     - :math:`\eta_s`
     - 0.0
     - (0, 10\ :sup:`4`)
     - Pa·s
     - Solvent viscosity
   * - **xi**
     - :math:`\xi`
     - 0.0
     - (0, 1)
     - dimensionless
     - Slip parameter (0=affine UCM, 1=corotational)

Parameter Interpretation
~~~~~~~~~~~~~~~~~~~~~~~~

**Slip parameter (ξ):**

The slip parameter :math:`\xi \in [0, 1]` controls the degree of non-affine deformation:

- :math:`\xi = 0`: **Affine (upper-convected)** — Chains deform as material line elements
- :math:`\xi = 0.1-0.3`: **Weak slip** — Typical for polymer solutions with hydrodynamic interaction
- :math:`\xi > 0.5`: **Strong slip** — Unusual for polymer networks; check for wall slip
- :math:`\xi = 1`: **Corotational** — Chains rotate but do not stretch; no network stress

**Experimental determination:**

The most direct method to measure :math:`\xi` is from the **second normal stress difference**:

.. math::

   \xi = -2 \frac{N_2}{N_1}

This requires simultaneous measurement of :math:`N_1` and :math:`N_2` using cone-plate
or cone-partitioned plate rheometry.

**Typical values:**

- **Dilute polymer solutions** (e.g., PEO in water): :math:`\xi = 0.1-0.2`
- **Concentrated polymer solutions**: :math:`\xi = 0.05-0.15` (stronger entanglement reduces slip)
- **Wormlike micelles**: :math:`\xi = 0.1-0.3`
- **Colloidal suspensions**: :math:`\xi = 0-0.5` (depends on particle shape and interaction)

**Other parameters (** :math:`G, \tau_b, \eta_s` **):**

See :ref:`model-tnt-tanaka-edwards` for detailed interpretation of :math:`G`, :math:`\tau_b`,
and :math:`\eta_s`. These parameters have the same physical meaning as in the base TNT model.

Validity and Assumptions
-------------------------

The TNT Non-Affine model is valid under the following conditions:

**1. Monotonic flow curve:**

For :math:`0 < \xi < 1` and :math:`\eta_s < G\tau_b(1-\xi)/8` the flow curve has a maximum. The
homogeneous solution is then not observable on the decreasing branch.

**2. Constant breakage rate:**

Same as base TNT: bond lifetime :math:`\tau_b` is independent of chain stretch. For
force-dependent breakage, combine with the Bell variant: ``TNTSingleMode(breakage="bell", xi=0.2)``.

**3. Affine vs. non-affine deformation:**

The slip parameter :math:`\xi` is assumed constant, independent of :math:`Wi`. In reality,
hydrodynamic slip may vary with flow rate.

**4. Homogeneous flow:**

No spatial gradients or shear banding. Inhomogeneous flow may develop spontaneously where
the flow curve decreases.

**5. Linear stress formula:**

Stress is :math:`\boldsymbol{\sigma} = G(\mathbf{S} - \mathbf{I})`. For finite extensibility,
use FENE-P: ``TNTSingleMode(stress_type="fene", xi=0.2)``.

**6. All other base TNT assumptions:**

See :ref:`model-tnt-tanaka-edwards` for full list (instant reformation, monodisperse network,
no entanglements, incompressibility).

Regimes and Behavior
---------------------

**Low Wi (Wi << 1):**

- Viscous-dominated, :math:`\sigma \approx \eta_0 \dot{\gamma}` with :math:`\eta_0 = G\tau_b(1-\xi) + \eta_s`
- :math:`N_1` and :math:`N_2` both negligible
- :math:`\xi` only rescales the stress by :math:`1-\xi`

**Moderate Wi** (:math:`\text{Wi} \sim 1`):

- Shear thinning begins; stress overshoot appears in startup
- :math:`N_2 = -(\xi/2) N_1` becomes measurable

**High Wi (Wi >> 1):**

- Network shear stress decreases as :math:`1/\dot{\gamma}`; :math:`N_1` levels off
- :math:`N_2/N_1 = -\xi/2` still holds
- Shear banding is possible if the solvent viscosity is small

**Key behavioral differences from UCM (ξ=0):**

1. **Non-zero N₂**: The primary experimental signature
2. **Reduced chain stretching**: :math:`S_{xx}` grows more slowly with :math:`Wi`
3. **Compression in gradient direction**: :math:`S_{yy} < 1` at steady state
4. **Shear thinning and startup overshoot**: Both absent for :math:`\xi = 0`
5. **Same relaxation time**: Stress decays with :math:`\tau_b` after cessation
6. **Same SAOS (in RheoJAX implementation only)**: Moduli use the base TNT formula

What You Can Learn
------------------

Fitting the TNT Non-Affine model to experimental data provides:

**From normal stress measurements (N₁, N₂ vs. γ̇):**

1. **Slip parameter (ξ)**: Directly from :math:`N_2/N_1 = -\xi/2`
2. **Degree of hydrodynamic interaction**: Larger :math:`\xi` indicates stronger slip
3. **Chain-flow coupling**: :math:`\xi = 0` means perfect coupling, :math:`\xi > 0` means imperfect

**From flow curve (σ vs. γ̇):**

1. **Zero-shear viscosity (η₀)**: Gives :math:`G\tau_b(1-\xi) + \eta_s`
2. **Slip parameter**: The onset of thinning, :math:`\dot{\gamma} \approx 1/(\tau_b\sqrt{\xi(2-\xi)})`, constrains :math:`\xi` if :math:`\tau_b` is known

**From SAOS (** :math:`G', G''` **vs.** :math:`\omega` **):**

1. **Bond lifetime (τ_b)**: Same interpretation as base TNT
2. **Network modulus**: The fitted value corresponds to :math:`G(1-\xi)`, because the RheoJAX SAOS formula omits the slip

**From startup and creep:**

Startup differs qualitatively from base TNT: the stress **overshoots** at :math:`Wi \gtrsim 1`.
For :math:`\xi = 0.3` and :math:`\eta_s = 0`, the peak is about 1.1 times the steady stress at
:math:`Wi = 1` and 6.7 times at :math:`Wi = 10`.

**Temperature dependence:**

If :math:`\xi` varies with temperature, this indicates temperature-dependent hydrodynamic
interaction or chain-solvent coupling. Typically :math:`\xi` is weakly temperature-dependent
for polymer solutions.

Experimental Design
-------------------

**Recommended protocols:**

1. **SAOS (for G, τ_b):**

   Same as base TNT. Frequency range covering :math:`\omega_c = 1/\tau_b`.

2. **Normal stress measurements (essential for ξ):**

   - **Cone-plate geometry**: Gives :math:`N_1`; :math:`N_2` needs one of the methods listed below
   - Shear rate range: :math:`10^{-2}` to :math:`10^2` s\ :sup:`-1`
   - Check: Plot :math:`N_2/N_1` vs. :math:`\dot{\gamma}` — should be constant at :math:`-\xi/2`

3. **Steady-state flow (validation):**

   - Check that the observed thinning matches :math:`\eta \propto 1/[1 + \xi(2-\xi)Wi^2]`
   - If it does not, add force-dependent breakage: ``breakage="bell"``

4. **Stress relaxation (optional):**

   - Provides :math:`\tau_b` independent of :math:`\xi`
   - Same protocol as base TNT

**Critical experimental requirement:**

Measurement of :math:`N_2` requires specialized rheometry:

- **Cone-partitioned plate (CPP)**: Separates :math:`N_1` and :math:`N_2` contributions
- **Cone-plate with edge geometry analysis**: Advanced technique
- **Parallel plate**: Gives only the combination :math:`N_1 - N_2`; combine with cone-plate :math:`N_1`

If :math:`N_2` cannot be measured, :math:`\xi` can only be inferred indirectly, from shear thinning
or startup overshoot, and other mechanisms produce both. In this case, use :math:`\xi = 0` (base TNT) or estimate from literature values for similar
materials.

Computational Implementation
-----------------------------

**RheoJAX implementation:**

Create TNT Non-Affine model by setting :math:`\xi > 0`:

.. code-block:: python

   from rheojax.models import TNTSingleMode

   # Non-affine with slip parameter ξ=0.2
   model = TNTSingleMode(xi=0.2)

   # Can combine with other variants
   model_bell = TNTSingleMode(breakage="bell", xi=0.2)  # Bell + GS
   model_fene = TNTSingleMode(stress_type="fene", xi=0.2)  # FENE + GS
   model_full = TNTSingleMode(breakage="bell", stress_type="fene", xi=0.3)  # All variants

**Test modes:**

All 6 protocols are supported:

- **OSCILLATION**: Uses base TNT formula (ξ-independent in current implementation)
- **RELAXATION**: ODE integration from the steady pre-shear state
- **STARTUP**: ODE integration with Gordon-Schowalter derivative
- **FLOW_CURVE**: Steady state of the slip equations (shear thinning for :math:`\xi > 0`)
- **CREEP**: ODE integration with stress constraint
- **LAOS**: ODE integration over multiple cycles

**ODE solver:**

For :math:`\xi > 0`, the conformation tensor evolution uses the Gordon-Schowalter kernel
from `_kernels.py`:

.. code-block:: python

   def gordon_schowalter_2d(S_xx, S_yy, S_zz, S_xy, gamma_dot, xi):
       conv_xx = (2.0 - xi) * gamma_dot * S_xy
       conv_yy = -xi * gamma_dot * S_xy
       conv_xy = gamma_dot * S_yy - 0.5 * xi * gamma_dot * (S_xx + S_yy)
       return conv_xx, conv_yy, conv_xy

This is called within the ODE RHS builder ``build_tnt_ode_rhs(breakage_type, use_fene, use_gs=True)``.

**ODE solver settings:**

The time-dependent protocols use adaptive explicit Runge-Kutta steps (``Tsit5``).

Fitting Guidance
----------------

**Fitting workflow:**

1. **Step 1: Fit SAOS to get G, τ_b, η_s**

   .. code-block:: python

      model = TNTSingleMode(xi=0.0)  # Start with ξ=0
      model.fit(omega, G_star, test_mode='oscillation')
      G_saos = model.G  # corresponds to G*(1 - xi)
      tau_b_init = model.tau_b
      eta_s_init = model.eta_s

2. **Step 2: Measure N₁ and N₂ from steady shear**

   Compute :math:`N_2/N_1` ratio to estimate :math:`\xi`:

   .. code-block:: python

      xi_estimate = -2 * np.mean(N2 / N1)  # Average over Wi > 1
      G_init = G_saos / (1 - xi_estimate)

3. **Step 3: Fit with fixed ξ or let ξ vary**

   .. code-block:: python

      # Option A: Fix ξ from N2/N1 estimate
      model = TNTSingleMode(xi=xi_estimate)
      model.fit(gamma_dot, sigma, test_mode='flow_curve')

      # Option B: Let ξ be a free parameter (harder to fit)
      # Note: ξ is not a ParameterSet parameter in current implementation
      # It's a constructor argument, so fitting requires custom wrapper

4. **Step 4: Validate with startup or LAOS**

   Check that transient predictions match data.

**Important notes:**

- In the current RheoJAX implementation, :math:`\xi` is a **constructor parameter**,
  not a fittable parameter in the ``ParameterSet``. To fit :math:`\xi`, you would need
  to create a custom objective function that tries different :math:`\xi` values.

- For practical use, **estimate ξ from N₂/N₁** and use it as a fixed parameter.

- Bayesian inference with :math:`\xi` as a free parameter would require extending the
  model to add :math:`\xi` to the ``ParameterSet``.

**Typical fitting issues:**

1. **N₂ data too noisy**: :math:`N_2` is small (typically 5-20% of :math:`N_1`), so
   experimental noise makes :math:`\xi` estimation difficult. Average over multiple
   measurements or use high-precision rheometry.

2. **Non-monotonic flow curve**: Expected for small :math:`\eta_s`. If the data are monotonic, fit
   :math:`\eta_s` or consider an alternative model (Giesekus, PTT).

3. **Measured thinning is not captured**: Slip fixes the thinning shape. Add
   ``breakage="bell"`` if the data require a different one.

Usage
-----

**Basic usage with ξ > 0:**

.. code-block:: python

   from rheojax.models import TNTSingleMode
   import numpy as np
   import matplotlib.pyplot as plt

   # Create non-affine model with ξ=0.2
   model = TNTSingleMode(xi=0.2)
   model.parameters.set_value('G', 1000)  # Pa
   model.parameters.set_value('tau_b', 1.0)  # s
   model.parameters.set_value('eta_s', 0.1)  # Pa·s

   # Predict normal stresses
   gamma_dot = np.logspace(-2, 2, 50)
   N1, N2 = model.predict_normal_stresses(gamma_dot)

   # Plot N2/N1 ratio
   ratio = N2 / N1
   plt.figure(figsize=(8, 6))
   plt.semilogx(gamma_dot, ratio, 'o-')
   plt.axhline(-model.xi / 2, color='red', linestyle='--',
               label=f'Johnson-Segalman: -ξ/2 = {-model.xi/2:.2f}')
   plt.xlabel('Shear rate (s⁻¹)')
   plt.ylabel('N₂ / N₁')
   plt.legend()
   plt.grid(True, alpha=0.3)
   plt.title(f'Second Normal Stress Ratio (ξ = {model.xi})')
   plt.show()

**Comparison with UCM (ξ=0):**

.. code-block:: python

   # Compare ξ=0 (UCM) vs. ξ=0.2 (GS)
   model_ucm = TNTSingleMode(xi=0.0)
   model_ucm.parameters.set_value('G', 1000)
   model_ucm.parameters.set_value('tau_b', 1.0)

   model_gs = TNTSingleMode(xi=0.2)
   model_gs.parameters.set_value('G', 1000)
   model_gs.parameters.set_value('tau_b', 1.0)

   gamma_dot = np.logspace(-2, 2, 50)
   N1_ucm, N2_ucm = model_ucm.predict_normal_stresses(gamma_dot)
   N1_gs, N2_gs = model_gs.predict_normal_stresses(gamma_dot)

   fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

   # N1 comparison
   ax1.loglog(gamma_dot, N1_ucm, 'o-', label='ξ=0 (UCM)')
   ax1.loglog(gamma_dot, N1_gs, 's-', label='ξ=0.2 (GS)')
   ax1.set_xlabel('Shear rate (s⁻¹)')
   ax1.set_ylabel('N₁ (Pa)')
   ax1.legend()
   ax1.grid(True, alpha=0.3)
   ax1.set_title('First Normal Stress Difference')

   # N2 comparison
   ax2.loglog(gamma_dot, np.abs(N2_ucm) + 1e-10, 'o-', label='ξ=0 (N₂=0)')
   ax2.loglog(gamma_dot, np.abs(N2_gs), 's-', label='ξ=0.2 (N₂≠0)')
   ax2.set_xlabel('Shear rate (s⁻¹)')
   ax2.set_ylabel('|N₂| (Pa)')
   ax2.legend()
   ax2.grid(True, alpha=0.3)
   ax2.set_title('Second Normal Stress Difference (absolute)')

   plt.tight_layout()
   plt.show()

**Startup flow with ξ:**

.. code-block:: python

   # Startup at constant shear rate
   t = np.linspace(0, 5, 200)
   gamma_dot = 1.0

   # Compare ξ=0 vs. ξ=0.3
   model_low = TNTSingleMode(xi=0.0)
   model_low.parameters.set_value('G', 1000)
   model_low.parameters.set_value('tau_b', 1.0)
   model_low.parameters.set_value('eta_s', 0.0)

   model_high = TNTSingleMode(xi=0.3)
   model_high.parameters.set_value('G', 1000)
   model_high.parameters.set_value('tau_b', 1.0)
   model_high.parameters.set_value('eta_s', 0.0)

   sigma_low = model_low.simulate_startup(t, gamma_dot)
   sigma_high = model_high.simulate_startup(t, gamma_dot)

   plt.figure(figsize=(8, 6))
   plt.plot(t, sigma_low, 'o-', label='ξ=0 (UCM)', markersize=3)
   plt.plot(t, sigma_high, 's-', label='ξ=0.3 (GS)', markersize=3)
   plt.xlabel('Time (s)')
   plt.ylabel('Shear stress (Pa)')
   plt.legend()
   plt.grid(True, alpha=0.3)
   plt.title('Startup Flow (γ̇ = 1 s⁻¹)')
   plt.show()

**Combining with Bell breakage:**

.. code-block:: python

   # Bell force-dependent breakage + Gordon-Schowalter slip
   model_bell_gs = TNTSingleMode(breakage="bell", xi=0.2)
   model_bell_gs.parameters.set_value('G', 1000)
   model_bell_gs.parameters.set_value('tau_b', 1.0)
   model_bell_gs.parameters.set_value('eta_s', 0.0)
   model_bell_gs.parameters['nu'].value = 2.0  # Force sensitivity

   # Slip and force-dependent breakage both cause shear thinning
   gamma_dot = np.logspace(-2, 2, 50)
   sigma = model_bell_gs.predict(gamma_dot, test_mode='flow_curve')
   eta = sigma / gamma_dot

   plt.figure(figsize=(8, 6))
   plt.loglog(gamma_dot, eta, 'o-')
   plt.xlabel('Shear rate (s⁻¹)')
   plt.ylabel('Viscosity (Pa·s)')
   plt.grid(True, alpha=0.3)
   plt.title('Shear-Thinning Flow Curve (Bell + GS, ξ=0.2, ν=2)')
   plt.show()

**Estimating ξ from experimental N₂ data:**

.. code-block:: python

   # Synthetic experimental data
   np.random.seed(42)
   gamma_dot_exp = np.logspace(-1, 2, 20)

   # True model: ξ=0.25
   model_true = TNTSingleMode(xi=0.25)
   model_true.parameters.set_value('G', 1000)
   model_true.parameters.set_value('tau_b', 1.0)
   N1_true, N2_true = model_true.predict_normal_stresses(gamma_dot_exp)

   # Add noise
   N1_data = N1_true * (1 + 0.05 * np.random.randn(len(gamma_dot_exp)))
   N2_data = N2_true * (1 + 0.1 * np.random.randn(len(gamma_dot_exp)))  # More noise on N2

   # Estimate ξ from N2/N1 ratio (use high-Wi points only)
   Wi = model_true.tau_b * gamma_dot_exp
   mask = Wi > 1  # Use only Wi > 1 for estimation
   ratio_data = N2_data[mask] / N1_data[mask]
   xi_estimate = -2 * np.mean(ratio_data)

   print(f"True ξ: {model_true.xi:.3f}")
   print(f"Estimated ξ: {xi_estimate:.3f}")
   print(f"Error: {100 * abs(xi_estimate - model_true.xi) / model_true.xi:.1f}%")

   # Validate with fitted model
   model_fit = TNTSingleMode(xi=xi_estimate)
   model_fit.parameters.set_value('G', model_true.G)
   model_fit.parameters.set_value('tau_b', model_true.tau_b)
   N1_fit, N2_fit = model_fit.predict_normal_stresses(gamma_dot_exp)

   fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

   # N1
   ax1.loglog(gamma_dot_exp, N1_data, 'o', label='Data')
   ax1.loglog(gamma_dot_exp, N1_fit, '-', label='Fit')
   ax1.set_xlabel('Shear rate (s⁻¹)')
   ax1.set_ylabel('N₁ (Pa)')
   ax1.legend()
   ax1.grid(True, alpha=0.3)
   ax1.set_title('First Normal Stress')

   # N2
   ax2.loglog(gamma_dot_exp, np.abs(N2_data), 'o', label='Data')
   ax2.loglog(gamma_dot_exp, np.abs(N2_fit), '-', label=f'Fit (ξ={xi_estimate:.3f})')
   ax2.set_xlabel('Shear rate (s⁻¹)')
   ax2.set_ylabel('|N₂| (Pa)')
   ax2.legend()
   ax2.grid(True, alpha=0.3)
   ax2.set_title('Second Normal Stress (absolute)')

   plt.tight_layout()
   plt.show()

Gordon-Schowalter Derivative --- Explicit Form
-----------------------------------------------

The Gordon-Schowalter derivative provides a one-parameter family interpolating between
the **upper-convected** (:math:`\xi=0`) and **corotational** (:math:`\xi=1`) derivatives:

.. math::

   \overset{\nabla_\xi}{\mathbf{S}} = \frac{d\mathbf{S}}{dt}
   - \mathbf{L} \cdot \mathbf{S} - \mathbf{S} \cdot \mathbf{L}^T
   + \xi\left(\mathbf{D} \cdot \mathbf{S} + \mathbf{S} \cdot \mathbf{D}\right)

where :math:`\mathbf{L} = \boldsymbol{\kappa}` is the velocity gradient,
:math:`\mathbf{D} = (\mathbf{L} + \mathbf{L}^T)/2` is the rate of deformation tensor,
and :math:`\xi \in [0, 1]` is the slip parameter.

**Decomposition.**
The velocity gradient decomposes as :math:`\mathbf{L} = \mathbf{D} + \mathbf{W}`, where
:math:`\mathbf{W} = (\mathbf{L} - \mathbf{L}^T)/2` is the vorticity tensor.  In terms
of this decomposition the derivative separates cleanly into a stretching part (scaled by
:math:`1 - \xi`) and a rotation part (unscaled):

- :math:`\xi = 0` --- **Upper-convected derivative** (affine motion, chains follow the flow exactly).
- :math:`\xi = 1` --- **Corotational (Jaumann) derivative** (chains rotate with the vorticity only).
- :math:`0 < \xi < 1` --- Intermediate slip: chains *partially* decouple from the stretching
  component of the flow while retaining full coupling to the rotational component.

The TNT non-affine ODE therefore becomes:

.. math::

   \frac{d\mathbf{S}}{dt}
   = (1-\xi)\bigl(\boldsymbol{\kappa} \cdot \mathbf{S}
   + \mathbf{S} \cdot \boldsymbol{\kappa}^T\bigr)
   + \xi\bigl(\mathbf{W} \cdot \mathbf{S} - \mathbf{S} \cdot \mathbf{W}\bigr)
   - \frac{\mathbf{S} - \mathbf{I}}{\tau_b}

The first group captures the *reduced* affine stretching (factor :math:`1 - \xi`), the
second group captures the *full* vorticity coupling, and the last term is the usual
Maxwellian relaxation toward the isotropic rest state :math:`\mathbf{I}`.

Lodge-Meissner Relation Violation
---------------------------------

The Lodge-Meissner relation is a rigorous identity for any model built on the
upper-convected derivative.  After an instantaneous step strain of magnitude
:math:`\gamma_0`, the relation states:

.. math::

   \frac{\sigma_{xy}(t)}{\gamma_0}
   = \frac{N_1(t)}{\gamma_0^2}
   = G(t)

where :math:`G(t)` is the linear relaxation modulus.  This equality holds
**independently** of the magnitude of :math:`\gamma_0` and is thus a powerful
diagnostic for non-affine effects.

**Violation for** :math:`\xi \neq 0`:

For the non-affine TNT model, the Gordon-Schowalter derivative breaks the
Lodge-Meissner identity.  After a step strain :math:`\gamma_0`:

.. math::

   \frac{\sigma_{xy}(t)}{\gamma_0} \neq \frac{N_1(t)}{\gamma_0^2}

Define the *Lodge-Meissner ratio*:

.. math::

   \mathcal{R}_{\mathrm{LM}}(t) \;\equiv\;
   \frac{\sigma_{xy}(t) / \gamma_0}{N_1(t) / \gamma_0^2}

For the affine limit (:math:`\xi = 0`) one has :math:`\mathcal{R}_{\mathrm{LM}} = 1`
at all times.  For :math:`\xi > 0`, with :math:`w = \sqrt{\xi(2-\xi)}`,

.. math::

   \mathcal{R}_{\mathrm{LM}} = \frac{w\gamma_0}{2}\cot\!\left(\frac{w\gamma_0}{2}\right)
   = 1 - \frac{\xi(2-\xi)\gamma_0^2}{12} + O(\gamma_0^4)

The ratio does not depend on time, and the departure is quadratic in the strain amplitude.

**Experimental protocol.**
Measure both shear stress :math:`\sigma_{xy}(t)` and first normal stress difference
:math:`N_1(t)` during step-strain relaxation at several amplitudes
:math:`\gamma_0`.  Plotting :math:`\mathcal{R}_{\mathrm{LM}}` against :math:`\gamma_0`
provides an independent route to estimating :math:`\xi` that does not require
steady-shear :math:`N_2` data.

Normal Stress Differences in LAOS
---------------------------------

Under large-amplitude oscillatory shear (LAOS) with imposed strain
:math:`\gamma(t) = \gamma_0 \sin(\omega t)`, the non-affine model makes distinctive
predictions for the normal stress differences.

**Oscillation frequencies.**
Because normal stresses are *even* functions of strain, both :math:`N_1(t)` and
:math:`N_2(t)` oscillate at frequency :math:`2\omega` (the second harmonic of the
imposed strain frequency):

.. math::

   N_1(t) &\approx N_{1,0} + N_{1,2}\cos(2\omega t - \delta_1) + \cdots

   N_2(t) &\approx N_{2,0} + N_{2,2}\cos(2\omega t - \delta_2) + \cdots

where the amplitudes :math:`N_{i,2}` and phases :math:`\delta_i` depend on
:math:`\gamma_0`, :math:`\omega`, :math:`G`, :math:`\tau_b`, and :math:`\xi`.

**Johnson-Segalman relation in LAOS.**
For shear started from rest, the ratio of the second to first normal stress difference obeys

.. math::

   \frac{N_2(t)}{N_1(t)} = -\frac{\xi}{2}

even in the nonlinear regime.  The sign of :math:`N_2` is opposite to :math:`N_1`
(i.e., :math:`N_2 < 0` when :math:`N_1 > 0` for :math:`\xi > 0`).

**Why LAOS is a robust route to** :math:`\xi`:

1. The ratio :math:`N_2/N_1` is **independent of strain amplitude**
   :math:`\gamma_0`, making it a robust observable.
2. :math:`N_2` can be measured via **cone-partitioned plate** rheometry or
   **flow birefringence**, both of which are compatible with oscillatory protocols.
3. The ratio does **not require knowledge** of :math:`G` or :math:`\tau_b`;
   it depends only on :math:`\xi`.  This makes it particularly useful when other
   parameters are uncertain or when the sample is available in limited quantities.

Effect of Slip on Fitted Parameters
-----------------------------------

Slip does not change the relaxation time: after cessation of flow, the stress decays with
:math:`\tau_b` for every :math:`\xi`. It lowers the stress that the flow generates. In the linear
regime the response is that of a base TNT model with modulus :math:`G(1-\xi)`.

**Consequence for parameter estimation.**
A non-affine fit (:math:`\xi > 0`) to low-rate data needs a larger :math:`G\tau_b` than an affine fit
to the same data:

.. math::

   (G\tau_b)^{(\xi > 0)} = \frac{(G\tau_b)^{(\xi = 0)}}{1-\xi}

Keep this in mind when comparing parameters from different model variants. It does not apply
to RheoJAX SAOS fits, which omit the slip (see `SAOS Response`_).

Failure Mode: Wall Slip
-----------------------

.. admonition:: Failure Mode

   **Mechanism:**
   At large :math:`\xi` values (approaching 1), the model predicts extreme non-affine
   motion where chains barely stretch in the flow --- this mimics apparent wall slip
   in the bulk constitutive response.

   **Signature:**
   Drastically reduced viscosity and normal stresses, with the :math:`N_2/N_1` ratio
   approaching :math:`-1/2`.

   **Physical origin:**
   When :math:`\xi \to 1`, the conformation tensor evolution is dominated by rotation
   (vorticity) rather than stretching --- chains **tumble** rather than extend.  The
   elastic contribution to stress vanishes in this limit.

   **Implication:**
   Very large fitted :math:`\xi` values suggest that the network--flow coupling has
   broken down.  The model may need supplementation with explicit wall slip boundary
   conditions (e.g., Navier slip at the wall) rather than relying on a bulk
   non-affinity parameter to capture the effect.

   **Diagnostic:**
   If the fitted :math:`\xi > 0.5`, verify with an independent :math:`N_2` measurement
   (e.g., cone-partitioned plate).  A large :math:`\xi` may indicate **true interfacial
   slip** at the sample--geometry boundary rather than bulk non-affine deformation.
   Additional diagnostics include velocimetry (particle tracking or NMR) to distinguish
   bulk and interfacial slip.

See Also
--------

**TNT Shared Reference:**

- :doc:`tnt_protocols` --- Full protocol equations and numerical methods
- :doc:`tnt_knowledge_extraction` --- Model identification and fitting guidance

**TNT Base Model:**

- :ref:`model-tnt-tanaka-edwards` --- Base model (affine limit, :math:`\xi=0`)

**Complementary Thinning Mechanisms:**

- :ref:`model-tnt-bell` --- Force-dependent breakage (alternative shear thinning via kinetics rather than kinematics)
- :ref:`model-tnt-fene-p` --- Finite extensibility (:math:`N_2` comparison: FENE-P alone gives :math:`N_2=0`)

**Normal Stress Comparisons:**

- :ref:`model-tnt-stretch-creation` --- Stretch-dependent creation (affects :math:`N_1` magnitude)
- :ref:`model-tnt-loop-bridge` --- Topology-dependent modulus (indirect effect on normal stresses)

**External Models with Non-Affine Effects:**

- :doc:`/models/giesekus/index` --- Giesekus model (anisotropic drag gives :math:`N_2 \neq 0` via different mechanism)

References
----------

.. [1] Gordon RJ, Schowalter WR (1972) Anisotropic fluid theory: a different approach to
   the dumbbell theory of dilute polymer solutions. *Trans. Soc. Rheol.* 16:79-97.
   https://doi.org/10.1122/1.549256

.. [2] Johnson MW, Segalman D (1977) A model for viscoelastic fluid behavior which allows
   non-affine deformation. *J. Non-Newtonian Fluid Mech.* 2:255-270.
   https://doi.org/10.1016/0377-0257(77)80003-7

.. [3] Phan-Thien N, Tanner RI (1977) A new constitutive equation derived from network
   theory. *J. Non-Newtonian Fluid Mech.* 2:353-365.
   https://doi.org/10.1016/0377-0257(77)80021-9

.. [4] Bird RB, Armstrong RC, Hassager O (1987) *Dynamics of Polymeric Liquids, Volume 1:
   Fluid Mechanics*, 2nd edition. Wiley-Interscience, New York.
   ISBN: 978-0471802457

.. [5] Larson RG (1999) *The Structure and Rheology of Complex Fluids*. Oxford University
   Press, New York.
   ISBN: 978-0195121971

.. [6] Fielding SM (2007) Complex dynamics of shear banded flows. *Soft Matter* 3:1262-1279.
   https://doi.org/10.1039/b707980j

.. [7] Olmsted PD (2008) Perspectives on shear banding in complex fluids. *Rheol. Acta*
   47:283-300. https://doi.org/10.1007/s00397-008-0260-9

.. [8] Adams JM, Olmsted PD (2009) Nonmonotonic models are not necessary to obtain shear
   banding phenomena in entangled polymer solutions. *Phys. Rev. Lett.* 102:067801.
   https://doi.org/10.1103/PhysRevLett.102.067801

.. [9] Dhont JKG, Briels WJ (2008) Gradient and vorticity banding. *Rheol. Acta* 47:257-281.
   https://doi.org/10.1007/s00397-007-0245-0

.. [10] Schweizer T, Schmidheiny W (2013) A cone-partitioned plate rheometer cell with
   three partitions (CPP3) to determine shear stress and both normal stress differences
   in single experiments. *J. Rheol.* 57(3):841-856.
   https://doi.org/10.1122/1.4798559

.. [11] Ewoldt RH, Hosoi AE, McKinley GH (2008) New measures for characterizing nonlinear
   viscoelasticity in large amplitude oscillatory shear. *J. Rheol.* 52:1427-1458.
   https://doi.org/10.1122/1.2970095

.. [12] Gurnon AK, Wagner NJ (2012) Large amplitude oscillatory shear (LAOS) measurements
   to obtain constitutive equation model parameters: Giesekus model of banding and
   nonbanding wormlike micelles. *J. Rheol.* 56:333-351. https://doi.org/10.1122/1.3684751

.. [13] Assadi, S., Lamont, S.C., Hansoge, N., Liu, Z., Crespo-Cuevas, V., Salmon, F. & Vernerey, F.J.
   (2025). "Nonaffine motion and network reorganization in entangled polymer networks."
   *Soft Matter*, 21, 2096--2113.
   DOI: `10.1039/d4sm01278j <https://doi.org/10.1039/d4sm01278j>`_
   :download:`PDF <../../../reference/assadi_2025_nonaffine_entangled.pdf>`
