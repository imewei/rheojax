.. _model-sgr-generic:

SGR GENERIC (Thermodynamically Consistent)
==========================================

Quick Reference
---------------

- **Use when:** Thermodynamic consistency required, entropy production analysis, nonequilibrium thermodynamics research
- **Parameters:** 4+ (:math:`x`, :math:`G_0`, :math:`\tau_0`, dissipation parameters)
- **Key equation:** GENERIC framework with Poisson bracket + friction matrix
- **Test modes:** Oscillation, relaxation, creep, startup, steady shear (flow curve), LAOS
- **Material examples:** Same as SGR Conventional, plus thermodynamic model validation

Notation Guide
--------------

.. list-table::
   :widths: 15 85
   :header-rows: 1

   * - Symbol
     - Meaning
   * - :math:`\mathbf{z}`
     - State variables (probability distribution :math:`P(E, l, t)`)
   * - :math:`E(\mathbf{z})`
     - Total energy functional (Hamiltonian)
   * - :math:`S(\mathbf{z})`
     - Entropy functional (Boltzmann form)
   * - :math:`F(\mathbf{z})`
     - Free energy :math:`F = E - xS`
   * - :math:`\mathbf{L}`
     - Poisson bracket matrix (antisymmetric, reversible dynamics)
   * - :math:`\mathbf{M}`
     - Friction matrix (symmetric positive semidefinite, dissipative dynamics)
   * - :math:`\dot{S}_{\text{prod}}`
     - Entropy production rate (non-negative by construction)
   * - :math:`P(E, l, t)`
     - Distribution of trap depth :math:`E` and local strain :math:`l`
   * - :math:`\rho(E)`
     - Trap density of states :math:`e^{-E}`
   * - :math:`x`
     - Effective noise temperature (control parameter)
   * - :math:`Z`
     - Partition function

Overview
--------

The SGR GENERIC model extends the conventional Soft Glassy Rheology framework to satisfy
the GENERIC (General Equation for Nonequilibrium Reversible-Irreversible Coupling)
structure—a mathematically rigorous framework for nonequilibrium thermodynamics [1]_.

The GENERIC formulation, developed by Grmela and Öttinger [2]_, guarantees:

1. **First law**: Total energy conservation
2. **Second law**: Non-negative entropy production
3. **Onsager symmetry**: Dissipative couplings satisfy reciprocal relations
4. **Clear separation**: Reversible (Hamiltonian) and irreversible (dissipative) dynamics

This implementation follows Fuereder and Ilg's thermodynamically consistent reformulation
of the SGR model [1]_, enabling entropy production calculations and thermodynamic validation.

.. note:: **Implementation: Reduced 2D State Model**

   The full Fuereder & Ilg (2013) theory is formulated at the distribution level,
   evolving :math:`P(E, l, t)` over all trap depths and local strains. This implementation
   uses a **reduced 2D state representation** :math:`\mathbf{z} = [\sigma, \lambda]`
   (macroscopic stress and a structural parameter) with a binary mixing entropy, which
   captures the essential thermodynamic structure (energy conservation, non-negative entropy
   production, Onsager symmetry) while remaining computationally tractable. The rheological
   predictions (SAOS, relaxation, creep, flow curves) use the same SGR kernel functions as
   the conventional model. The GENERIC operators (Poisson bracket :math:`L`, friction matrix
   :math:`M`) act on the reduced state space rather than the full distribution.

Physical Foundations
--------------------

The GENERIC framework extends the SGR mesoscopic trap model with rigorous
nonequilibrium thermodynamic structure. All physical foundations from the
conventional SGR model apply (see :doc:`sgr_conventional`), with the addition
of thermodynamically consistent separation of reversible and irreversible
dynamics.

**Key additions beyond conventional SGR:**

1. **Energy-Entropy Split**: Dynamics are decomposed into Hamiltonian (energy-conserving)
   and dissipative (entropy-producing) contributions
2. **Degeneracy Conditions**: Mathematical constraints that enforce the first and
   second laws of thermodynamics
3. **Fluctuation-Dissipation**: Automatic consistency with equilibrium statistical
   mechanics when :math:`x = k_B T`

The physical interpretation of traps, yielding, and effective temperature remains
identical to conventional SGR. The GENERIC formulation adds mathematical rigor
and enables calculation of thermodynamic quantities (entropy production, free energy).

Theoretical Foundation
----------------------

GENERIC Structure
~~~~~~~~~~~~~~~~~

The GENERIC framework describes the time evolution of state variables :math:`\mathbf{z}` as:

.. math::

   \frac{d\mathbf{z}}{dt} = \mathbf{L}(\mathbf{z}) \cdot \frac{\partial E}{\partial \mathbf{z}}
                         + \mathbf{M}(\mathbf{z}) \cdot \frac{\partial S}{\partial \mathbf{z}}

where:
   - :math:`E(\mathbf{z})` is the total energy (Hamiltonian)
   - :math:`S(\mathbf{z})` is the entropy
   - :math:`\mathbf{L}` is the **Poisson bracket matrix** (antisymmetric, reversible dynamics)
   - :math:`\mathbf{M}` is the **friction matrix** (symmetric positive semidefinite, dissipative dynamics)

The two generators must satisfy **degeneracy conditions**:

.. math::

   \mathbf{L} \cdot \frac{\partial S}{\partial \mathbf{z}} = 0 \quad \text{(entropy unchanged by reversible dynamics)}

   \mathbf{M} \cdot \frac{\partial E}{\partial \mathbf{z}} = 0 \quad \text{(energy unchanged by dissipation)}

These conditions ensure thermodynamic consistency: reversible processes conserve entropy,
while irreversible processes conserve energy.

Poisson Bracket Structure
~~~~~~~~~~~~~~~~~~~~~~~~~

The reversible (Hamiltonian) part of the dynamics is encoded in the **Poisson bracket**
:math:`\{A, B\}` for any two functionals :math:`A[P]` and :math:`B[P]`:

.. math::

   \{A, B\} = \int dE \, dl \, P(E, l) \left[
       \frac{\delta A}{\delta P} \mathbf{L} \frac{\delta B}{\delta P}
   \right]

For the SGR model, the Poisson bracket captures the advection of elements by
macroscopic flow:

.. math::

   \{A, B\}_{\text{advection}} = \dot{\gamma} \int dE \, dl \, P \left[
       \frac{\partial}{\partial l}\frac{\delta A}{\delta P} \cdot \frac{\delta B}{\delta \dot{\gamma}}
       - \frac{\partial}{\partial l}\frac{\delta B}{\delta P} \cdot \frac{\delta A}{\delta \dot{\gamma}}
   \right]

**Properties of the Poisson Bracket**

The Poisson bracket must satisfy:

1. **Antisymmetry**: :math:`\{A, B\} = -\{B, A\}`

2. **Bilinearity**: Linear in both arguments

3. **Jacobi identity**: :math:`\{A, \{B, C\}\} + \{B, \{C, A\}\} + \{C, \{A, B\}\} = 0`

4. **Leibniz rule**: :math:`\{AB, C\} = A\{B, C\} + B\{A, C\}`

The SGR advection bracket can be verified to satisfy all these conditions.

**Derivation from Continuity**

The Poisson structure arises from the continuity equation for :math:`P(E, l, t)`:

.. math::

   \frac{\partial P}{\partial t} + \frac{\partial}{\partial l}(P \dot{l}) = \text{(yielding terms)}

Under affine deformation, :math:`\dot{l} = \dot{\gamma}`, giving the advection flux.
The reversible part corresponds to this flux without yielding, which is conservative
(preserves :math:`\int P \, dE \, dl = 1`).

Onsager-Casimir Symmetry
~~~~~~~~~~~~~~~~~~~~~~~~

The dissipative part of the dynamics, encoded in the friction matrix :math:`\mathbf{M}`,
must satisfy **Onsager-Casimir reciprocal relations**:

.. math::

   M_{ij} = \epsilon_i \epsilon_j M_{ji}

where :math:`\epsilon_i = \pm 1` is the time-reversal parity of variable :math:`z_i`.

**Time-Reversal Parities in SGR**

For the SGR distribution :math:`P(E, l, t)`:

- **Trap depth** :math:`E`: Even under time reversal (:math:`\epsilon_E = +1`)
- **Local strain** :math:`l`: Even (:math:`\epsilon_l = +1`, since :math:`l` is a displacement)
- **Strain rate** :math:`\dot{\gamma}`: Odd (:math:`\epsilon_{\dot{\gamma}} = -1`)

The yielding rate :math:`\Gamma(E, l) = \exp(-E + l^2/2)` is time-reversal symmetric
(depends on :math:`l^2`), ensuring:

.. math::

   M[P](E, l; E', l') = M[P](E', l'; E, l)

This **Onsager symmetry** (all parities equal) follows from the detailed balance
structure of the yielding process with respect to :math:`\rho(E)`.

**Casimir Invariants**

Quantities :math:`C[P]` satisfying :math:`\{C, H\} = 0` for all Hamiltonians :math:`H`
are Casimir invariants. For the SGR advection bracket:

- Total probability :math:`\int P \, dE \, dl = 1` is a Casimir (particle number conservation)
- The trap distribution :math:`\rho(E)` is invariant under reversible dynamics

Detailed Balance and Fluctuation-Dissipation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The friction matrix :math:`\mathbf{M}` satisfies a **detailed balance** condition
ensuring approach to equilibrium:

.. math::

   M[P](E, l; E', l') \, P_{\text{eq}}(E', l') = M[P](E', l'; E, l) \, P_{\text{eq}}(E, l)

For the SGR yielding kernel:

.. math::

   M[P](E, l; E', l') = \Gamma(E, l) P(E, l) \, \rho(E') \, \delta(l')

The detailed balance is satisfied because the yielding rate :math:`\Gamma(E, l)` together
with rebirth into :math:`\rho(E)` respects the equilibrium distribution structure.

**Fluctuation-Dissipation Theorem**

Near equilibrium, the GENERIC structure implies a fluctuation-dissipation relation:

.. math::

   \langle \delta z_i(t) \delta z_j(0) \rangle_{\text{eq}} = x \, M_{ij} \, e^{-|t|/\tau_{ij}}

where :math:`\delta z_i = z_i - \langle z_i \rangle_{\text{eq}}` are fluctuations and
:math:`\tau_{ij}` is the relaxation time for the :math:`(i, j)` correlation.

This connects the microscopic yielding dynamics to macroscopic response functions,
providing a thermodynamic foundation for the noise temperature :math:`x`.

State Variables for SGR
~~~~~~~~~~~~~~~~~~~~~~~

For the SGR model, the state variable is the probability distribution :math:`P(E, l, t)`
of finding mesoscopic elements with trap depth :math:`E` and local strain :math:`l`.

The macroscopic observables are moments of this distribution:

- **Stress**: :math:`\sigma = k \int dE \, dl \, l \, P(E, l, t)`
- **Energy**: :math:`U = \frac{1}{2}k \int dE \, dl \, l^2 \, P(E, l, t)`

Energy Functional
~~~~~~~~~~~~~~~~~

The internal energy of the SGR system is:

.. math::

   E[P] = \int_0^\infty dE \int_{-\infty}^{\infty} dl \, P(E, l) \left[ E + \frac{1}{2}kl^2 \right]

The first term represents trap potential energy, and the second is elastic strain energy.

Entropy Functional
~~~~~~~~~~~~~~~~~~

The entropy is given by the Boltzmann form:

.. math::

   S[P] = -\int_0^\infty dE \int_{-\infty}^{\infty} dl \, P(E, l) \ln\frac{P(E, l)}{\rho(E)}

where :math:`\rho(E) = e^{-E}` is the trap density of states.

The equilibrium distribution maximizing :math:`S` at fixed :math:`E` is:

.. math::

   P_{\text{eq}}(E, l) = \frac{1}{Z} \rho(E) \exp\left(\frac{E - \frac{1}{2}kl^2}{x}\right) \delta(l)

where :math:`Z` is the partition function.

Free Energy
~~~~~~~~~~~

The nonequilibrium free energy is:

.. math::

   F[P] = E[P] - x \, S[P] = x \int dE \, dl \, P \ln\frac{P}{\rho} + \frac{1}{2}k \int dE \, dl \, l^2 P

This Helmholtz-like free energy uses the effective noise temperature :math:`x` instead of
thermal temperature.

Entropic Stress Contribution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In the GENERIC framework, configurational entropy contributes an additional stress term
beyond the mechanical (elastic) stress. From Fuereder & Ilg (2013), the configurational
stress arises from the entropy functional:

.. math::

   \sigma^{(\text{conf})} = x \frac{\partial S}{\partial \gamma}
   = -x \int dE\,dl\, P \frac{\partial}{\partial \gamma} \ln\frac{P}{\rho}

This entropic stress vanishes in equilibrium (:math:`P = P_{\text{eq}}`), but contributes
during nonequilibrium flow when the distribution deviates from the Boltzmann form.

The total stress is thus:

.. math::

   \sigma_{\text{total}} = \sigma^{(\text{mech})} + \sigma^{(\text{conf})}
   = k \int dE\,dl\, l\, P(E,l) - x \int dE\,dl\, P \frac{\partial}{\partial \gamma} \ln\frac{P}{\rho}

The first term is the familiar elastic stress (local strain weighted by spring constant),
while the second represents the thermodynamic driving force from configurational disorder.

Poisson Bracket (Reversible Dynamics)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The Poisson bracket for SGR describes convective transport under affine deformation:

.. math::

   \{A, B\} = \int dE \, dl \, P(E, l) \left[
       \frac{\delta A}{\delta P} \frac{\partial}{\partial l}\frac{\delta B}{\delta P}
     - \frac{\delta B}{\delta P} \frac{\partial}{\partial l}\frac{\delta A}{\delta P}
   \right] \dot{\gamma}

This generates the affine strain rate contribution :math:`\dot{l} = \dot{\gamma}` for all elements.

**Key properties**:
   - Antisymmetry: :math:`\{A, B\} = -\{B, A\}`
   - Jacobi identity satisfied
   - Energy conserved: :math:`\{S, E\} = 0`
   - Generates Hamiltonian (time-reversible) dynamics

Friction Matrix (Irreversible Dynamics)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The friction matrix describes activated hopping (yielding) processes:

.. math::

   \mathbf{M} \cdot \frac{\delta S}{\delta P} = \int dE' \, M(E, E', l) \left[
       \frac{\delta S}{\delta P(E', 0)} - \frac{\delta S}{\delta P(E, l)}
   \right]

where the transition kernel :math:`M(E, E', l)` satisfies:

.. math::

   M(E, E', l) = \rho(E') \Gamma_0 \exp\left(-\frac{E - \frac{1}{2}kl^2}{x}\right) P(E, l)

This describes elements yielding from state :math:`(E, l)` to a new trap with depth :math:`E'`
drawn from :math:`\rho(E')`, resetting their strain to zero.

**Key properties**:
   - Symmetric positive semidefinite: :math:`\mathbf{M} \geq 0`
   - Satisfies detailed balance with :math:`\rho(E)`
   - Generates entropy production
   - Energy conserved: :math:`\mathbf{M} \cdot \delta E / \delta P = 0`

Entropy Production
~~~~~~~~~~~~~~~~~~

The entropy production rate is always non-negative:

.. math::

   \dot{S}_{\text{prod}} = \frac{\delta S}{\delta P}^\top \cdot \mathbf{M} \cdot \frac{\delta S}{\delta P} \geq 0

This is guaranteed by the positive semidefiniteness of :math:`\mathbf{M}`.

Explicitly:

.. math::

   \dot{S}_{\text{prod}} = \int dE \, dl \, \Gamma(E, l) P(E, l) \left[
       \frac{E - \frac{1}{2}kl^2}{x} + \ln\frac{P(E, l)}{P_{\text{eq}}(E)}
   \right]

At equilibrium, :math:`P = P_{\text{eq}}` and :math:`\dot{S}_{\text{prod}} = 0`.

Entropy Production Decomposition
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Following Fuereder & Ilg (2013), the total entropy change can be decomposed into
distinct physical contributions:

.. math::

   \dot{S}_{\text{tot}} = \dot{S}_{\text{res}} + \dot{S}_{\text{trans}} + \dot{S}_{\text{yield}}

where:

- :math:`\dot{S}_{\text{res}}`: Entropy change in the thermal reservoir (heat bath at temperature :math:`\theta`)
- :math:`\dot{S}_{\text{trans}}`: Entropy transfer between the configurational subsystem (at temperature :math:`\chi = x`) and the thermal reservoir
- :math:`\dot{S}_{\text{yield}}`: Entropy production from irreversible yielding transitions

The reservoir contribution captures heat exchange:

.. math::

   \dot{S}_{\text{res}} = -\frac{\dot{Q}}{\theta}

where :math:`\dot{Q}` is the heat flow from reservoir to configurational degrees of freedom.

The transfer contribution arises from the temperature difference:

.. math::

   \dot{S}_{\text{trans}} = A\left(\frac{1}{\theta} - \frac{1}{\chi}\right)(\theta - \chi)
   = \frac{A(\theta - \chi)^2}{\theta \chi} \geq 0

where :math:`A` is the heat transfer coefficient. This term is always non-negative,
representing the irreversible equilibration between thermal and configurational
subsystems.

The yielding contribution is the dominant term during flow:

.. math::

   \dot{S}_{\text{yield}} = \int dE\,dl\, \Gamma(E,l) P(E,l) \left[
       \frac{E - \frac{1}{2}kl^2}{\chi} + \ln\frac{P(E,l)}{P_{\text{eq}}(E)}
   \right] \geq 0

This decomposition illuminates the thermodynamic origin of dissipation in SGR:
yielding events release elastic strain energy, which is partially converted to
configurational entropy and partially transferred to the thermal reservoir.

Effective Temperature Dynamics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The configurational temperature :math:`\chi` (identified with the noise temperature :math:`x`)
is not a fixed parameter but can evolve according to an energy balance. From
Fuereder & Ilg (2013) and Sollich & Cates (2012):

.. math::

   C_V^{\text{eff}} \dot{\chi} = W + A(\theta - \chi)

where:

- :math:`C_V^{\text{eff}}`: Effective heat capacity of configurational degrees of freedom
- :math:`W = \sigma \dot{\gamma}`: Rate of mechanical work on the configurational subsystem
- :math:`A`: Heat transfer coefficient between configurational and thermal subsystems
- :math:`\theta`: Thermal (bath) temperature

**Physical interpretation**:

1. **Mechanical injection** (:math:`W > 0`): Shear injects energy, raising :math:`\chi` ("shear rejuvenation")
2. **Thermal relaxation** (:math:`A(\theta - \chi)`): Heat exchange drives :math:`\chi \to \theta` ("physical aging")

In steady shear, :math:`\dot{\chi} = 0` implies:

.. math::

   \chi_{\text{ss}} = \theta + \frac{W}{A} = \theta + \frac{\sigma \dot{\gamma}}{A}

Higher shear rates maintain higher effective temperatures, explaining why sheared
glasses are "younger" (more fluid-like) than quiescent aged samples.

For quiescent aging (:math:`\dot{\gamma} = 0`), the equation predicts exponential relaxation:

.. math::

   \chi(t) = \theta + (\chi_0 - \theta) e^{-t/\tau_{\text{age}}}

where :math:`\tau_{\text{age}} = C_V^{\text{eff}}/A` is the aging timescale. This provides
the thermodynamic foundation for the aging dynamics described in :doc:`sgr_conventional`.

Thermodynamic Consistency Verification
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The GENERIC framework provides built-in thermodynamic consistency, but numerical
implementations can violate these guarantees. This section describes verification
procedures for detecting and preventing such violations.

**Numerical Verification Checklist**

.. list-table:: GENERIC Consistency Checks
   :widths: 30 40 30
   :header-rows: 1

   * - Property
     - Test
     - Tolerance
   * - Antisymmetry of :math:`\mathbf{L}`
     - :math:`\|L_{ij} + L_{ji}\| < \epsilon`
     - :math:`\epsilon \sim 10^{-12}`
   * - Positive semidefiniteness of :math:`\mathbf{M}`
     - All eigenvalues :math:`\geq -\epsilon`
     - :math:`\epsilon \sim 10^{-10}`
   * - Energy degeneracy
     - :math:`\|\mathbf{M} \cdot \partial E/\partial \mathbf{z}\| < \epsilon`
     - :math:`\epsilon \sim 10^{-10}`
   * - Entropy degeneracy
     - :math:`\|\mathbf{L} \cdot \partial S/\partial \mathbf{z}\| < \epsilon`
     - :math:`\epsilon \sim 10^{-10}`
   * - Probability conservation
     - :math:`|\int P \, dE\,dl - 1| < \epsilon`
     - :math:`\epsilon \sim 10^{-12}`
   * - Non-negative entropy production
     - :math:`\dot{S}_{\text{prod}} \geq -\epsilon`
     - :math:`\epsilon \sim 10^{-10}`

**Pathological Case Detection**

Certain parameter combinations or flow conditions can lead to thermodynamic
inconsistencies even in formally correct implementations:

1. **Negative effective temperature** (:math:`x < 0`):

   - Physically meaningless; indicates fitting error or data issues
   - Detection: Check :math:`x \geq 0.5` before any calculation
   - Resolution: Constrain :math:`x \geq 0.5` in optimization (code default lower bound)

2. **Entropy decrease during equilibration**:

   - Indicates numerical error in :math:`\mathbf{M}` computation
   - Detection: Monitor :math:`\dot{S}_{\text{prod}}` sign in quiescent simulations
   - Resolution: Reduce time step, check discretization of yielding kernel

3. **Energy non-conservation in reversible limit**:

   - Occurs if :math:`\mathbf{L}` is not truly antisymmetric numerically
   - Detection: Run with :math:`\mathbf{M} = 0`, check :math:`\dot{E} = 0`
   - Resolution: Symmetrize via :math:`L_{ij} \leftarrow (L_{ij} - L_{ji})/2`

4. **Divergent stress at finite strain**:

   - Can occur for :math:`x \to 0` (zero-temperature limit)
   - Detection: Monitor stress magnitude vs strain
   - Resolution: Regularize with :math:`x \geq x_{\text{reg}} \sim 0.01`

**Parameter Bounds for Consistency**

The following bounds ensure well-posed GENERIC dynamics:

.. list-table:: Parameter Constraints
   :widths: 20 30 50
   :header-rows: 1

   * - Parameter
     - Constraint
     - Physical Rationale
   * - :math:`x` (noise temp)
     - :math:`0.5 \leq x \leq 3`
     - Positive temperature; :math:`x > 3` gives unphysical rapid relaxation
   * - :math:`G_0` (modulus)
     - :math:`G_0 > 0`
     - Elastic energy must be positive
   * - :math:`\tau_0` (attempt time)
     - :math:`\tau_0 > 0`
     - Microscopic timescale must be positive
   * - :math:`k` (spring constant)
     - :math:`k > 0`
     - Equivalent to :math:`G_0` for normalized model
   * - Trap distribution
     - :math:`\int \rho(E) \, dE = 1`
     - Proper normalization

**Thermodynamic Consistency Verification**

.. code-block:: python

   from rheojax.models import SGRGeneric

   model = SGRGeneric()
   model.parameters.set_value('x', 1.3)
   model.parameters.set_value('G0', 100.0)
   model.parameters.set_value('tau0', 0.01)

   # Verify thermodynamic consistency at a given state [sigma, lambda]
   import numpy as np
   state = np.array([0.0, 1.0])  # [stress, structural parameter]
   consistency_report = model.verify_thermodynamic_consistency(state)
   print(consistency_report)

.. note:: **Numerical Precision Considerations**

   The GENERIC consistency checks require double precision (:math:`\sim 10^{-15}` machine epsilon).
   Single precision implementations will routinely fail these checks due to floating-point
   accumulation errors. RheoJAX uses JAX's float64 mode by default, ensuring adequate
   precision for thermodynamic verification.

Governing Equations
-------------------

The GENERIC time evolution equation for the state variable :math:`\mathbf{z}` is:

.. math::

   \frac{d\mathbf{z}}{dt} = \mathbf{L}(\mathbf{z}) \cdot \frac{\partial E}{\partial \mathbf{z}}
                         + \mathbf{M}(\mathbf{z}) \cdot \frac{\partial S}{\partial \mathbf{z}}

This structure guarantees:

- **First law**: :math:`\dot{E} = \mathbf{L} \cdot \partial E/\partial \mathbf{z} \cdot \partial E/\partial \mathbf{z} + \mathbf{M} \cdot \partial E/\partial \mathbf{z} \cdot \partial S/\partial \mathbf{z} = 0`
  (by degeneracy condition :math:`\mathbf{M} \cdot \partial E/\partial \mathbf{z} = 0`)

- **Second law**: :math:`\dot{S} = \mathbf{M} \cdot \partial S/\partial \mathbf{z} \cdot \partial S/\partial \mathbf{z} \geq 0`
  (by positive semidefiniteness of :math:`\mathbf{M}`)

For the SGR system, :math:`\mathbf{z} = P(E, l, t)` is the distribution function, and the
energy and entropy functionals are given in the theoretical foundation section.

Constitutive Equations
----------------------

The GENERIC formulation reproduces all the linear and nonlinear constitutive equations
of conventional SGR (see :doc:`sgr_conventional`), with the additional guarantee of
thermodynamic consistency.

Linear Response (Oscillatory)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Equilibrium-theory form (shared with conventional SGR; see the equilibrium
integral and its low-frequency asymptote in :doc:`sgr_conventional`):

.. math::

   G^*(\omega) = G_0\int_{\tau_0}^\infty p(\tau)\,\frac{i\omega\tau}{1+i\omega\tau}\,d\tau,
   \qquad p(\tau) = (x-1)\,\tau_0^{x-1}\tau^{-x},

which for :math:`1<x<2` has the positive-storage, positive-loss low-frequency
asymptote :math:`G_0\Gamma(x)\Gamma(2-x)(i\omega\tau_0)^{x-1}`.

This is the theory. The shipped ``SGRGeneric`` ``oscillation`` prediction uses the same
kernel as ``SGRConventional`` (``rheojax.utils.sgr_kernels.Gp``), which reproduces
this :math:`\omega^{x-1}` form as :math:`\omega\to0` for :math:`1<x<2` and, for
:math:`x>2`, has loss :math:`\propto\omega` and storage
:math:`\propto\omega^{\min(x-1,\,2)}`, with logarithmic corrections at :math:`x=2` and :math:`x=3`.
In theory the GENERIC formulation allows verification that the response satisfies:
   - Kramers-Kronig relations (causality)
   - Fluctuation-dissipation theorem
   - Non-negative dissipation at all frequencies

Nonequilibrium Steady States
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Under constant shear rate :math:`\dot{\gamma}`, the system reaches a nonequilibrium steady
state (NESS) with constant entropy production:

.. math::

   \dot{S}_{\text{prod}}^{\text{NESS}} = \frac{\sigma \dot{\gamma}}{x}

where :math:`\sigma` is the steady-state stress. This connects mechanical dissipation
(:math:`\sigma \dot{\gamma}`) to thermodynamic entropy production.

----

Rheological Analysis Equations
------------------------------

The GENERIC formulation validates the following constitutive laws for analyzing
rheometer data. The control parameter is the noise temperature :math:`x`
(:math:`x=1` is the glass transition).

Measurement Protocols
~~~~~~~~~~~~~~~~~~~~~

**Steady Rotation (Flow Curve)**:

.. math::
   \dot{\gamma}(t) = \dot{\gamma} = \text{constant}

**Stress Relaxation (Step Strain)**:

.. math::
   \gamma(t) = \gamma_0 H(t) \quad (\text{small step strain } \gamma_0)

**Creep (Step Stress)**:

.. math::
   \sigma(t) = \sigma_0 H(t)

**Oscillatory Shear (SAOS)**:

.. math::
   \gamma(t) = \gamma_0 e^{i\omega t}

Flow Curve (Rotation)
~~~~~~~~~~~~~~~~~~~~~

**Fluid Regime** (:math:`1 < x < 2`):

.. math::
   \sigma = B \cdot \dot{\gamma}^{x-1}

Power-law shear thinning behavior.

**Glass Regime** (:math:`x < 1`):

.. math::
   \sigma = \sigma_y + A \cdot \dot{\gamma}^{1-x}

Herschel-Bulkley yield stress fluid behavior.

Stress Relaxation
~~~~~~~~~~~~~~~~~

**Fluid Regime** (:math:`1 < x < 2`):

.. math::
   G(t) \sim t^{-(x-1)}

Power-law decay with exponent :math:`x-1`.

**Glass Regime** (:math:`x < 1`):

.. math::
   G(t) \approx G_{\text{plateau}}

Effectively permanent elasticity due to ergodicity breaking.

Creep Compliance
~~~~~~~~~~~~~~~~

**Fluid Regime** (:math:`1 < x < 2`):

.. math::
   J(t) \sim t^{x-1}

Power-law growth with exponent :math:`x-1`.

**Glass Regime** (:math:`x < 1`, :math:`\sigma < \sigma_y`):

.. math::
   J(t) \to \text{constant}

Solid-like response below yield stress.

Oscillatory Shear (SAOS)
~~~~~~~~~~~~~~~~~~~~~~~~

**Fluid Regime** (:math:`1 < x < 2`, equilibrium theory; the shipped kernel reproduces the exponent as :math:`\omega\to0`):

.. math::
   G'(\omega) &\propto \omega^{x-1} \\
   G''(\omega) &\propto \omega^{x-1} \\
   \delta &= (x-1)\frac{\pi}{2}

Constant loss angle (phase angle) across frequency in the low-frequency
limit, for :math:`1<x<2` only.

**Glass Regime** (:math:`x < 1`):

.. math::
   G'(\omega) &\approx \text{constant} \\
   G''(\omega) &\ll G'(\omega)

Solid-like dominance with weak dissipation.

Scaling Summary Table
~~~~~~~~~~~~~~~~~~~~~

.. list-table:: SGR GENERIC Scaling Predictions
   :header-rows: 1
   :widths: 20 20 60

   * - Measurement
     - Regime
     - Scaling Prediction
   * - **Flow Curve**
     - Fluid (:math:`1 < x < 2`)
     - :math:`\sigma \sim \dot{\gamma}^{x-1}`
   * -
     - Fluid (:math:`x \ge 2`)
     - Newtonian plateau: :math:`\sigma \sim \dot{\gamma}` (stress exponent :math:`\min(x-1, 1)`)
   * -
     - Glass (:math:`x < 1`)
     - :math:`\sigma = \sigma_y + A\dot{\gamma}^{1-x}`
   * - **Relaxation**
     - Fluid (:math:`1 < x < 2`)
     - :math:`G(t) \sim t^{-(x-1)}`
   * -
     - Glass (:math:`x < 1`)
     - :math:`G(t) \approx G_{\text{plateau}}`
   * - **Creep**
     - Fluid (:math:`x > 1`)
     - :math:`J(t) \sim t^{x-1}` for :math:`1<x<2`; :math:`J(t) \sim t` for :math:`x>2` (:math:`t/\ln t` at :math:`x=2`)
   * -
     - Glass (:math:`\sigma < \sigma_y`)
     - :math:`J(t) \to \text{const}`
   * - **Oscillation**
     - Fluid (:math:`1 < x < 2`)
     - Theory: :math:`G', G'' \sim \omega^{x-1}`, :math:`\tan\delta = \tan((x-1)\pi/2)`; the shipped kernel reproduces the exponent as :math:`\omega\to0`

----

LAOS Extensions
---------------

To capture Large Amplitude Oscillatory Shear (LAOS) nonlinearities, the standard
yielding rate :math:`\Gamma` is modified with strain-dependent extensions.

Extended Master Equation
~~~~~~~~~~~~~~~~~~~~~~~~

.. math::
   \frac{\partial P}{\partial t} + \dot{\gamma}\frac{\partial P}{\partial \ell}
   = -\Gamma_{\text{LAOS}}(E,\ell) P + Y(t)\rho(E)\delta(\ell)

The LAOS yield rate includes a strain-enhancement factor :math:`h(\ell)`:

.. math::
   \Gamma_{\text{LAOS}}(E, \ell) = \Gamma_0 \, h(\ell) \, \exp\left[ -\frac{E - \frac{1}{2}k\ell^2}{x} \right]

Model A: Strain-Activated Hopping
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Enhances yielding at large absolute strains. Useful for fitting **stress overshoots**
in startup flow:

.. math::
   h(\ell) = 1 + \left( \frac{|\ell|}{\gamma_c} \right)^\nu

Parameters:
   - :math:`\gamma_c`: Critical strain (typically 0.1–1.0)
   - :math:`\nu`: Power-law exponent (typically 1 or 2)

Model B: Mechanical Fluidization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The noise temperature :math:`x` becomes a dynamic variable driven by power input:

.. math::
   x(t) = x_{\text{thermal}} + \mu \left| \sigma(t) \dot{\gamma}(t) \right|

Parameters:
   - :math:`\mu`: Fluidization susceptibility

This captures **shear banding** and **viscosity bifurcations**.

LAOS Observables
~~~~~~~~~~~~~~~~

**Fourier-Chebyshev Coefficients**:

.. math::
   e_3 \approx \frac{G'_3}{G'_1} \quad \text{(elastic nonlinearity)}

.. math::
   v_3 \approx \frac{G''_3}{G''_1} \quad \text{(viscous nonlinearity)}

**Lissajous-Bowditch Figures**:
   - Elastic projection (:math:`\sigma` vs :math:`\gamma`): Ellipse :math:`\to` Parallelogram
   - Viscous projection (:math:`\sigma` vs :math:`\dot{\gamma}`): Ellipse :math:`\to` Sigmoidal

.. note::
   For LAOS simulations with strain-dependent extensions, **use the PDE solver**
   (Population Balance) rather than analytic solutions, which no longer exist in
   closed form.

Parameters
----------

.. list-table:: Parameters
   :header-rows: 1
   :widths: 15 12 12 18 43

   * - Name
     - Symbol
     - Units
     - Bounds
     - Notes
   * - ``x``
     - :math:`x`
     - —
     - :math:`0.5 \leq x \leq 3`
     - Effective noise temperature
   * - ``G0``
     - :math:`G_0`
     - Pa
     - :math:`G_0 > 0`
     - Elastic modulus scale
   * - ``tau0``
     - :math:`\tau_0`
     - s
     - :math:`\tau_0 > 0`
     - Attempt time (inverse of :math:`\Gamma_0`)

What You Can Learn
------------------

The GENERIC formulation of SGR extends all insights from the conventional model with rigorous thermodynamic validation capabilities. The same parameters (:math:`x`, :math:`G_0`, :math:`\tau_0`) appear, but with additional thermodynamic interpretation.

Parameter Interpretation
~~~~~~~~~~~~~~~~~~~~~~~~

**:math:`x` (Effective Noise Temperature)**:
   In the GENERIC framework, :math:`x` is the configurational temperature that couples energy and entropy evolution.

   *For graduate students*: :math:`x` appears in the free energy :math:`F = E - xS` as the Lagrange multiplier enforcing the constraint that reversible dynamics (Poisson bracket) conserve entropy while irreversible dynamics (friction matrix) conserve energy. The degeneracy conditions :math:`L \cdot \partial S/\partial z = 0` and :math:`M \cdot \partial E/\partial z = 0` ensure thermodynamic consistency. The glass transition at :math:`x = 1` is where the entropy functional :math:`S[P]` becomes unbounded, making equilibrium impossible.

   *For practitioners*: Same interpretation as conventional SGR (:math:`x < 1` is glass, :math:`1 < x < 2` is power-law fluid, :math:`x \geq 2` is Newtonian), but GENERIC provides additional validation: you can check that entropy production :math:`\dot{S}_{\text{prod}} \geq 0` for all deformation histories. If this fails, your fitted parameters are thermodynamically inconsistent.

**:math:`G_0` (Plateau Modulus)**:
   The elastic modulus scale, appearing in the energy functional :math:`E[P]`.

   *For graduate students*: :math:`G_0` sets the elastic strain energy contribution :math:`\frac{1}{2}k\int l^2 P(E,l)\,dE\,dl` to the total energy. In GENERIC, the Poisson bracket generates affine deformation (:math:`\partial_t l = \dot{\gamma}`), which is purely reversible (energy-conserving). The friction matrix generates yielding (:math:`l \to 0`), which is dissipative (entropy-producing).

   *For practitioners*: Same as conventional SGR. GENERIC adds the guarantee that the predicted :math:`G_0` is consistent with thermodynamic stability (positive definite friction matrix :math:`M \geq 0`).

:math:`\tau_0` **(Attempt Time)**:
   The microscopic timescale for dissipative transitions.

   *For graduate students*: In GENERIC, :math:`1/\tau_0 = \Gamma_0` appears in the friction matrix :math:`M` as the rate coefficient for yield transitions. The detailed balance condition ensures that :math:`M` satisfies Onsager reciprocity, connecting forward and reverse transition rates via the equilibrium distribution :math:`\rho(E)`.

   *For practitioners*: Same as conventional SGR. GENERIC provides validation that :math:`\tau_0` is consistent with equilibrium fluctuation-dissipation (FDT) relations if :math:`x` equals thermal temperature.

Material Classification
~~~~~~~~~~~~~~~~~~~~~~~

.. list-table:: Material Classification from SGR GENERIC Parameters
   :header-rows: 1
   :widths: 20 20 30 30

   * - x Range
     - Thermodynamic State
     - Typical Materials
     - GENERIC Diagnostics
   * - **:math:`x < 0.5`**
     - Deep non-equilibrium glass
     - Highly aged colloidal gels, arrested emulsions, structural glasses
     - Large :math:`\dot{S}_{\text{prod}}` during flow, multiple :math:`F[P]` minima, no normalizable :math:`P_{eq}(E)`
   * - **:math:`0.5 < x < 1`**
     - Marginal non-equilibrium glass
     - Fresh colloidal suspensions, carbopol gels, foams
     - Moderate :math:`\dot{S}_{\text{prod}}`, metastable :math:`F[P]`, equilibrium exists but unreachable
   * - **:math:`1 < x < 1.5`**
     - Near-equilibrium fluid
     - Dilute emulsions, soft foams, near-critical suspensions
     - Low :math:`\dot{S}_{\text{prod}}`, single :math:`F[P]` minimum, FDT approximately satisfied
   * - **:math:`1.5 < x < 2`**
     - Equilibrium fluid
     - Surfactant solutions, polymer-colloid mixtures
     - :math:`\dot{S}_{\text{prod}} \to 0` as :math:`\dot{\gamma} \to 0`, FDT satisfied, unique equilibrium state
   * - :math:`x \geq 2`
     - Thermalized fluid
     - Dilute suspensions, simple liquids
     - Exponential relaxation to equilibrium, full FDT, thermal noise dominates

Thermodynamic Validation
~~~~~~~~~~~~~~~~~~~~~~~~~

**Entropy Production Rate**: Quantifies irreversibility during flow

.. math::

   \dot{S}_{\text{prod}} = \frac{\sigma \dot{\gamma}}{x} \geq 0

- **Zero for quiescent aging**: :math:`\dot{S}_{\text{prod}} = 0` when :math:`\dot{\gamma} = 0`
- **Positive during flow**: Mechanical dissipation drives entropy production
- **Connection to Rayleighian**: :math:`\dot{S}_{\text{prod}}` can be derived from a variational principle

**Free Energy Landscape**: Compute the nonequilibrium free energy :math:`F = E - xS`:

- **Glass phase (:math:`x < 1`)**: Multiple metastable minima (aging attracts system to deeper states)
- **Fluid phase (:math:`x > 1`)**: Single global minimum (equilibrium state)
- **Barrier heights**: Quantify activation energies for structural rearrangements

**Fluctuation-Dissipation Verification**: Check consistency between:

- Storage modulus :math:`G'(\omega)` (energy storage)
- Loss modulus :math:`G''(\omega)` (dissipation)
- Thermal fluctuation spectrum (from :math:`S`)

Nonequilibrium Steady States (NESS)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Under constant shear rate, the system reaches a NESS with:

.. math::

   \dot{S}_{\text{prod}}^{\text{NESS}} = \frac{\sigma_{ss} \dot{\gamma}}{x}

This connects the mechanical stress to the rate of configurational entropy production.

**Interpretation**: The effective temperature :math:`x` acts as a "configurational
temperature" that converts mechanical dissipation into entropy. Higher :math:`x`
means the system is more disordered, so the same dissipation produces less entropy.

Model Validation Beyond Rheology
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The GENERIC formulation allows validation against:

1. **Calorimetry**: Specific heat related to :math:`c_0` parameter
2. **Structural probes**: Trap distribution :math:`\rho(E)` vs X-ray PDF analysis
3. **Thermodynamic inequalities**: Clausius-Duhem inequality satisfaction
4. **Onsager reciprocity**: Symmetry of dissipative couplings

**When to use GENERIC**: If you need to verify that your constitutive model
satisfies fundamental thermodynamic laws, or if you want to compute entropy
production and free energy evolution during complex deformation histories.

Validity and Assumptions
------------------------

Same as conventional SGR, plus:

- **GENERIC structure**: Satisfies all degeneracy conditions
- **Thermodynamic consistency**: Guaranteed non-negative entropy production
- **Detailed balance**: Transition rates satisfy equilibrium condition

Applications
------------

Entropy Production Analysis
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import numpy as np
   from rheojax.models import SGRGeneric

   model = SGRGeneric()
   model.parameters.set_value('x', 1.3)
   model.parameters.set_value('G0', 100.0)
   model.parameters.set_value('tau0', 0.01)

   # Compute entropy production under steady shear
   # State vector: [sigma, lambda] where lambda is structural parameter
   state = np.array([50.0, 0.8])  # stress=50 Pa, lambda=0.8
   S_dot = model.entropy_production_rate(state)

   print(f"Entropy production rate: {S_dot:.4f} J/(K·m³·s)")

   # Verify second law
   assert S_dot >= 0, "Second law violated!"

Free Energy Landscape
~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import numpy as np
   from rheojax.models import SGRGeneric

   model = SGRGeneric()
   model.parameters.set_value('x', 0.8)
   model.parameters.set_value('G0', 100.0)
   model.parameters.set_value('tau0', 0.01)

   # Compute free energy for a given state [sigma, lambda]
   state = np.array([10.0, 0.5])  # stress=10 Pa, lambda=0.5
   F = model.free_energy(state)

   # For x < 1, the free energy landscape has multiple minima (glassy metastability)

Fluctuation-Dissipation Verification
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rheojax.models import SGRGeneric
   import numpy as np

   model = SGRGeneric()
   model.parameters.set_value('x', 1.5)
   model.parameters.set_value('G0', 100.0)
   model.parameters.set_value('tau0', 0.01)
   omega = np.logspace(-2, 2, 50)

   # Compute complex modulus
   G_star = model.predict(omega, test_mode='oscillation')
   G_pp = np.imag(G_star)

   # Fluctuation-dissipation: G'' relates to thermal fluctuations
   # For SGR: G''(omega) ~ omega * S_omega / (x * omega)
   # where S_omega is the strain fluctuation spectrum

Fitting Guidance
----------------

Same strategy as conventional SGR (see :doc:`sgr_conventional`), with additional
thermodynamic validation steps:

1. **Initial fit**: Use NLSQ with oscillatory or flow curve data to estimate :math:`x, G_0, \tau_0`
2. **Check entropy production**: Ensure :math:`\dot{S}_{\text{prod}} \geq 0` for all flow rates
3. **Bayesian with thermodynamic priors**: Use informative priors based on calorimetric data if available

**Troubleshooting**: If entropy production is negative, the parameter values may be
unphysical (e.g., negative :math:`\tau_0` or :math:`G_0`). Re-fit with tighter bounds.

Usage
-----

Basic Example
~~~~~~~~~~~~~

.. code-block:: python

   import numpy as np
   from rheojax.models import SGRGeneric

   # Create GENERIC-consistent SGR model
   model = SGRGeneric()

   # Fit to oscillatory data
   omega = np.logspace(-2, 2, 50)
   model.fit(omega, G_star_data, test_mode='oscillation')

   # Access thermodynamic functions (require a state argument)
   E = model.internal_energy(state)
   S = model.entropy(state)
   F = model.free_energy(state)

   print(f"Internal energy: {E:.2e} J/m³")
   print(f"Entropy: {S:.2e} J/(K·m³)")
   print(f"Free energy: {F:.2e} J/m³")

Thermodynamic Validation
~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import numpy as np
   from rheojax.models import SGRGeneric

   model = SGRGeneric()
   model.parameters.set_value('x', 1.3)
   model.parameters.set_value('G0', 100.0)
   model.parameters.set_value('tau0', 0.01)

   # Fit to data, then check entropy production for thermodynamic consistency
   model.fit(omega, G_star_data, test_mode='oscillation')
   state = np.array([50.0, 0.8])  # representative [sigma, lambda]
   S_prod = model.entropy_production_rate(state)
   print(f"Entropy production rate: {S_prod:.4f} (should be >= 0)")

Comparison with Conventional SGR
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rheojax.models import SGRConventional, SGRGeneric
   import numpy as np

   # Both models give identical rheological predictions
   omega = np.logspace(-2, 2, 50)

   conv = SGRConventional()
   conv.parameters.set_value('x', 1.3)
   conv.parameters.set_value('G0', 100.0)
   conv.parameters.set_value('tau0', 0.01)

   generic = SGRGeneric()
   generic.parameters.set_value('x', 1.3)
   generic.parameters.set_value('G0', 100.0)
   generic.parameters.set_value('tau0', 0.01)

   G_conv = conv.predict(omega, test_mode='oscillation')
   G_generic = generic.predict(omega, test_mode='oscillation')

   # Predictions match
   np.testing.assert_allclose(G_conv, G_generic, rtol=1e-10)

   # But SGRGeneric provides additional thermodynamic information
   state = np.array([50.0, 0.8])  # representative [sigma, lambda]
   S_prod = generic.entropy_production_rate(state)
   print(f"Entropy production: {S_prod:.4f}")

See Also
--------

- :doc:`sgr_conventional` — Standard SGR model (simpler, same rheological predictions; start here)
- :doc:`../../transforms/srfs` — Strain-Rate Frequency Superposition transform
- :doc:`../multi_mode/generalized_maxwell` — Alternative multi-mode approach for viscoelastic spectra
- :doc:`../fractional/fractional_maxwell_gel` — Fractional models for power-law gels (alternative to SGR for :math:`x \sim 1.5`)

**Related advanced models:**

- :doc:`../stz/stz_conventional` — STZ theory (effective temperature formulation, similar aging physics)
- :doc:`../fluidity/saramito_evp` — Fluidity models (phenomenological thixotropy)

API References
--------------

- Module: :mod:`rheojax.models`
- Class: :class:`rheojax.models.SGRGeneric`

References
----------

.. [1] Fuereder, I. & Ilg, P. "Nonequilibrium thermodynamics of the soft glassy
   rheology model." *Physical Review E*, **88**, 042134 (2013).
   DOI: `10.1103/PhysRevE.88.042134 <https://doi.org/10.1103/PhysRevE.88.042134>`_
   :download:`PDF <../../../reference/fuereder_ilg_2013_sgr_thermodynamics.pdf>`

.. [2] Grmela, M. & Öttinger, H. C. "Dynamics and thermodynamics of complex fluids. I.
   Development of a general formalism." *Physical Review E*, **56**, 6620-6632 (1997).
   DOI: `10.1103/PhysRevE.56.6620 <https://doi.org/10.1103/PhysRevE.56.6620>`_
   :download:`PDF <../../../reference/grmela_ottinger_1997_generic.pdf>`

.. [3] Öttinger, H. C. *Beyond Equilibrium Thermodynamics*. Wiley (2005).
   ISBN: 978-0471666585

.. [4] Sollich, P. & Cates, M. E. "Thermodynamic interpretation of soft glassy rheology models."
   *Physical Review E*, **85**, 031127 (2012).
   DOI: `10.1103/PhysRevE.85.031127 <https://doi.org/10.1103/PhysRevE.85.031127>`_
   :download:`PDF <../../../reference/sollich_cates_2012_sgr_thermo.pdf>`

.. [5] Sollich, P. "Rheological constitutive equation for a model of soft glassy materials."
   *Physical Review E*, **58**, 738 (1998).
   https://doi.org/10.1103/PhysRevE.58.738
.. [6] Grmela, M. "Bracket formulation of dissipative fluid mechanics equations."
   *Physics Letters A*, **102**, 355-358 (1984).
   https://doi.org/10.1016/0375-9601(84)90297-4

.. [7] Morrison, P. J. "Bracket formulation for irreversible classical fields."
   *Physics Letters A*, **100**, 423-427 (1984).
   https://doi.org/10.1016/0375-9601(84)90635-2

.. [8] Beris, A. N. & Edwards, B. J. *Thermodynamics of Flowing Systems with Internal Microstructure*.
   Oxford University Press (1994). ISBN: 978-0195076943

.. [9] Fielding, S. M., Sollich, P., & Cates, M. E. "Aging and rheology in soft materials."
   *Journal of Rheology*, **44**, 323-369 (2000).
   https://doi.org/10.1122/1.551088

.. [10] Nicolas, A., Ferrero, E. E., Martens, K., & Barrat, J.-L. "Deformation and flow of amorphous solids: Insights from elastoplastic models."
   *Reviews of Modern Physics*, **90**, 045006 (2018).
   https://doi.org/10.1103/RevModPhys.90.045006

.. [11] Öttinger, H. C. "Nonequilibrium thermodynamics for open systems."
   *Physical Review E*, **73**, 036126 (2006).
   DOI: `10.1103/PhysRevE.73.036126 <https://doi.org/10.1103/PhysRevE.73.036126>`_
   :download:`PDF <../../../reference/ottinger_2006_generic_open_systems.pdf>`
