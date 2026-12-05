Multi-Technique Fitting Guide
=============================

Multi-technique fitting involves simultaneously fitting the same model to multiple datasets from different experimental techniques (e.g., relaxation and oscillation), ensuring physical consistency across test modes. The example below shares one parameter vector across the two forward models.

Why Multi-Technique Fitting?
----------------------------

Benefits
~~~~~~~~

**Physical Consistency**: Ensure parameters have the same physical meaning across different test modes

**Extended Range**: Combine data from multiple techniques to cover wider time/frequency ranges

**Complementary Sensitivity**: Different protocols can help constrain correlated parameters

**Validation**: Cross-validate model predictions across different experimental conditions

**Uncertainty Assessment**: Examine whether the joint data narrow uncertainty under the chosen model

Common Combinations
~~~~~~~~~~~~~~~~~~~

.. list-table:: Typical Multi-Technique Combinations
   :header-rows: 1
   :widths: 30 30 40

   * - Technique 1
     - Technique 2
     - Why Combine
   * - **Stress Relaxation**
     - **Oscillation (SAOS)**
     - Time-domain and frequency-domain views of same material
   * - **Creep**
     - **Oscillation (SAOS)**
     - Compliance and modulus are related
   * - **Oscillation (low freq)**
     - **Oscillation (high freq)**
     - Extend frequency range beyond instrument limits
   * - **Oscillation (SAOS)**
     - **Steady Shear**
     - Link linear and nonlinear flow behavior
   * - **Multi-temperature oscillation**
     - **Single-temp relaxation**
     - Validate temperature-dependent parameters

Example: Relaxation and Oscillation
------------------------------------

The single-mode Maxwell model uses the same modulus :math:`G_0` in Pa and
viscosity :math:`\eta` in Pa·s in both tests. Let :math:`\tau=\eta/G_0`.
For zero prehistory and a linear step strain :math:`\gamma_0`, the relaxation
stress is :math:`\sigma(t)=\gamma_0 G_0\exp(-t/\tau)`. If the data already
contain the relaxation modulus, compare them directly to
:math:`G(t)=G_0\exp(-t/\tau)`. The oscillation response is

.. math::

   G^*(\omega)=G_0\frac{i\omega\tau}{1+i\omega\tau}.

Use angular frequency in rad/s, with :math:`\omega=2\pi f` for an axis
measured in Hz. The storage and loss components are the real and imaginary
parts of :math:`G^*` under the convention :math:`G^*=G'+iG''`.

The example uses synthetic data and a pure residual function. Real and
imaginary residuals retain the separate information in both SAOS channels.
Use measured standard deviations for residual scales when available. The
example uses a fixed modulus scale for readability. Dividing by the square
root of the point count gives the two protocol blocks equal weight per mean
squared error. Leave out this factor for an independent Gaussian likelihood
with known noise scales, where each measurement contributes separately.

.. code-block:: python

   import numpy as np
   from scipy.optimize import least_squares

   time = np.logspace(-3, 1, 50)  # s
   omega = np.logspace(-1, 3, 50)  # rad/s
   step_strain = 0.01

   def response(G0, eta):
       tau = eta / G0
       relaxation_modulus = G0 * np.exp(-time / tau)
       z = 1j * omega * tau
       return relaxation_modulus, G0 * z / (1 + z)

   G_measured, G_star_measured = response(1000.0, 100.0)
   stress_measured = step_strain * G_measured
   relaxation_measured = stress_measured / step_strain
   modulus_scale = 1000.0  # Pa

   def residual(log_params):
       G, G_star = response(*np.exp(log_params))
       r_rel = (G - relaxation_measured) / (modulus_scale * np.sqrt(time.size))
       r_osc = (G_star - G_star_measured) / (modulus_scale * np.sqrt(2 * omega.size))
       return np.concatenate([r_rel, r_osc.real, r_osc.imag])

   fit = least_squares(residual, np.log([500.0, 50.0]))
   G0, eta = np.exp(fit.x)
   np.testing.assert_allclose([G0, eta], [1000.0, 100.0], rtol=1e-5)

   from rheojax.models import Maxwell

   model = Maxwell()
   model.parameters.set_value("G0", G0)
   model.parameters.set_value("eta", eta)
   G_predicted = model.predict(time, test_mode="relaxation")
   G_star_predicted = model.predict(omega, test_mode="oscillation")

You can use :class:`~rheojax.core.parameters.SharedParameterSet` to synchronize
fitted values across separate model instances. Link matching parameter keys
only when the parameters have the same meaning, units and state dependence.
Keep parameter mutation outside a JIT-compiled residual.

Validation and protocol choices
-------------------------------

- Plot or inspect residuals for each signal, including storage and loss
  individually. A combined score can hide a mismatch in one protocol.
- Fit one protocol and predict the other as a cross-check. Disagreement can
  arise from limited bandwidth, different material states, nonlinear strain,
  instrument effects, or an inadequate relaxation spectrum.
- Share material parameters across tests performed at the same temperature,
  composition and preparation history. Across temperatures, specify a
  constitutive shift law and verify that its assumptions hold.
- A linear viscoelastic model can compare relaxation, creep and SAOS under
  small perturbations. To jointly fit nonlinear steady shear or startup,
  select a model with a constitutive prediction for those protocols and
  specify the controlled deformation and measured observable.
- For measurements with unequal variances or correlated SAOS channels, scale
  or whiten the residuals according to the experimental uncertainty. Check
  fitted parameter sensitivities and uncertainty before interpreting the
  joint fit physically.

See :doc:`/user_guide/01_fundamentals/test_modes` for the linear transforms
and :doc:`/user_guide/02_model_usage/model_selection` for protocol and model
selection.
