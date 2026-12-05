.. _transform-spp:

Sequence of Physical Processes (SPP) Transform
==============================================

SPPDecomposer analyzes a time-domain stress record from large-amplitude
oscillatory shear. Provide time in seconds, stress in Pa, angular
frequency in rad/s, and dimensionless strain amplitude. Measured shear
strain can be supplied in ``RheoData.metadata["strain"]``.

Time-resolved moduli
--------------------

The SPP trajectory is :math:`\boldsymbol r=(\gamma,\dot\gamma/\omega,\sigma)`.
Use the binormal direction :math:`\boldsymbol B\propto
\dot{\boldsymbol r}\times\ddot{\boldsymbol r}`. For a nondegenerate
trajectory the transient moduli are

.. math::

   G'_t=-B_\gamma/B_\sigma,\qquad
   G''_t=-B_{\dot\gamma/\omega}/B_\sigma.

Both have units of Pa. For linear oscillatory shear the trajectory lies in
the plane :math:`\sigma=G'\gamma+G''\dot\gamma/\omega`, so the ratios
are constant. Numerical differentiation and reconstruction can become
unstable when the binormal denominator is small. The default path uses
Fourier reconstruction. A separate numerical differentiation mode is
available for sampled trajectories.

.. code-block:: python

   import numpy as np
   from rheojax.core.data import RheoData
   from rheojax.transforms import SPPDecomposer

   t = np.arange(1000) / 100
   omega = 2*np.pi
   strain = 0.5*np.sin(omega*t)
   stress = 50*strain + 5*np.cos(omega*t)
   data = RheoData(x=t, y=stress, domain="time", x_units="s", y_units="Pa",
                   metadata={"strain": strain})
   spp = SPPDecomposer(omega=omega, gamma_0=0.5, n_harmonics=5)
   processed = spp.transform(data)
   results = spp.get_results()
   G_prime_t = results["core"]["Gp_t"]
   G_double_prime_t = results["core"]["Gpp_t"]

``G_cage`` is a time-resolved apparent cage modulus. The ``sigma_sy``
and ``sigma_dy`` scalars are operational markers around sampled strain
extrema and rate-zero points. For sinusoidal strain those events coincide.
Even a linear elastic cycle can return nonzero markers, so interpreting them
as distinct material yield stresses requires independent evidence.

See :doc:`/models/spp/spp_decomposer` and `Rogers et al. (2011)
<https://doi.org/10.1122/1.3544591>`_ for the geometrical construction.

Parameters and output
---------------------

.. list-table::
   :header-rows: 1

   * - Parameter and default
     - Effect
   * - ``omega, gamma_0``
     - Positive angular frequency in rad/s and dimensionless strain amplitude.
   * - ``n_harmonics=39``
     - Number of odd harmonics in Fourier reconstruction.
   * - ``yield_tolerance=0.02``
     - Tolerance used by operational yield-marker calculations.
   * - ``start_cycle=0, end_cycle=None``
     - Start-inclusive and end-exclusive cycle selection.
   * - ``use_numerical_method=False``
     - Switch to numerical differentiation when enabled.
   * - ``step_size=8, num_mode=2``
     - Stencil step and endpoint mode for numerical differentiation.
   * - ``wrap_strain_rate=True``
     - Infer a missing strain rate using periodic wrapping by default.

The processed dataset is returned by ``transform``; ``get_results()`` also provides the mean transient moduli, harmonic amplitudes and ``I3_I1_ratio``. Analyze a linear control before interpreting harmonic amplitude or cycle-resolved departures. Inspect one start-up cycle separately from a steady periodic window.
