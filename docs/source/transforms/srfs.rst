.. _transform-srfs:

Strain-Rate Frequency Superposition (SRFS)
==========================================

Experimental strain-rate frequency superposition uses a separate frequency
sweep at each fixed oscillatory strain-rate amplitude
:math:`\dot\gamma_0=\omega\gamma_0`. The strain amplitude varies as the
frequency changes within a sweep.

The RheoJAX transform applies an SGR-motivated horizontal multiplier to
the supplied abscissa. In the power-law regime :math:`1<x<2`,

.. math::

   a=(\dot\gamma_0/\dot\gamma_{\rm ref})^{2-x},
   \qquad \omega_r=a\omega.

The ordinate stays fixed. Set ``metadata["reference_gamma_dot"]`` on
each sweep to its positive rate amplitude in :math:`\mathrm{s}^{-1}`.
Supply ``x`` and ``tau0`` explicitly. The attempt time cancels from
the ratio. Automatic factor inference is unavailable.

.. code-block:: python

   import numpy as np
   from rheojax.core.data import RheoData
   from rheojax.transforms import SRFS

   omega = np.logspace(-1, 2, 21)
   sweeps = []
   for rate in (1.0, 10.0):
       z = 1j*omega*np.sqrt(rate)
       sweeps.append(RheoData(
           x=omega, y=100*z/(1+z), domain="frequency",
           x_units="rad/s", y_units="Pa",
           metadata={"reference_gamma_dot": rate},
       ))
   srfs = SRFS(reference_gamma_dot=1.0)
   master, factors = srfs.transform(sweeps, x=1.5, tau0=0.01,
                                    return_shifts=True)

The synthetic example is deliberately collapsible. For measured data
check collapse against uncertainty in the overlap range. The separate
helper ``detect_shear_banding(gamma_dot, sigma)`` screens a steady
constitutive curve for decreasing branches. Confirm spatial banding
with an appropriate flow model or local measurement.

Reference: `Wyss et al., Physical Review Letters 98, 238303 (2007)
<https://doi.org/10.1103/PhysRevLett.98.238303>`_.

Parameters and output
---------------------

.. list-table::
   :header-rows: 1

   * - Parameter and default
     - Effect
   * - ``reference_gamma_dot=1.0``
     - Positive reference amplitude in reciprocal seconds.
   * - ``auto_shift=False``
     - Experimental option. It cannot infer missing SGR parameters.

For a single dataset, returns the shifted dataset. For list input, pass ``return_shifts=True`` to get the merged curve and factors. The separate ``compute_shear_band_coexistence`` helper takes rate and stress samples and an applied rate. ``evolve_thixotropy_lambda`` integrates a scalar buildup–breakdown kinetic model with a supplied rate history.
