.. _transform-mutation-number:

MutationNumber
==============

The RheoJAX MutationNumber transform reports a dimensionless moment
ratio of the decaying part of a stress-relaxation modulus. Supply a
time-domain relaxation dataset with its test mode declared, time in
seconds, and :math:`G(t)` in Pa.

Definition and interpretation
-----------------------------

With an estimated equilibrium modulus :math:`G_e` and
:math:`G_r(t)=G(t)-G_e`, the ratio is

.. math::

   \Delta=\frac{\big(\int G_r(t)\,dt\big)^2}
                {G_r(0)\int tG_r(t)\,dt}.

The default quadrature uses the measured time window. A single decaying
exponential over a sufficiently long record gives approximately one,
including a record with an elastic plateau. A purely elastic signal
returns zero by convention. The estimate depends on the sampling window,
plateau estimation and optional extrapolation. It characterizes the shape
of the transient under these assumptions. Definitions based on the rate
of structural evolution during SAOS assess a different observable. This
ratio supplies neither a gel criterion nor a stationarity threshold.

.. code-block:: python

   import numpy as np
   from rheojax.core.data import RheoData
   from rheojax.transforms import MutationNumber

   t = np.linspace(0, 80, 8001)
   relaxation = RheoData(x=t, y=100 + 500*np.exp(-t/2), x_units="s",
                         y_units="Pa", domain="time",
                         metadata={"test_mode": "relaxation"})
   ratio = MutationNumber().calculate(relaxation)
   assert np.isclose(ratio, 1.0, atol=1e-4)

The constructor accepts ``integration_method``, ``extrapolate`` and
``extrapolation_model``. Use the default measured-window result as a
reference before comparing an extrapolated result. Check convergence of
both moments before interpreting an extrapolated power-law tail.

Parameters and output
---------------------

.. list-table::
   :header-rows: 1

   * - Parameter and default
     - Effect
   * - ``integration_method='trapz'``
     - Trapezoid or Simpson quadrature. The cumulative option raises.
   * - ``extrapolate=False``
     - Extend the transient beyond the sampled window.
   * - ``extrapolation_model='exponential'``
     - Exponential or power-law tail, with sensitivity to the fitting range.

Use ``calculate(data)`` for a scalar or ``transform(data).y[0]``
for the value in the returned dataset. Repeat the calculation with
shorter and longer windows to check plateau and tail sensitivity.

For an evolving material, the `Mours–Winter time-resolved rheometry
criterion <https://doi.org/10.1007/BF00366581>`_ compares the acquisition
interval with the timescale of modulus evolution, for example
:math:`\Delta t|d\ln G'/dt|`. That criterion uses repeated oscillatory
measurements, separate from the moment ratio defined here.
