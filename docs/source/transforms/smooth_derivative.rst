.. _transform-smooth-derivative:

SmoothDerivative
================

SmoothDerivative takes a :class:`~rheojax.core.data.RheoData` and returns
another dataset with derivative values on the input coordinates.
The output has units of the input ordinate divided by the abscissa units
raised to the derivative order. For stress in Pa and time in s the first
derivative is in Pa/s.

Methods
-------

* ``savgol`` uses local polynomial derivatives on a uniform grid. The odd
  ``window_length`` is in samples. Choose ``deriv <= polyorder < window_length``.
  Short or nonuniform data can trigger a finite-difference fallback.
* ``finite_diff`` uses the sample coordinates to estimate derivatives.
* ``spline`` differentiates an interpolating cubic spline. Closely spaced
  points and noise can strongly affect its derivatives.
* ``total_variation`` currently applies finite differences and a moving
  average with a warning. It implements no variational regularization.

Optional moving averages before or after differentiation use windows in
samples. Differentiation amplifies measurement noise and processing can change
peaks near record endpoints. Compare derivative estimates across credible
windows before interpreting such features.

.. code-block:: python

   import numpy as np
   from rheojax.core.data import RheoData
   from rheojax.transforms import SmoothDerivative

   t = np.linspace(0, 1, 101)
   data = RheoData(x=t, y=10*t**2, x_units="s", y_units="Pa", domain="time")
   derivative = SmoothDerivative(method="savgol", window_length=9, polyorder=2)
   d_stress_dt = derivative.transform(data)
   np.testing.assert_allclose(d_stress_dt.y[5:-5], 20*t[5:-5], atol=1e-6)

Parameters and output
---------------------

.. list-table::
   :header-rows: 1

   * - Parameter and default
     - Effect
   * - ``method='savgol'``
     - Numerical derivative method.
   * - ``window_length=11, polyorder=3``
     - Sample window and polynomial degree for Savitzky–Golay.
   * - ``deriv=1``
     - Positive derivative order.
   * - ``smooth_before=False, smooth_after=False``
     - Enable moving-average passes.
   * - ``smooth_window=5``
     - Moving-average width in samples.

The numerical result is a dataset with the same abscissa. Check the measured coordinate scaling, then compare derivatives from more than one sampling window. The spline interpolant can amplify noise at the endpoints.
