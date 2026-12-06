.. _transform-mastercurve:

Mastercurve (Time-Temperature Superposition)
============================================

Mastercurve applies time–temperature superposition to compatible datasets.
Store temperature in Kelvin in ``metadata["temperature"]``. Check for
overlap and thermorheological simplicity before interpreting a collapse.

For WLF and Arrhenius methods, the transform uses, respectively,

.. math::

   \log_{10}a_T=-\frac{C_1(T-T_{\rm ref})}{C_2+T-T_{\rm ref}},
   \qquad
   \ln a_T=\frac{E_a}{R}\left(\frac{1}{T}-\frac{1}{T_{\rm ref}}\right).

:math:`C_1` is dimensionless, :math:`C_2` is in K, and :math:`E_a` is in
J/mol. The reduced axes are :math:`\omega_r=\omega a_T` and
:math:`t_r=t/a_T`. With ``vertical_shift=True`` the transform divides
the ordinate by :math:`T/T_{\rm ref}`, the constant-density correction.
Use WLF parameters over a validated temperature range away from the
singular denominator. The model-free ``auto_shift`` estimates raw-axis
multipliers using power-law intersections.

.. code-block:: python

   import numpy as np
   from rheojax.core.data import RheoData
   from rheojax.transforms import Mastercurve

   shift = Mastercurve(reference_temp=298.15, method="wlf", C1=17.44, C2=51.6)
   omega = np.logspace(-1, 2, 30)
   sweeps = []
   for temperature in (298.15, 303.15):
       z = 1j * omega * shift.get_shift_factor(temperature)
       sweeps.append(RheoData(
           x=omega, y=1000 * z / (1 + z), x_units="rad/s", y_units="Pa",
           domain="frequency", metadata={"temperature": temperature},
       ))
   master, factors = shift.transform(sweeps)

The combined result concatenates and sorts shifted samples. Use
``create_mastercurve(sweeps, merge=False)`` to keep separate sweeps.
WLF constants are material-specific and have no default: pass ``C1``/``C2``,
call ``optimize_wlf_parameters(sweeps)`` to fit them from the data (the
literature values 17.44 and 51.6 K are only its starting guess), or use
``auto_shift=True``. A ``method='wlf'`` transform without constants raises
``ValueError``.
The constructor's ``optimize_shifts=True`` path is unavailable.

See :doc:`/user_guide/03_advanced_topics/time_temperature_superposition` and
`Williams, Landel and Ferry (1955) <https://doi.org/10.1021/ja01619a008>`_.

Parameters and output
---------------------

.. list-table::
   :header-rows: 1

   * - Parameter and default
     - Effect
   * - ``reference_temp=298.15``
     - Reference temperature in K.
   * - ``method='wlf'``
     - WLF, Arrhenius or manual shift factors.
   * - ``C1=None, C2=None``
     - WLF constants (required for ``method='wlf'`` unless fitted). The values
       depend on the material and the reference temperature.
   * - ``E_a=None``
     - Molar activation energy in J/mol, required for Arrhenius.
   * - ``vertical_shift=False``
     - Apply the constant-density modulus correction.
   * - ``auto_shift=False``
     - Use power-law intersections to infer raw axis multipliers.
   * - ``optimize_shifts=False``
     - Reserved. Call the WLF parameter optimizer explicitly.

For Arrhenius, use ``Mastercurve(reference_temp=298.15, method='arrhenius', E_a=40000)``. Both domain and temperature metadata matter. Prefer ``create_mastercurve(datasets, return_shifts=True)`` when you need the fitted factors with the combined dataset.
