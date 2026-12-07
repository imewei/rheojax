.. _transform-owchirp:

OWChirp
=======

RheoJAX OWChirp analyzes one recorded time signal on a frequency grid in Hz.
It computes complex coefficients using a Gaussian-windowed oscillatory
kernel. In schematic form,

.. math::

   C_f(t_0)=\int y(t)\,w_f(t-t_0)e^{-2\pi i f t}\,dt ,

where the window width varies with frequency. The transform returns a
mean absolute coefficient over time for each frequency.
Use ``get_time_frequency_map(data)`` for the full map and
``get_harmonics(data, fundamental_freq=...)`` for harmonic amplitudes
at multiples of a specified fundamental in Hz. Harmonic amplitude
interpretation requires adequate sample rate, bandwidth and frequency
resolution.

Choose the analysis bandwidth inside the sampled signal's reliable range,
below the Nyquist frequency. The ``n_frequencies`` argument controls
the number of log-spaced analysis frequencies. ``wavelet_width`` sets
the localization scale, trading time localization against frequency
selectivity. A ridge near a record boundary can be distorted by the
truncated window. Inspect the full map before drawing conclusions
from a time-averaged spectrum.

.. code-block:: python

   import numpy as np
   from rheojax.core.data import RheoData
   from rheojax.transforms import OWChirp

   t = np.arange(1000) / 100
   signal = RheoData(x=t, y=np.sin(2*np.pi*2*t),
                     x_units="s", domain="time")
   analysis = OWChirp(n_frequencies=64, frequency_range=(0.5, 10),
                      wavelet_width=5, extract_harmonics=False)
   spectrum = analysis.transform(signal)

.. _owchirp-advanced-applications:

Optimally windowed chirp experiments
-----------------------------------

The optimally windowed chirp is a broadband rheometry protocol. In linear
shear it estimates a complex transfer function from synchronized stress
and strain, with a taper chosen to balance leakage and signal strength.
The single-signal analyzer above provides a magnitude map. A rheological
transfer function requires the excitation channel as well as the response
and an instrument-aware treatment of phase, noise and inertia.

If the imposed strain is a sine chirp with instantaneous angular frequency
:math:`\omega(t)`, its phase is
:math:`\phi(t)=\phi(0)+\int_0^t \omega(s)\,ds`.
The taper multiplies the strain waveform, so the actual rate contains the
derivative of both phase and taper. Check stress and strain calibration,
the linear-response strain range, and stationarity over the chirp duration.
For studies of changing structure, repeat the measurement with
independently chosen short windows or monitoring frequencies.

Reference: `Geri et al., Physical Review X 8, 041042 (2018)
<https://doi.org/10.1103/PhysRevX.8.041042>`_.

Parameters and output
---------------------

.. list-table::
   :header-rows: 1

   * - Parameter and default
     - Effect
   * - ``n_frequencies=100``
     - Number of frequencies.
   * - ``frequency_range=(0.01, 100.0)``
     - Analysis band in Hz.
   * - ``wavelet_width=5.0``
     - Frequency-dependent localization scale.
   * - ``extract_harmonics=True``
     - Include fixed-fundamental harmonic estimates.
   * - ``max_harmonic=7``
     - Highest harmonic order in the estimator.

Use ``t, f, coefficients = analysis.get_time_frequency_map(signal)``
to inspect the data in time. With a fixed driving frequency, try
``analysis.get_harmonics(signal, fundamental_freq=2.0)`` on the example
above. The returned values are signal amplitudes at each harmonic, so the
frequency passed in must be accurate to well within one over the record
length.

An experimental chirp may use a Planck taper. On an entrance ramp of
length :math:`t_r`, the weight is
:math:`[1+\exp(t_r/t-t_r/(t_r-t))]^{-1}` for
:math:`0<t<t_r`, with endpoint values zero and one. The trailing
ramp reverses this profile. A Tukey taper instead uses half-cosine
ramps of width :math:`rT/2` and a constant central interval for
:math:`0<r\le1`. The :math:`r=0` limit is rectangular.
These choices refer to experimental waveform design.
