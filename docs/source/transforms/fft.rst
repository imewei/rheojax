.. _transform-fft:

FFTAnalysis
===========

FFTAnalysis computes a one-sided spectrum of a sampled real signal. Prepare
one time-domain :class:`~rheojax.core.data.RheoData` with time in seconds and the
signal in ``y``. For complex input the transform uses the real component.
Use a uniform sampling grid. The implementation resamples when the standard
deviation of the time steps exceeds 10% of their median.

Spectrum and normalization
--------------------------

Let :math:`z_n` denote the detrended samples and :math:`w_n` the chosen window.
The real FFT evaluates

.. math::

   Z_k=\sum_{n=0}^{N-1}w_nz_n e^{-2\pi i kn/N}, \qquad
   f_k=\frac{k}{N\Delta t}.

The frequency axis is in Hz. The magnitude output is :math:`|Z_k|`.
The default normalization divides by its maximum when the maximum is
appreciable. Use ``normalize=False`` to preserve the raw magnitude and
apply the appropriate coherent-gain correction for physical amplitudes.
For an interior bin of a bin-centered real sinusoid the amplitude is
:math:`2|Z_k|/\sum_n w_n`.

The PSD uses :math:`\Delta t |Z_k|^2/\sum_n w_n^2` before doubling
positive-frequency bins with a negative-frequency counterpart.
DC and even-length Nyquist bins are undoubled. PSD retains signal units
squared per Hz. The frequency spacing is set by the record duration.

Choosing a window and record
----------------------------

The default Hann window reduces leakage when the record spans a
noninteger number of cycles. Hamming, Blackman and Bartlett are available.
Use a rectangular window (``window="none"``) for a bin-centered sinusoid
or a coherent acquisition. Tapering broadens spectral peaks and changes
amplitude. Increase record length to resolve neighboring peaks and sample
fast enough to avoid aliasing. Frequencies above the Nyquist limit fold
into the output, and interpolation cannot recover them.

In a frequency-domain rheological experiment, form the complex stress to
strain ratio at the driven harmonic before interpreting storage and loss.
Detrending and windowing should be consistent between the two channels.
On a finite record the spectrum of a step-relaxation trace alone is
neither the loss spectrum nor a direct characteristic relaxation time.

Example
-------

.. code-block:: python

   import numpy as np
   from rheojax.core.data import RheoData
   from rheojax.transforms import FFTAnalysis

   t = np.arange(1000) / 100  # s
   signal = RheoData(x=t, y=3*np.sin(2*np.pi*8*t),
                     x_units="s", y_units="Pa", domain="time")
   fft = FFTAnalysis(window="none", detrend=False, normalize=False)
   spectrum = fft.transform(signal)
   assert np.isclose(fft.get_characteristic_time(spectrum), 1/8)

The inverse uses complex coefficients and sampling information saved in
metadata. It reconstructs the processed signal, including any detrending,
windowing and resampling. The dominant period does not determine a material
relaxation time by itself. Computing a complex modulus from oscillation
requires a phase-preserving ratio of matched stress and strain signals.
For conversion of a measured relaxation modulus use :doc:`prony_conversion`.

Parameters and output
---------------------

.. list-table::
   :header-rows: 1

   * - Parameter and default
     - Effect
   * - ``window='hann'``
     - Window. Hamming, Blackman, Bartlett and none are also available.
   * - ``detrend=True``
     - Remove a fitted linear trend before windowing.
   * - ``return_psd=False``
     - Use the one-sided PSD instead of magnitude when enabled.
   * - ``normalize=True``
     - Scale the magnitude by its largest bin. Has no effect on PSD.

Pass the frequency-domain dataset returned by the transform to the inverse method. Its metadata contains the complex coefficients, sample count and spacing needed for reconstruction.
