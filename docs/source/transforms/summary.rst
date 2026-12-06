Transform Quick Reference
=========================

Choose the transform that matches the recorded observable. The handbook
pages define each operation's units, assumptions and return values.

.. list-table::
   :header-rows: 1
   :widths: 22 34 44

   * - Transform
     - Input
     - Output and key requirement
   * - :doc:`FFT <fft>`
     - One sampled time signal
     - Magnitude or PSD in Hz. Inverse needs retained complex coefficients.
   * - :doc:`Mastercurve <mastercurve>`
     - Compatible sweeps with temperature in K
     - Reduced coordinates and optional shift factors.
   * - :doc:`SRFS <srfs>`
     - Frequency sweeps at fixed rate amplitudes
     - SGR horizontal shifts from supplied parameters.
   * - :doc:`SPP <spp>`
     - LAOS time, stress and strain
     - Transient binormal moduli and operational stress markers.
   * - :doc:`Smooth derivative <smooth_derivative>`
     - A sampled ordinate on a known coordinate grid
     - Numerical derivative with explicit sampling and smoothing choices.
   * - :doc:`Mutation number <mutation_number>`
     - A relaxation modulus trace
     - Dimensionless plateau-subtracted moment ratio.
   * - :doc:`OWChirp <owchirp>`
     - One recorded time signal
     - Wavelet magnitude, time-frequency map or harmonic amplitudes.
   * - :doc:`Cox–Merz <cox_merz>`
     - SAOS and steady shear data with compatible units
     - Comparison of viscosities on a common rate/frequency range.
   * - :doc:`Prony conversion <prony_conversion>`
     - Relaxation modulus or complex SAOS modulus
     - Finite Prony fit and forward prediction in the other domain.
   * - :doc:`Spectrum inversion <spectrum_inversion>`
     - Relaxation modulus or SAOS data
     - Nonnegative relaxation spectrum with regularization diagnostics.
   * - :doc:`LVE envelope <lve_envelope>`
     - Prony amplitudes, times and imposed shear rate
     - Linear stress growth for comparison with startup data.

Validate along the full workflow
--------------------------------

* Specify which measured quantity is in each channel, including units.
  Frequency in Hz and angular frequency in rad/s differ by a factor of
  :math:`2\pi`. Check the conversion at the entry point.
* For spectra or interconversions, inspect the forward reconstruction
  against the input on its recorded range. Repeat with a different grid
  or regularization strength before interpreting individual modes.
* For superposition, inspect the overlap before and after shifting.
  A visually smooth merge alone does not establish a shared mechanism.
* For SPP, confirm the stress, strain and rate are synchronized and
  select the cycles used in the analysis.

See :doc:`/api/transforms` for constructor parameters and method details.
