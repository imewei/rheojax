.. _transforms_complete:

Working with Rheological Transforms
===================================

Each transform solves a particular analysis problem. Choose from the
:doc:`/transforms/summary` by input and output. Use the links below for
the operator equations, parameter conventions and examples.

.. _fft_transform:

FFT
---

One sampled time signal. Magnitude or PSD in Hz. Inverse needs retained complex coefficients.
See :doc:`/transforms/fft`.

.. _mastercurve_transform:

Mastercurve
-----------

Compatible sweeps with temperature in K. Reduced coordinates and optional shift factors.
See :doc:`/transforms/mastercurve`.

.. _srfs_transform:

SRFS
----

Frequency sweeps at fixed rate amplitudes. SGR horizontal shifts from supplied parameters.
See :doc:`/transforms/srfs`.

.. _spp_transform:

SPP
---

LAOS time, stress and strain. Transient binormal moduli and operational stress markers.
See :doc:`/transforms/spp`.

.. _smooth_derivative_transform:

Smooth derivative
-----------------

A sampled ordinate on a known coordinate grid. Numerical derivative with explicit sampling and smoothing choices.
See :doc:`/transforms/smooth_derivative`.

.. _mutation_number_transform:

Mutation number
---------------

A relaxation modulus trace. Dimensionless plateau-subtracted moment ratio.
See :doc:`/transforms/mutation_number`.

.. _owchirp_transform:

OWChirp
-------

One recorded time signal. Wavelet magnitude, time-frequency map or harmonic amplitudes.
See :doc:`/transforms/owchirp`.

.. _cox_merz_transform:

Cox–Merz
--------

SAOS and steady shear data with compatible units. Comparison of viscosities on a common rate/frequency range.
See :doc:`/transforms/cox_merz`.

.. _prony_conversion_transform:

Prony conversion
----------------

Relaxation modulus or complex SAOS modulus. Finite Prony fit and forward prediction in the other domain.
See :doc:`/transforms/prony_conversion`.

.. _spectrum_inversion_transform:

Spectrum inversion
------------------

Relaxation modulus or SAOS data. Nonnegative relaxation spectrum with regularization diagnostics.
See :doc:`/transforms/spectrum_inversion`.

.. _lve_envelope_transform:

LVE envelope
------------

Prony amplitudes, times and imposed shear rate. Linear stress growth for comparison with startup data.
See :doc:`/transforms/lve_envelope`.

Composing operations
--------------------

For a linear startup benchmark, fit :doc:`/transforms/prony_conversion`
to a measured relaxation or SAOS response. Pass the fitted mode
strengths, relaxation times, and equilibrium modulus to
:doc:`/transforms/lve_envelope` using the same shear rate as the startup
measurement. A solid's stress keeps growing under continuing deformation.

For a time–temperature master curve, prepare comparable same-protocol
sweeps with temperatures and shared units. Inspect their overlap and
shift convention before fitting a model to the combined response.

To test Cox–Merz, load a steady viscosity curve and a matched SAOS
dataset separately. Restrict the comparison to their common range.
The result measures agreement with an empirical rule.

For a single time waveform, FFT and OWChirp provide spectral information.
Complex rheological moduli require an excitation and response with a
known phase relation. SPP uses the strain history and stress together
in a different geometrical analysis.
