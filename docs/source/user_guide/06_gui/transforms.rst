.. _gui-transforms:

==========
Transforms
==========

The Transform workspace applies the registered data transforms to datasets in
the library and lets you save each result as a new dataset. The guide covers
the workspace itself; the physics, assumptions and limits of each transform are in the
:doc:`transform handbook <../../transforms/index>`.

Choosing a Transform
====================

The chooser lists the registry keys below. The table gives, for each key, what
the Slots step accepts and what the data must contain for the run to succeed:
the Slots step only checks that a slot is filled, so a transform can be
selectable and still fail on unsuitable data. Fields and defaults are those of
the generated form.

.. list-table::
   :header-rows: 1
   :widths: 16 34 40 10

   * - Key
     - Input
     - Fields (default)
     - Handbook
   * - ``mastercurve``
     - One list slot. Two or more comparable sweeps, each with its temperature
       in K in its metadata
     - Reference Temperature (298.15 K, range 173.15 to 573.15), Auto Shift
       (off), Shift Method (``wlf``; also ``arrhenius``, ``manual``)
     - :doc:`../../transforms/mastercurve`
   * - ``fft_analysis``
     - One input. Forward: a time series. Inverse: the saved forward result
     - Direction (``forward``; also ``inverse``), Window Function (``hann``;
       also ``hamming``, ``blackman``, ``bartlett``, ``rectangular``), Detrend
       (on), Return PSD (off), Normalize (on)
     - :doc:`../../transforms/fft`
   * - ``smooth_derivative``
     - One input with distinct x, preferably increasing
     - Derivative Order (1), Window Length (11), Polynomial Order (3), Method
       (``savgol``; also ``finite_diff``, ``spline``, ``total_variation``),
       Smooth Before (off), Smooth After (off). Padding Mode (``mirror``) and
       Validate Window (on) are shown but are not passed to the transform and
       have no effect
     - :doc:`../../transforms/smooth_derivative`
   * - ``srfs``
     - One list slot. Two or more oscillation-frequency sweeps at distinct
       positive strain-rate amplitudes; each dataset needs
       ``reference_gamma_dot`` in its metadata
     - Reference Shear Rate (1 1/s), SGR Noise Temperature x (1.5), SGR
       Attempt Time tau0 (0.01 s)
     - :doc:`../../transforms/srfs`
   * - ``owchirp``
     - One input: a time-domain chirped stress or strain signal
     - Min Frequency (0.01 rad/s), Max Frequency (100 rad/s), Number of
       Frequencies (100), Wavelet Width (5), Extract Harmonics (on), Max
       Harmonic (7)
     - :doc:`../../transforms/owchirp`
   * - ``mutation_number``
     - One input: a relaxation modulus trace G(t) against time
     - Integration Method (``trapz``; also ``simpson``, ``romberg``),
       Extrapolate (off), Extrapolation Model (``exponential``; also
       ``power_law``, ``linear``)
     - :doc:`../../transforms/mutation_number`
   * - ``spp_decomposer``
     - One input: a time-domain LAOS waveform, with about 100 points per cycle
       recommended
     - Angular Frequency (1 rad/s), Strain Amplitude (1), Number of Harmonics
       (39), Yield Tolerance (0.02), Start Cycle (0), End Cycle (0, all
       cycles), Numerical Method (off)
     - :doc:`../../transforms/spp`
   * - ``cox_merz``
     - Two typed slots: an oscillation sweep and a flow curve. The service
       always receives them in the order oscillation, flow curve
     - Pass Tolerance (0.10), Interpolation Points (50)
     - :doc:`../../transforms/cox_merz`
   * - ``lve_envelope``
     - One input whose x is the evaluation time grid in seconds. The dataset's
       metadata must carry the Prony arrays ``G_i`` (Pa) and ``tau_i`` (s); the
       form does not supply them
     - Shear Rate (1 1/s), Equilibrium Modulus (0 Pa)
     - :doc:`../../transforms/lve_envelope`
   * - ``prony_conversion``
     - One input. ``time_to_freq``: a relaxation modulus against time.
       ``freq_to_time``: complex :math:`G^*` or paired :math:`[G', G'']`
       against angular frequency (a real storage-only trace is rejected)
     - Number of Modes (0, automatic), Direction (``time_to_freq``; also
       ``freq_to_time``)
     - :doc:`../../transforms/prony_conversion`
   * - ``spectrum_inversion``
     - One input matching Data Source: a relaxation trace, or a dynamic-modulus
       sweep, with positive finite coordinates
     - Method (``tikhonov``; also ``max_entropy``), Tau Grid Points (100), Data
       Source (``oscillation``; also ``relaxation``), Equilibrium Modulus
       (0 Pa), Regularization lambda (0, which selects it automatically)
     - :doc:`../../transforms/spectrum_inversion`

Several details are easy to miss:

- **Inverse FFT is the FFT transform with Direction set to inverse.** There is
  no separate IFFT entry. The inverse needs the dataset saved from a forward
  run, because it reads the complex coefficients, sample count and spacing
  from that dataset's metadata; the exported CSV alone is not enough. Exact
  round trips need evenly spaced samples. A forward run with a window or
  detrending cannot be inverted back to the original samples. Save the forward
  result to the library to chain it into the inverse.
- **The FFT is a spectrum, not a modulus.** The forward result is the
  frequency axis and the magnitude (peak-normalized by default) of the input
  series, not :math:`G'` and :math:`G''`. The form has no zero-padding option.
- **Mastercurve temperatures are in kelvin**, and every dataset must carry its
  temperature in its metadata. With Auto Shift off, the shift factors follow
  the chosen law (WLF or Arrhenius) with fixed coefficients, and the form
  fits no law parameters. With Auto Shift on, the shifts are estimated by
  curve-intersection analysis and **override the law**; the estimate works on
  real ordinates, so do not read it as a fit to both :math:`G'` and
  :math:`G''`. **Manual** cannot be used from the form: it raises ``Manual
  shift factors not set`` because the workspace never supplies shift factors.
  There is no overlap or multi-start setting.
- **SRFS shifts depend on x only.** The relative shift of a sweep is
  ``(rate / reference rate) ** (2 - x)``, so the SGR Attempt Time cancels and
  changing tau0 does not move the sweeps (it is recorded in the output
  metadata). The inputs are oscillation sweeps at known strain-rate
  amplitudes, not steady-flow curves. See the :doc:`SRFS handbook
  <../../transforms/srfs>`.
- **Cox-Merz takes a typed pair**, an oscillation sweep and a flow curve; the
  order in which you fill the two slots does not matter.
- **Check the data for the one-input transforms.** Selecting a transform makes
  its slot ready as soon as it holds a dataset, so a bare time series is
  accepted for LVE envelope and then fails at run time for the missing
  ``G_i`` and ``tau_i``.

Using Transforms
================

Basic Workflow
--------------

The Transform workspace is a five-step wizard: **transform**, **slots**,
**run**, **visualize** and **export**.

1. **Transform**: choose a transform from the list (each entry shows its
   category).
2. **Slots**: assign datasets from the library and set the parameters in the
   form generated for the chosen transform. Single-dataset transforms take one
   dataset. Mastercurve and SRFS take a list of datasets that you add and
   remove. Cox-Merz has two typed slots, one for the oscillation sweep and one
   for the flow curve.
3. **Run**: press **Run transform**. The page shows the status of the run and
   any error message.
4. **Visualize**: inspect the result plot, and the extra values the transform
   returns, such as shift factors.
5. **Export**: press **Save output → library** to add the result to the dataset
   library, or **Export Bundle...** to write the transform output, the result
   and its provenance to a folder.

There is no live preview that updates while you edit parameters; the
transform runs only when you press **Run transform**. Input checks (too few
points, non-increasing x for Derivative and Mutation number, datasets with
different test modes, a non-time-domain SPP input) are written to the
application log as warnings and are not shown on the page, so check the result
yourself.

Chaining Transforms
-------------------

1. Run the first transform and save its output to the library.
2. Start a new run, choose the next transform, and select the saved output in
   its slot.
3. Repeat as needed.

Check that the chain is meaningful: the output of one transform is the input
of the next, with its own units, domain and metadata.

Output
------

A transform never changes the source dataset. **Save output → library** adds
the result under the id ``<transform>_out`` (``_2``, ``_3`` and so on if that
id is taken), with the source datasets recorded as its lineage and the
transform name and parameters appended to the provenance in its metadata.
Transforms that also return numbers (Mastercurve and SRFS shift factors, SPP
yield stresses, the Cox-Merz comparison) report them with the result.

Tips
====

- **Mastercurve**: use a sufficient temperature range and check that the
  material is thermorheologically simple. The law-based route reports shifts
  from fixed WLF or Arrhenius coefficients, so compare the shifted curves
  visually before trusting them.
- **FFT**: the input must be evenly spaced in time; check the Nyquist
  frequency and choose a window to reduce leakage.
- **Derivative**: smooth noisy data first, compare methods on the same data,
  and validate against a known solution. Savitzky-Golay needs an odd window
  length greater than the polynomial order.
- **SRFS**: verify the power-law scaling behavior, supply the x that you
  trust (the shifts follow from it alone), and use consistent strain
  amplitudes.
