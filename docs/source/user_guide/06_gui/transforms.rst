.. _gui-transforms:

==========
Transforms
==========

The Transform page applies the registered data transforms to datasets in the
application and adds each result as a new dataset. The guide covers the page
itself; the physics, assumptions and limits of each transform are in the
:doc:`transform handbook <../../transforms/index>`.

Choosing a Transform
====================

Each row lists the datasets the transform needs and the fields the page shows.
Field names and defaults are those of the form generated from the transform
service.

.. list-table::
   :header-rows: 1
   :widths: 17 25 40 18

   * - Transform
     - Input datasets
     - Fields (default)
     - Handbook
   * - Mastercurve
     - Two or more oscillation sweeps, each with its temperature in K
     - Reference Temperature (298.15 K), Auto Shift (off), Shift Method
       (``wlf``, ``arrhenius`` or ``manual``)
     - :doc:`../../transforms/mastercurve`
   * - FFT
     - One time-domain dataset (forward) or a forward result (inverse)
     - Direction (``forward``), Window Function (``hann``, ``hamming``,
       ``blackman``, ``bartlett``, ``rectangular``), Detrend (on),
       Return PSD (off), Normalize (on)
     - :doc:`../../transforms/fft`
   * - Derivative
     - One dataset with increasing x
     - Derivative Order (1), Window Length (11), Polynomial Order (3), Method
       (``savgol``, ``finite_diff``, ``spline`` or ``total_variation``),
       Padding Mode (``mirror``), Smooth Before / Smooth After (off),
       Validate Window (on)
     - :doc:`../../transforms/smooth_derivative`
   * - SRFS
     - Two or more flow-state sweeps at different shear rates
     - Reference Shear Rate (1 1/s), SGR Noise Temperature x (1.5), SGR
       Attempt Time tau0 (0.01 s)
     - :doc:`../../transforms/srfs`
   * - OWChirp
     - One chirped LAOS time series
     - Min and Max Frequency (0.01 and 100 rad/s), Number of Frequencies (100),
       Wavelet Width (5), Extract Harmonics (on), Max Harmonic (7)
     - :doc:`../../transforms/owchirp`
   * - Mutation number
     - One dataset with increasing x
     - Integration Method (``trapz``, ``simpson`` or ``romberg``), Extrapolate
       (off), Extrapolation Model (``exponential``, ``power_law`` or
       ``linear``)
     - :doc:`../../transforms/mutation_number`
   * - SPP decomposer
     - One time-domain LAOS waveform (at least about 100 points per cycle)
     - Angular Frequency (1 rad/s), Strain Amplitude (1), Number of Harmonics
       (39), Yield Tolerance (0.02), Start and End Cycle (0), Numerical Method
       (off)
     - :doc:`../../transforms/spp`
   * - Cox-Merz
     - Exactly two datasets: an oscillation sweep and a flow curve
     - Pass Tolerance (0.10), Interpolation Points (50)
     - :doc:`../../transforms/cox_merz`
   * - LVE envelope
     - One dataset
     - Shear Rate (1 1/s), Equilibrium Modulus (0 Pa)
     - :doc:`../../transforms/lve_envelope`
   * - Prony conversion
     - One dataset
     - Number of Modes (0), Direction (``time_to_freq`` or ``freq_to_time``)
     - :doc:`../../transforms/prony_conversion`
   * - Spectrum inversion
     - One dataset
     - Method (``tikhonov`` or ``max_entropy``), Tau Grid Points (100), Data
       Source (``oscillation`` or ``relaxation``), Equilibrium Modulus (0 Pa)
     - :doc:`../../transforms/spectrum_inversion`

Several details are easy to miss:

- **Inverse FFT is the FFT transform with Direction set to inverse.** There is
  no separate IFFT entry. The inverse needs the dataset that the forward
  transform produced, because it reads the complex coefficients, sample count
  and spacing from that dataset's metadata. A forward transform with a window
  or detrending cannot be inverted back to the original samples.
- **The FFT is a spectrum, not a modulus.** The forward result is the
  frequency axis and the magnitude (peak-normalized by default) of the input
  series; it is not :math:`G'` and :math:`G''`. The form has no zero-padding
  option. Padding would only densify the grid; it would not improve the
  physical resolution.
- **Mastercurve temperatures are in kelvin** (the Reference Temperature field
  accepts 173.15 to 573.15 K), and every selected dataset must carry its
  temperature in its metadata. The shift factors come from the chosen law (WLF
  or Arrhenius) and the temperatures. The form has no field for entering
  shift factors and no overlap or multi-start setting.
- **SRFS takes the SGR parameters from the form.** The shift factors are
  calculated from the noise temperature x and the attempt time tau0 that you
  supply; they are not fitted to collapse the curves. See the
  :doc:`SRFS handbook <../../transforms/srfs>` for the metadata each sweep
  needs.
- **Cox-Merz takes a typed pair**, an oscillation sweep and a flow curve, in
  that order. Selecting two datasets of the same kind is an error.

Using Transforms
================

Basic Workflow
--------------

1. Navigate to the **Transform** page.
2. Choose a transform from the sidebar list. Single-dataset transforms act on
   the application's active dataset. Mastercurve and SRFS take the datasets
   you check in the dataset checklist. Cox-Merz has two typed slots, one for
   the oscillation sweep and one for the flow curve.
3. Configure the parameters in the auto-generated form.
4. Review the live before/after preview, which updates (debounced) as you
   change parameters. The page warns, for example, about too few points,
   non-increasing x, or datasets with different test modes.
5. Click **Apply Transform** to commit the result as a new dataset.

Chaining Transforms
-------------------

1. Apply the first transform; the result is added as a new dataset and becomes
   active.
2. Select the new dataset if it is not already active.
3. Apply the next transform, and repeat.

Check that the chain is meaningful: the output of one transform is the input
of the next, with its own units, domain and metadata.

Output
------

A transform never changes the source dataset. The result is added to the
dataset list under the id ``<transform>_out`` (``_2``, ``_3`` and so on if
that id is taken), with the source datasets recorded as its lineage and the
transform name and parameters appended to the provenance in its metadata. Transforms that also return numbers (Mastercurve and
SRFS shift factors, SPP yield stresses, the Cox-Merz comparison) report them
with the result. To export a transformed dataset, select it and use the
**Export** page.

Tips
====

- **Mastercurve**: use a sufficient temperature range, check that the material
  is thermorheologically simple, and validate the fitted WLF parameters against
  the literature.
- **FFT**: the input must be evenly spaced in time; check the Nyquist
  frequency and choose a window to reduce leakage.
- **Derivative**: smooth noisy data first, compare methods on the same data,
  and validate against a known solution. Savitzky-Golay needs an odd window
  length greater than the polynomial order.
- **SRFS**: verify the power-law scaling behavior and use consistent strain
  amplitudes.
