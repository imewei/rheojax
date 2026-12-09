Transforms API
==============

Concise reference for all built-in transforms. For workflows, diagrams, and tuning guidance
see the :doc:`/transforms/index` handbook and :doc:`/user_guide/03_advanced_topics/transforms_complete`.

FFTAnalysis
~~~~~~~~~~~

:class:`rheojax.transforms.fft_analysis.FFTAnalysis` | Handbook: :doc:`/transforms/fft`
Convert time-domain data to frequency-domain spectra with optional detrending, windowing,
and power spectral density output.

.. list-table:: Parameters
   :header-rows: 1
   :widths: 28 72

   * - Parameter (default)
     - Description
   * - ``window`` (``'hann'``)
     - Window function before FFT. Choices: ``'hann'``, ``'hamming'``, ``'blackman'``, ``'bartlett'``, ``'none'``.
   * - ``detrend`` (``True``)
     - Remove linear trend before transforming.
   * - ``return_psd`` (``False``)
     - Return power spectral density instead of magnitude.
   * - ``normalize`` (``True``)
     - Divide a magnitude spectrum by its largest bin. PSD is unaffected.

.. autoclass:: rheojax.transforms.fft_analysis.FFTAnalysis
   :members:
   :undoc-members:
   :show-inheritance:

Mastercurve
~~~~~~~~~~~

:class:`rheojax.transforms.mastercurve.Mastercurve` | Handbook: :doc:`/transforms/mastercurve`
Time-temperature superposition with WLF, Arrhenius, or manual shift factors,
optional vertical shifts, and a separate power-law intersection mode.

.. list-table:: Parameters
   :header-rows: 1
   :widths: 28 72

   * - Parameter (default)
     - Description
   * - ``reference_temp`` (``298.15`` K)
     - Target temperature in Kelvin for the mastercurve.
   * - ``method`` (``'wlf'``)
     - Shift factor model: ``'wlf'``, ``'arrhenius'``, or ``'manual'``.
   * - ``C1`` (``None``)
     - WLF constant :math:`C_1`. Material-specific, no default: supply both ``C1`` and ``C2``, fit them with ``optimize_wlf_parameters``, or use ``auto_shift=True``; ``method='wlf'`` without constants raises ``ValueError``.
   * - ``C2`` (``None``)
     - WLF constant :math:`C_2` in Kelvin (same rules as ``C1``).
   * - ``E_a`` (``None``)
     - Activation energy in J/mol for Arrhenius shifts (required when ``method='arrhenius'``).
   * - ``vertical_shift`` (``False``)
     - Apply vertical (modulus) shifting in addition to horizontal shifts.
   * - ``optimize_shifts`` (``False``)
     - Passing ``True`` raises. Call ``optimize_wlf_parameters(datasets)`` explicitly.

.. autoclass:: rheojax.transforms.mastercurve.Mastercurve
   :members:
   :undoc-members:
   :show-inheritance:

MutationNumber
~~~~~~~~~~~~~~

:class:`rheojax.transforms.mutation_number.MutationNumber` | Handbook: :doc:`/transforms/mutation_number`
Computes a plateau-subtracted moment ratio :math:`\Delta` from relaxation data.

.. list-table:: Parameters
   :header-rows: 1
   :widths: 28 72

   * - Parameter (default)
     - Description
   * - ``integration_method`` (``'trapz'``)
     - Numerical integration strategy: ``'trapz'``, ``'simpson'``, or ``'cumulative'``.
   * - ``extrapolate`` (``False``)
     - Estimate tail contributions beyond the measurement window.
   * - ``extrapolation_model`` (``'exponential'``)
     - Tail model when ``extrapolate=True``. Options: ``'exponential'`` or ``'powerlaw'``.

.. autoclass:: rheojax.transforms.mutation_number.MutationNumber
   :members:
   :undoc-members:
   :show-inheritance:

OWChirp
~~~~~~~

:class:`rheojax.transforms.owchirp.OWChirp` | Handbook: :doc:`/transforms/owchirp`
Gaussian-windowed analysis of one sampled signal, producing a magnitude
spectrum, time-frequency coefficients, and optional harmonic amplitudes.

.. list-table:: Parameters
   :header-rows: 1
   :widths: 28 72

   * - Parameter (default)
     - Description
   * - ``n_frequencies`` (``100``)
     - Number of frequency bins used in the time-frequency analysis.
   * - ``frequency_range`` (``(1e-2, 1e2)`` Hz)
     - Minimum and maximum frequencies analyzed.
   * - ``wavelet_width`` (``5.0``)
     - Width parameter controlling wavelet localization (higher = smoother).
   * - ``extract_harmonics`` (``True``)
     - Whether to compute amplitudes at integer multiples of a fixed fundamental.
   * - ``max_harmonic`` (``7``)
     - Highest harmonic order reported when ``extract_harmonics=True``.

.. autoclass:: rheojax.transforms.owchirp.OWChirp
   :members:
   :undoc-members:
   :show-inheritance:

SmoothDerivative
~~~~~~~~~~~~~~~~

:class:`rheojax.transforms.smooth_derivative.SmoothDerivative` | Handbook: :doc:`/transforms/smooth_derivative`
Numerical differentiation with Savitzky–Golay, finite differences, or an
interpolating spline, plus optional moving-average smoothing. The method
named ``total_variation`` is a finite-difference and moving-average fallback.

.. list-table:: Parameters
   :header-rows: 1
   :widths: 28 72

   * - Parameter (default)
     - Description
   * - ``method`` (``'savgol'``)
     - Differentiation algorithm: ``'savgol'``, ``'finite_diff'``, ``'spline'``, ``'total_variation'``.
   * - ``window_length`` (``11``)
     - Odd window size for Savitzky-Golay or smoothing kernels.
   * - ``polyorder`` (``3``)
     - Polynomial order for Savitzky-Golay (must be < ``window_length``).
   * - ``deriv`` (``1``)
     - Derivative order to compute (>=1).
   * - ``smooth_before`` (``False``)
     - Apply moving-average smoothing prior to differentiation.
   * - ``smooth_after`` (``False``)
     - Apply smoothing to the derivative result.
   * - ``smooth_window`` (``5``)
     - Window size for the optional smoothing passes.

.. autoclass:: rheojax.transforms.smooth_derivative.SmoothDerivative
   :members:
   :undoc-members:
   :show-inheritance:

SRFS (Strain-Rate Frequency Superposition)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`rheojax.transforms.srfs.SRFS` | Handbook: :doc:`/transforms/srfs`
Collapses flow curves at different shear rates onto a master curve, analogous to
time-temperature superposition but in the shear rate domain.

.. list-table:: Parameters
   :header-rows: 1
   :widths: 28 72

   * - Parameter (default)
     - Description
   * - ``reference_gamma_dot`` (``1.0``)
     - Reference shear rate for the master curve.
   * - ``auto_shift`` (``False``)
     - Automatically compute optimal shift factors using SGR power-law theory.

.. autoclass:: rheojax.transforms.srfs.SRFS
   :members:
   :undoc-members:
   :show-inheritance:

compute_shear_band_coexistence
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autofunction:: rheojax.transforms.srfs.compute_shear_band_coexistence

SPP Decomposer
~~~~~~~~~~~~~~

:class:`rheojax.transforms.spp_decomposer.SPPDecomposer` | Full API: :doc:`/api/spp_models`
Time-domain LAOS decomposition into cage modulus, yield stresses, power-law flow,
and nonlinearity metrics using the Sequence of Physical Processes framework.

.. autoclass:: rheojax.transforms.spp_decomposer.SPPDecomposer
   :members:
   :undoc-members:
   :show-inheritance:

spp_analyze
^^^^^^^^^^^

.. autofunction:: rheojax.transforms.spp_decomposer.spp_analyze

CoxMerz
~~~~~~~

:class:`rheojax.transforms.cox_merz.CoxMerz` | Handbook: :doc:`/transforms/cox_merz`
Validates the Cox-Merz rule by comparing complex viscosity :math:`|\eta^*(\omega)|` from oscillation data
with steady-shear viscosity η(γ̇) from flow curve data on a common grid.

.. list-table:: Parameters
   :header-rows: 1
   :widths: 28 72

   * - Parameter (default)
     - Description
   * - ``tolerance`` (``0.1``)
     - Maximum mean relative deviation for the rule to "pass" (10%).
   * - ``n_points`` (``50``)
     - Number of interpolation points on the common grid.

.. autoclass:: rheojax.transforms.cox_merz.CoxMerz
   :members:
   :undoc-members:
   :show-inheritance:

PronyConversion
~~~~~~~~~~~~~~~

:class:`rheojax.transforms.prony_conversion.PronyConversion` | Handbook: :doc:`/transforms/prony_conversion`
Converts between time-domain and frequency-domain viscoelastic representations via a
Prony series, using the fitting utilities in ``rheojax.utils.prony``.

.. list-table:: Parameters
   :header-rows: 1
   :widths: 28 72

   * - Parameter (default)
     - Description
   * - ``n_modes`` (``None``)
     - Number of Prony modes; auto-selected when ``None``.
   * - ``direction`` (``'time_to_freq'``)
     - Conversion direction: ``'time_to_freq'`` or ``'freq_to_time'``.
   * - ``omega_out`` (``None``)
     - Target frequency array for time→freq conversion.
   * - ``t_out`` (``None``)
     - Target time array for freq→time conversion.

.. autoclass:: rheojax.transforms.prony_conversion.PronyConversion
   :members:
   :undoc-members:
   :show-inheritance:

SpectrumInversion
~~~~~~~~~~~~~~~~~

:class:`rheojax.transforms.spectrum_inversion.SpectrumInversion` | Handbook: :doc:`/transforms/spectrum_inversion`
Recovers the continuous relaxation spectrum H(τ) from oscillation or relaxation data via
regularized inversion (Tikhonov with GCV on an unconstrained surrogate, or an
iterative maximum-entropy method).

.. list-table:: Parameters
   :header-rows: 1
   :widths: 28 72

   * - Parameter (default)
     - Description
   * - ``method`` (``'tikhonov'``)
     - Inversion method: ``'tikhonov'`` or ``'max_entropy'``.
   * - ``n_tau`` (``100``)
     - Number of τ points in the recovered spectrum.
   * - ``tau_range`` (``None``)
     - ``(tau_min, tau_max)``; auto-detected from data when ``None``.
   * - ``regularization`` (``None``)
     - Manual regularization parameter λ; auto-selected when ``None``.
   * - ``source`` (``'oscillation'``)
     - Input data type: ``'oscillation'`` or ``'relaxation'``.
   * - ``G_e`` (``0.0``)
     - Equilibrium modulus (Pa). Automatic estimation is unavailable.

.. autoclass:: rheojax.transforms.spectrum_inversion.SpectrumInversion
   :members:
   :undoc-members:
   :show-inheritance:

LVEEnvelope
~~~~~~~~~~~

:class:`rheojax.transforms.lve_envelope.LVEEnvelope` | Handbook: :doc:`/transforms/lve_envelope`
Computes the theoretical linear-viscoelastic startup stress envelope from Prony modes, for
comparison against experimental startup data to reveal nonlinear strain hardening/softening.

.. list-table:: Parameters
   :header-rows: 1
   :widths: 28 72

   * - Parameter (default)
     - Description
   * - ``shear_rate`` (``1.0``)
     - Applied shear rate γ̇₀ (s⁻¹).
   * - ``G_i`` (``None``)
     - Prony mode strengths (Pa); read from data metadata when ``None``.
   * - ``tau_i`` (``None``)
     - Prony relaxation times (s); read from data metadata when ``None``.
   * - ``G_e`` (``None``)
     - Equilibrium modulus (Pa). Reads metadata when present and otherwise uses zero.
   * - ``t_out`` (``None``)
     - Output time array. If omitted, uses the input time axis or a generated grid.

.. autoclass:: rheojax.transforms.lve_envelope.LVEEnvelope
   :members:
   :undoc-members:
   :show-inheritance:
