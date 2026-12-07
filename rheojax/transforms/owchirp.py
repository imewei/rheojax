"""Optimally Windowed Chirp (OWChirp) transform for LAOS analysis.

This module implements the OWChirp transform for analyzing Large Amplitude
Oscillatory Shear (LAOS) data, providing time-frequency analysis and nonlinear
viscoelastic parameter extraction.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from rheojax.core.base import BaseTransform
from rheojax.core.inventory import TransformType
from rheojax.core.jax_config import safe_import_jax
from rheojax.core.registry import TransformRegistry
from rheojax.logging import get_logger

# Safe JAX import (enforces float64)
jax, jnp = safe_import_jax()

# Runtime Array class for isinstance checks
_JaxArray = jax.Array

if TYPE_CHECKING:
    from jax import Array

    from rheojax.core.data import RheoData
else:
    Array = _JaxArray

# Module logger
logger = get_logger(__name__)

# frequency_range is documented/assumed to be in Hz, so the wavelet math
# (omega = 2*pi*frequency, chirp = exp(i*omega*t)) requires t in seconds.
_TIME_UNITS_TO_SECONDS = {
    "s": 1.0,
    "sec": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "ms": 1e-3,
    "millisecond": 1e-3,
    "milliseconds": 1e-3,
    "us": 1e-6,
    "microsecond": 1e-6,
    "microseconds": 1e-6,
    "min": 60.0,
    "minute": 60.0,
    "minutes": 60.0,
    "h": 3600.0,
    "hr": 3600.0,
    "hour": 3600.0,
    "hours": 3600.0,
}


def _time_to_seconds(t: Array, x_units: str | None) -> Array:
    """Convert a time array to seconds so it matches the Hz-valued
    frequency_range used by the chirp wavelet's omega*t exponent.

    Unrecognized (or missing) x_units are assumed to already be seconds,
    matching this transform's prior, always-seconds behavior.
    """
    if not x_units:
        return t
    unit_key = x_units.strip().lower()
    factor = _TIME_UNITS_TO_SECONDS.get(unit_key)
    if factor is None:
        logger.warning(
            "Unrecognized x_units for OWChirp; assuming seconds",
            x_units=x_units,
        )
        return t
    return t * factor


@TransformRegistry.register("owchirp", type=TransformType.ANALYSIS)
class OWChirp(BaseTransform):
    """Optimally Windowed Chirp transform for LAOS data analysis.

    The OWChirp transform uses chirp wavelets to perform time-frequency
    analysis of Large Amplitude Oscillatory Shear (LAOS) data, extracting
    nonlinear viscoelastic parameters and higher harmonics.

    This is particularly useful for:
    - Analyzing frequency-dependent nonlinear response
    - Extracting time-varying moduli during LAOS
    - Identifying structural changes during oscillatory deformation
    - Higher harmonic analysis (3rd, 5th, 7th harmonics)

    The transform uses a Morlet-like chirp wavelet that is optimally windowed
    to balance time and frequency resolution.

    Parameters
    ----------
    n_frequencies : int, default=100
        Number of frequency points for analysis
    frequency_range : tuple, default=(1e-2, 1e2)
        Frequency range (f_min, f_max) in Hz
    wavelet_width : float, default=5.0
        Width parameter for wavelet (controls time-frequency resolution)
    extract_harmonics : bool, default=True
        Whether to extract higher harmonics (3ω, 5ω, etc.)
    max_harmonic : int, default=7
        Maximum harmonic to extract (odd harmonics only)

    Examples
    --------
    Basic usage:

    >>> from rheojax.core.data import RheoData
    >>> from rheojax.transforms.owchirp import OWChirp
    >>>
    >>> # LAOS stress response data
    >>> t = jnp.linspace(0, 100, 10000)
    >>> omega = 1.0  # rad/s
    >>> # Nonlinear stress: includes 3rd harmonic
    >>> stress = jnp.sin(omega * t) + 0.2 * jnp.sin(3 * omega * t)
    >>> data = RheoData(x=t, y=stress, domain='time',
    ...                 metadata={'test_mode': 'oscillation'})
    >>>
    >>> # Apply OWChirp transform
    >>> owchirp = OWChirp(n_frequencies=50, extract_harmonics=True)
    >>> spectrum = owchirp.transform(data)
    >>>
    >>> # Extract nonlinear parameters
    >>> harmonics = owchirp.get_harmonics(data)
    """

    def __init__(
        self,
        n_frequencies: int = 100,
        frequency_range: tuple[float, float] = (1e-2, 1e2),
        wavelet_width: float = 5.0,
        extract_harmonics: bool = True,
        max_harmonic: int = 7,
    ):
        """Initialize OWChirp transform.

        Parameters
        ----------
        n_frequencies : int
            Number of frequency points
        frequency_range : tuple
            (f_min, f_max) in Hz
        wavelet_width : float
            Wavelet width parameter
        extract_harmonics : bool
            Extract higher harmonics
        max_harmonic : int
            Maximum harmonic order
        """
        super().__init__()
        if frequency_range[0] <= 0:
            raise ValueError(
                f"frequency_range[0] (lower bound) must be > 0, got "
                f"{frequency_range[0]}. A zero or negative lower bound makes "
                "log10(f_min) undefined for the log-spaced frequency array."
            )
        self.n_frequencies = n_frequencies
        self.frequency_range = frequency_range
        self.wavelet_width = wavelet_width
        self.extract_harmonics = extract_harmonics
        self.max_harmonic = max_harmonic

    def _chirp_wavelet(
        self, t: Array, t_center: float, frequency: float | Array, width: float
    ) -> Array:
        """Generate chirp wavelet at given frequency.

        The chirp wavelet is a Morlet-like wavelet with a Gaussian envelope:
            ψ(t) = exp(-((t-t_c)/σ)²) * exp(2πi*f*t)

        Parameters
        ----------
        t : Array
            Time array
        t_center : float
            Center time of wavelet
        frequency : float
            Frequency in Hz
        width : float
            Width parameter (controls localization)

        Returns
        -------
        Array
            Complex wavelet coefficients
        """
        # R7-OWC-001: Guard against frequency=0 to prevent division by zero
        # in sigma computation. Use a small epsilon floor.
        freq_safe = jnp.maximum(frequency, 1e-30)

        # Gaussian envelope width
        sigma = width / (2.0 * jnp.pi * freq_safe)

        # Gaussian envelope, normalized by 1/sigma so that equal-amplitude
        # sinusoids at different frequencies produce equal-magnitude wavelet
        # coefficients. Without this, the envelope's integrated energy scales
        # as sigma (~1/frequency), biasing low frequencies to dominate.
        envelope = jnp.exp(-0.5 * (((t - t_center) / sigma) ** 2)) / sigma

        # Complex exponential (chirp)
        omega = 2.0 * jnp.pi * frequency
        chirp = jnp.exp(1j * omega * t)

        return envelope * chirp

    def _wavelet_transform(self, t: Array, signal: Array, frequencies: Array) -> Array:
        """Compute wavelet transform of signal.

        Uses vectorized JAX operations (vmap) instead of nested Python loops
        for O(n_freqs * n_times) computation without Python-level overhead.

        Parameters
        ----------
        t : Array
            Time array
        signal : Array
            Input signal
        frequencies : Array
            Frequency array

        Returns
        -------
        Array
            Wavelet coefficients (n_frequencies, n_times)
        """
        # TRANS-001: Compute dt once (invariant to freq, t_center)
        # R11-OWC-003: Use median dt for robustness to non-uniform sampling.
        # Warn if spacing is non-uniform (>5% variation) — reduces CWT accuracy.
        if len(t) > 1:
            dt_arr = jnp.diff(t)
            _dt_med = float(jnp.median(dt_arr))
            _dt_std = float(jnp.std(dt_arr))
            if _dt_med > 0 and (_dt_std / _dt_med) > 0.05:
                import warnings as _warnings

                _warnings.warn(
                    f"OWChirp (vmap path): non-uniform time spacing detected "
                    f"(std/median = {_dt_std / _dt_med:.2f}). "
                    "Results may be inaccurate.",
                    UserWarning,
                    stacklevel=2,
                )
        dt = jnp.where(len(t) > 1, jnp.median(jnp.diff(t)), 1.0)

        # Vectorize over (freq, t_center) pairs using vmap
        def compute_coeff(freq, t_center):
            wavelet = self._chirp_wavelet(t, t_center, freq, self.wavelet_width)
            return jnp.sum(signal * jnp.conj(wavelet)) * dt

        # vmap over t_center (inner), then over freq (outer)
        compute_row = jax.vmap(compute_coeff, in_axes=(None, 0))  # over t_centers
        compute_all = jax.vmap(compute_row, in_axes=(0, None))  # over freqs

        coefficients = compute_all(jnp.asarray(frequencies), t)
        return coefficients

    def _optimized_wavelet_transform(
        self, t: Array, signal: Array, frequencies: Array
    ) -> Array:
        """Optimized wavelet transform using FFT convolution.

        This is much faster than the direct method for long signals.

        Parameters
        ----------
        t : Array
            Time array
        signal : Array
            Input signal
        frequencies : Array
            Frequency array

        Returns
        -------
        Array
            Wavelet coefficients
        """
        if len(t) < 2:
            raise ValueError("Wavelet transform requires at least 2 time points")
        dt_arr = jnp.diff(t)
        dt = float(jnp.median(dt_arr))
        # R11-OWC-001: Use median dt for robustness to non-uniform sampling.
        # Warn when spacing varies more than 5% — non-uniform dt reduces CWT accuracy.
        dt_std = float(jnp.std(dt_arr))
        if dt > 0 and (dt_std / dt) > 0.05:
            import warnings as _warnings

            _warnings.warn(
                f"OWChirp: non-uniform time spacing detected "
                f"(std/median = {dt_std / dt:.2f}). "
                "FFT-based CWT assumes uniform dt — results may be inaccurate. "
                "Interpolate to a uniform grid before transforming.",
                UserWarning,
                stacklevel=2,
            )

        # R10-OWC-002: Zero-pad to 2× length for linear (non-circular) correlation.
        # The FFT-based cross-correlation is circular by default; zero-padding to at
        # least 2N prevents wrap-around aliasing in the time domain.
        n_orig = len(t)
        n_pad = 2 * n_orig

        # TR-01: Vectorized batched FFT — replaces the Python for-loop over
        # frequencies (which issued 200 sequential FFT calls) with 3 batched
        # operations: one fft on the wavelet matrix, one pointwise multiply, one
        # ifft.  Shape legend: F = n_frequencies, N = n_orig, P = n_pad.

        # Build wavelet matrix (F, P) — one FFT-ready kernel per frequency.
        # vmap over frequencies.
        def _make_wavelet_row(freq: Array) -> Array:
            """Return an FFT-ready wavelet kernel for one frequency (shape: (n_pad,)).

            Built on a lag array symmetric about zero (independent of the
            signal's absolute time origin, unlike using `t` directly), so the
            Gaussian envelope is not clipped to a causal, one-sided half.
            ifftshift then rotates the zero-lag peak from the middle of the
            array to index 0, which is the layout FFT-based circular
            cross-correlation requires so that output index k corresponds to
            the wavelet centered at t[k].
            """
            tau = (jnp.arange(n_pad) - n_pad // 2) * dt
            wavelet = self._chirp_wavelet(tau, 0.0, freq, self.wavelet_width)
            return jnp.fft.ifftshift(wavelet)

        # wavelet_matrix: (F, P)
        wavelet_matrix = jax.vmap(_make_wavelet_row)(jnp.asarray(frequencies))

        # Single batched FFT of all wavelets: (F, P)
        wavelet_fft_matrix = jnp.fft.fft(wavelet_matrix, axis=-1)

        # Signal: pad once and FFT once → (P,)
        signal_padded = jnp.pad(signal, (0, n_pad - n_orig))
        signal_fft = jnp.fft.fft(signal_padded)  # (P,)

        # Cross-correlation in frequency domain; broadcast signal_fft over F axis.
        # signal_fft[None, :] is (1, P); result is (F, P).
        conv_fft = signal_fft[None, :] * jnp.conj(wavelet_fft_matrix)

        # Single batched IFFT: (F, P) → trim to (F, N)
        conv_full = jnp.fft.ifft(conv_fft, axis=-1)
        conv_trimmed = conv_full[:, :n_orig]  # (F, N)

        # No extra per-frequency scale needed here: the wavelet's own 1/sigma
        # envelope normalization (see _chirp_wavelet) already makes
        # equal-amplitude sinusoids report equal magnitude across frequencies.
        return conv_trimmed * dt

    def _transform(self, data: RheoData) -> RheoData:
        """Apply OWChirp transform to LAOS data.

        Parameters
        ----------
        data : RheoData
            Time-domain LAOS data (stress or strain)

        Returns
        -------
        RheoData
            Time-frequency spectrum

        Raises
        ------
        ValueError
            If data is not time-domain
        """
        from rheojax.core.data import RheoData

        logger.info(
            "Starting OWChirp transform",
            n_frequencies=self.n_frequencies,
            frequency_range=self.frequency_range,
            wavelet_width=self.wavelet_width,
            extract_harmonics=self.extract_harmonics,
        )

        # Validate domain
        if data.domain != "time":
            logger.error(
                "Invalid domain for OWChirp",
                expected="time",
                got=data.domain,
            )
            raise ValueError("OWChirp requires time-domain data")

        # Get time and signal
        t = data.x
        signal = data.y

        logger.debug(
            "Input data extracted",
            data_points=len(t),  # type: ignore[arg-type]
            domain=data.domain,
        )

        # Convert to JAX arrays
        if not isinstance(t, Array):
            t = jnp.array(t)
        if not isinstance(signal, Array):
            signal = jnp.array(signal)

        # frequency_range is in Hz; convert t to seconds to match.
        t = _time_to_seconds(t, data.x_units)

        # Handle complex data
        if jnp.iscomplexobj(signal):
            logger.debug("Converting complex signal to real part")
            signal = jnp.real(signal)

        # R11-OWC-002: Remove DC offset to prevent spurious low-frequency peak
        signal = signal - jnp.mean(signal)

        # Generate frequency array (log-spaced)
        logger.debug(
            "Generating frequency array",
            f_min=self.frequency_range[0],
            f_max=self.frequency_range[1],
            n_frequencies=self.n_frequencies,
        )
        frequencies = jnp.logspace(
            jnp.log10(self.frequency_range[0]),
            jnp.log10(self.frequency_range[1]),
            self.n_frequencies,
        )

        # Compute wavelet transform (use optimized FFT method)
        logger.debug("Computing optimized wavelet transform using FFT convolution")
        coefficients = self._optimized_wavelet_transform(t, signal, frequencies)

        # Compute magnitude spectrum (average over time)
        # R8-OWC-001: averaging over time axis discards time-localization information;
        # for time-resolved analysis, use the full 2D coefficients array directly.
        logger.debug("Computing magnitude spectrum")
        logger.info(
            "Wavelet coefficients averaged over time axis. "
            "For time-resolved analysis, use the raw coefficients from "
            "_optimized_wavelet_transform() before averaging."
        )
        spectrum = jnp.mean(jnp.abs(coefficients), axis=1)

        # Create metadata
        new_metadata = (data.metadata or {}).copy()
        new_metadata.update(
            {
                "transform": "owchirp",
                "wavelet_width": self.wavelet_width,
                "n_frequencies": self.n_frequencies,
                "frequency_range": self.frequency_range,
                # R9-OWC-001: Only the time-averaged spectrum is returned by
                # _transform(). The full 2D map requires get_time_frequency_map().
                "time_frequency_map": False,
            }
        )

        logger.info(
            "OWChirp transform completed",
            output_frequencies=len(frequencies),
            spectrum_shape=spectrum.shape,
        )

        # Return frequency-domain data (averaged)
        return RheoData(
            x=frequencies,
            y=spectrum,
            x_units="Hz",
            y_units="magnitude",
            domain="frequency",
            metadata=new_metadata,
            validate=False,
        )

    def get_time_frequency_map(self, data: RheoData) -> tuple[Array, Array, Array]:
        """Get full time-frequency map (spectrogram).

        Parameters
        ----------
        data : RheoData
            Time-domain LAOS data

        Returns
        -------
        times : Array
            Time array
        frequencies : Array
            Frequency array
        coefficients : Array
            Complex wavelet coefficients (n_frequencies, n_times)
        """
        # Get time and signal
        t = data.x
        signal = data.y

        # Convert to JAX arrays
        if not isinstance(t, Array):
            t = jnp.array(t)
        if not isinstance(signal, Array):
            signal = jnp.array(signal)

        # Handle complex
        if jnp.iscomplexobj(signal):
            signal = jnp.real(signal)

        # R11-OWC-002: Remove DC offset to prevent spurious low-frequency peak
        signal = signal - jnp.mean(signal)

        # frequency_range is in Hz; convert to seconds for the wavelet math,
        # but return the original t so it lines up with the caller's data.
        t_seconds = _time_to_seconds(t, data.x_units)

        # Generate frequencies
        frequencies = jnp.logspace(
            jnp.log10(self.frequency_range[0]),
            jnp.log10(self.frequency_range[1]),
            self.n_frequencies,
        )

        # Compute wavelet transform
        coefficients = self._optimized_wavelet_transform(t_seconds, signal, frequencies)

        return t, frequencies, coefficients

    def get_harmonics(
        self, data: RheoData, fundamental_freq: float | None = None
    ) -> dict:
        """Extract harmonic content from LAOS data.

        Each harmonic is estimated coherently: a joint least-squares fit of a
        constant plus sinusoids at every integer multiple of the fundamental, up
        to ``max_harmonic``, over the whole record.

        Parameters
        ----------
        data : RheoData
            Time-domain LAOS data
        fundamental_freq : float, optional
            Fundamental (driving) frequency in Hz. It is used as given, so it
            must be accurate to well within 1/(record length). If None, the
            wavelet-spectrum peak is refined against the signal.

        Returns
        -------
        dict
            Dictionary with harmonic amplitudes, in the units of the signal; 0.0
            for a harmonic outside ``frequency_range`` or not resolvable below
            the Nyquist frequency::

                {'fundamental': (freq, amplitude),
                 'third': (3*freq, amplitude),
                 'fifth': (5*freq, amplitude),
                 ...}

        Raises
        ------
        ValueError
            If data is not time-domain or is shorter than one period.
        """
        logger.info(
            "Extracting harmonics",
            fundamental_freq=fundamental_freq,
            max_harmonic=self.max_harmonic,
        )

        if data.domain != "time":
            raise ValueError("OWChirp requires time-domain data")
        t = np.asarray(_time_to_seconds(jnp.asarray(data.x), data.x_units))
        signal = np.real(np.asarray(data.y))
        # The Nyquist and period checks below assume increasing time.
        order = np.argsort(t, kind="stable")
        t, signal = t[order], signal[order]

        low, high = sorted(self.frequency_range)
        # Round-off at each edge's own scale, e.g. 3 * 0.1 > 0.3.
        low_tol, high_tol = 1e-9 * abs(low), 1e-9 * abs(high)

        # Find fundamental frequency if not provided
        if fundamental_freq is None:
            # A fitted frequency misses a band edge by more than round-off.
            low_tol = high_tol = 0.01 / float(np.ptp(t))
            logger.debug("Auto-detecting fundamental frequency from FFT peak")
            from rheojax.core.data import RheoData

            freq_data = self.transform(
                RheoData(x=t, y=signal, domain="time", x_units="s")
            )
            freqs = np.asarray(freq_data.x)
            spectrum = np.asarray(freq_data.y)
            # Wavelets above Nyquist only see aliases of the drive.
            resolved = freqs < 0.5 / float(np.median(np.diff(t)))
            freqs, spectrum = freqs[resolved], spectrum[resolved]
            # Find peak in spectrum
            from scipy.signal import find_peaks

            # Use lower prominence threshold (1% of max) to detect peaks more reliably
            peaks, properties = find_peaks(spectrum, prominence=0.01 * np.max(spectrum))

            if len(peaks) == 0:
                # Fallback: use the frequency with maximum amplitude
                logger.debug(
                    "No peaks detected with prominence threshold, using max amplitude"
                )
                max_idx = np.argmax(spectrum)
                fundamental_freq = float(freqs[max_idx])
                logger.debug(
                    "Fundamental frequency from max amplitude",
                    fundamental_freq=fundamental_freq,
                )
            else:
                # Fundamental is typically the strongest peak
                strongest_peak = peaks[np.argmax(spectrum[peaks])]
                fundamental_freq = float(freqs[strongest_peak])
                logger.debug(
                    "Fundamental frequency detected",
                    fundamental_freq=fundamental_freq,
                    n_peaks_found=len(peaks),
                )

            # Search between the neighbouring grid points: the grid may be coarse.
            coarse = fundamental_freq
            below, above = freqs[freqs < coarse], freqs[freqs > coarse]
            fundamental_freq = self._refine_frequency(
                t,
                signal,
                min(0.9 * coarse, below.max()) if below.size else 0.9 * coarse,
                max(1.1 * coarse, above.min()) if above.size else 1.1 * coarse,
            )

        amplitudes = self._fit_harmonics(t, signal, fundamental_freq)

        def amplitude_of(n: int) -> float:
            in_band = low - low_tol <= n * fundamental_freq <= high + high_tol
            return amplitudes.get(n, 0.0) if in_band else 0.0

        # Extract harmonics
        harmonics = {}
        harmonics["fundamental"] = (fundamental_freq, amplitude_of(1))

        if self.extract_harmonics:
            logger.debug(
                "Extracting odd harmonics",
                max_harmonic=self.max_harmonic,
            )
            # Extract odd harmonics up to max_harmonic
            for n in range(3, self.max_harmonic + 1, 2):
                harmonic_freq = n * fundamental_freq

                harmonic_name = {3: "third", 5: "fifth", 7: "seventh", 9: "ninth"}
                key = harmonic_name.get(n, f"harmonic_{n}")
                harmonics[key] = (harmonic_freq, amplitude_of(n))

        logger.info(
            "Harmonic extraction completed",
            n_harmonics=len(harmonics),
            fundamental_freq=fundamental_freq,
        )

        return harmonics

    @staticmethod
    def _harmonic_design(t: np.ndarray, f0: float, orders: range) -> np.ndarray:
        """Columns [1, cos(n θ)..., sin(n θ)...] with θ = 2π f0 (t − t[0])."""
        phase = 2.0 * np.pi * f0 * np.outer(t - t[0], np.asarray(orders))
        return np.column_stack([np.ones_like(t), np.cos(phase), np.sin(phase)])

    def _refine_frequency(
        self, t: np.ndarray, signal: np.ndarray, low: float, high: float
    ) -> float:
        """Least-squares fundamental frequency within [low, high]."""
        from scipy.optimize import minimize_scalar

        def misfit(f0: float) -> float:
            design = self._harmonic_design(t, f0, range(1, 2))
            coef = np.linalg.lstsq(design, signal, rcond=None)[0]
            return float(np.sum((signal - design @ coef) ** 2))

        # Step well inside the 1/duration main lobe.
        step = 0.25 / float(np.ptp(t))
        grid = np.arange(low, high + step, step)
        best = float(grid[np.argmin([misfit(f) for f in grid])])

        # Then with all harmonics, so they do not bias the fundamental.
        def full_misfit(f0: float) -> float:
            design = self._harmonic_design(t, f0, self._resolvable_orders(t, f0))
            coef = np.linalg.lstsq(design, signal, rcond=None)[0]
            return float(np.sum((signal - design @ coef) ** 2))

        result = minimize_scalar(
            full_misfit,
            bounds=(best - step, best + step),
            method="bounded",
            options={"xatol": 1e-10 * best},
        )
        return float(result.x)

    def _resolvable_orders(self, t: np.ndarray, f0: float) -> range:
        """Harmonic orders up to ``max_harmonic`` that lie below Nyquist."""
        dt = float(np.median(np.diff(t)))
        limit = 0.5 / dt - 0.5 / float(np.ptp(t))
        return range(1, min(max(self.max_harmonic, 1), int(limit / f0)) + 1)

    def _fit_harmonics(
        self, t: np.ndarray, signal: np.ndarray, f0: float
    ) -> dict[int, float]:
        """Amplitude of each resolvable harmonic order of ``f0``."""
        record = float(np.ptp(t) + np.median(np.diff(t)))
        if not record * f0 >= 1.0 - 1e-9:
            raise ValueError(
                f"Harmonic estimation needs at least one full period: the record "
                f"holds {record * f0:.3g} periods of {f0:.4g} Hz."
            )
        orders = self._resolvable_orders(t, f0)
        design = self._harmonic_design(t, f0, orders)
        coef = np.linalg.lstsq(design, signal, rcond=None)[0]
        cos, sin = np.split(coef[1:], 2)
        return {n: float(a) for n, a in zip(orders, np.hypot(cos, sin), strict=True)}


__all__ = ["OWChirp"]
