"""Signal processing chain for FMCW radar vital-sign extraction."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import optimize, signal

from config import RadarConfig


@dataclass(frozen=True)
class RateMetrics:
    """Error statistics comparing an estimated rate trajectory to ground truth."""

    mae: float
    rmse: float
    max_abs_err: float
    bias: float


@dataclass(frozen=True)
class PipelineResult:
    """Outputs from every stage of the vital-sign processing chain."""

    range_profiles: np.ndarray
    range_axis_m: np.ndarray
    slow_time_variance: np.ndarray
    selected_bin: int
    selected_range_m: float
    iq_raw: np.ndarray
    iq_centered: np.ndarray
    circle_center: complex
    circle_radius: float
    wrapped_phase_rad: np.ndarray
    unwrapped_phase_rad: np.ndarray
    displacement_mm: np.ndarray
    resp_signal_mm: np.ndarray
    heart_signal_mm: np.ndarray
    window_centers_s: np.ndarray
    est_resp_brpm: np.ndarray
    est_heart_bpm: np.ndarray


def compute_range_profile(
    beat_matrix: np.ndarray,
    range_resolution_m: float,
    n_fft: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Hann-windowed Range FFTs for each slow-time frame.

    The Hann window is normalized to unit sum so that an on-grid complex tone
    of amplitude A produces an FFT peak of magnitude A.
    """
    n_samples = beat_matrix.shape[-1]
    fft_size = n_samples if n_fft is None else n_fft

    window = np.hanning(n_samples)
    window = window / np.sum(window)
    windowed = beat_matrix * window

    range_profiles = np.fft.fft(windowed, n=fft_size, axis=-1)
    bin_spacing_m = range_resolution_m * (n_samples / fft_size)
    range_axis_m = np.arange(fft_size, dtype=np.float64) * bin_spacing_m
    return range_profiles, range_axis_m


def select_subject_range_bin(
    range_profiles: np.ndarray,
    range_axis_m: np.ndarray,
    min_range_m: float = 0.40,
    max_range_m: float = 2.50,
) -> tuple[int, np.ndarray]:
    """Automatically select the subject's range bin via complex slow-time variance.

    Static reflectors (walls, desks) may have larger mean radar cross section
    than a human chest, but their complex slow-time samples only fluctuate by
    the noise floor. In contrast, millimeter-scale chest motion modulates the
    complex phase across slow time, creating a distinct peak in complex variance:
        Var(X[:, k]) = mean_m |X[m, k] - mean_m(X[m, k])|^2
    """
    centered = range_profiles - np.mean(range_profiles, axis=0, keepdims=True)
    slow_time_variance = np.mean(np.abs(centered) ** 2, axis=0)

    valid_mask = (range_axis_m >= min_range_m) & (range_axis_m <= max_range_m)
    if not np.any(valid_mask):
        raise ValueError(
            f"No range bins fall inside [{min_range_m}, {max_range_m}] m "
            f"(available: [0, {range_axis_m[-1]:.2f}] m)."
        )

    masked_variance = np.where(valid_mask, slow_time_variance, -np.inf)
    selected_bin = int(np.argmax(masked_variance))
    return selected_bin, slow_time_variance


def fit_circle_least_squares(iq: np.ndarray) -> tuple[complex, float]:
    """Estimate IQ circle center (static DC offset) and radius via least squares.

    Why not simple mean subtraction?
    For a partial circular arc (e.g., shallow breathing or short observation),
    the arithmetic mean is pulled toward the midpoint of the arc rather than
    the circle center. Even when respiration spans > 2*pi, sinusoidal turning
    points concentrate samples near the extrema so the mean remains biased by
    r * J_0(4*pi*A_r/lambda) * exp(j*phi_0).

    Method:
    1. Closed-form Kasa algebraic fit solves 2*cx*x + 2*cy*y + c = x^2 + y^2
       via linear least squares to obtain a fast initial estimate.
    2. Bounded geometric least-squares refinement minimizes the true Euclidean
       radial residuals sqrt((x - cx)^2 + (y - cy)^2) - r, removing Kasa's
       small-radius bias on noisy partial arcs while preventing divergence at
       very low SNR.
    """
    x = np.real(iq).astype(np.float64)
    y = np.imag(iq).astype(np.float64)

    # Step 1: Kasa algebraic circle fit (exact on noiseless arcs)
    design = np.column_stack((2.0 * x, 2.0 * y, np.ones_like(x)))
    rhs = x**2 + y**2
    params, _, _, _ = np.linalg.lstsq(design, rhs, rcond=None)
    cx0, cy0, c0 = float(params[0]), float(params[1]), float(params[2])
    r0 = float(np.sqrt(max(c0 + cx0**2 + cy0**2, 1.0e-12)))

    # Step 2: Geometric least-squares refinement with conservative safety bounds
    mean_x = float(np.mean(x))
    mean_y = float(np.mean(y))
    span = float(max(np.ptp(x), np.ptp(y), 1.0e-6))
    max_offset = 10.0 * span
    max_radius = 10.0 * span

    cx_init = float(np.clip(cx0, mean_x - max_offset, mean_x + max_offset))
    cy_init = float(np.clip(cy0, mean_y - max_offset, mean_y + max_offset))
    r_init = float(np.clip(r0, 1.0e-9, max_radius))

    def residuals(p: np.ndarray) -> np.ndarray:
        return np.hypot(x - p[0], y - p[1]) - p[2]

    result = optimize.least_squares(
        residuals,
        x0=np.array([cx_init, cy_init, r_init], dtype=np.float64),
        bounds=(
            [mean_x - max_offset, mean_y - max_offset, 0.0],
            [mean_x + max_offset, mean_y + max_offset, max_radius],
        ),
        method="trf",
        max_nfev=200,
    )
    cx, cy, radius = float(result.x[0]), float(result.x[1]), float(result.x[2])
    return complex(cx, cy), radius


def remove_dc_offset(iq: np.ndarray) -> tuple[np.ndarray, complex, float]:
    """Remove static IQ DC offset using least-squares circle fitting."""
    center, radius = fit_circle_least_squares(iq)
    return iq - center, center, radius


def extract_displacement(
    iq_centered: np.ndarray,
    wavelength_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Demodulate complex slow-time IQ signal to relative chest displacement (m).

    Computes wrapped phase via atan2 in [-pi, pi], unwraps 2*pi discontinuities
    (valid when frame-to-frame |delta_phi| < pi), converts via x(t) = lambda * phi / (4*pi),
    and removes the arbitrary mean range offset.
    """
    wrapped_phase = np.arctan2(np.imag(iq_centered), np.real(iq_centered))
    unwrapped_phase = np.unwrap(wrapped_phase)
    displacement_m = unwrapped_phase * (wavelength_m / (4.0 * np.pi))
    displacement_m = displacement_m - np.mean(displacement_m)
    return wrapped_phase, unwrapped_phase, displacement_m


def phase_difference(unwrapped_phase: np.ndarray, fs_hz: float) -> np.ndarray:
    """Optional first-order phase differencing (rad/s) to suppress slow drifts.

    Differentiating the unwrapped phase suppresses low-frequency baseline drift
    and boosts higher-frequency heartbeat components relative to respiration by
    f_h / f_r, at the trade-off of amplifying high-frequency white phase noise.
    """
    return np.diff(unwrapped_phase, prepend=unwrapped_phase[0]) * fs_hz


def bandpass_filter(
    x: np.ndarray,
    fs_hz: float,
    low_hz: float,
    high_hz: float,
    order: int = 4,
) -> np.ndarray:
    """Apply a zero-phase Butterworth band-pass filter in second-order sections."""
    sos = signal.butter(order, [low_hz, high_hz], btype="bandpass", fs=fs_hz, output="sos")
    return signal.sosfiltfilt(sos, x)


def compute_amplitude_spectrum(
    x: np.ndarray,
    fs_hz: float,
    n_fft: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a zero-padded, Hann-windowed single-sided amplitude spectrum.

    Scaled by 2 / sum(window) so a pure sinusoid of amplitude A produces a
    spectral peak of height ~A in the same units as x.
    """
    x_zero_mean = x - np.mean(x)
    window = np.hanning(len(x_zero_mean))
    fft_size = max(n_fft, len(x_zero_mean))
    spec = np.fft.rfft(x_zero_mean * window, n=fft_size)
    freqs_hz = np.fft.rfftfreq(fft_size, d=1.0 / fs_hz)
    amplitude = (2.0 / np.sum(window)) * np.abs(spec)
    amplitude[0] *= 0.5
    return freqs_hz, amplitude


def parabolic_peak_interpolation(
    freqs_hz: np.ndarray,
    amplitude: np.ndarray,
    peak_idx: int,
) -> float:
    """Refine a discrete spectral peak frequency via 3-point quadratic interpolation.

    Uses log-magnitude around the peak, which closely matches the near-Gaussian
    main lobe of a Hann window and achieves sub-millihertz bias on clean tones.
    """
    if peak_idx <= 0 or peak_idx >= len(amplitude) - 1:
        return float(freqs_hz[peak_idx])

    eps = 1.0e-15
    alpha = float(np.log(max(amplitude[peak_idx - 1], eps)))
    beta = float(np.log(max(amplitude[peak_idx], eps)))
    gamma = float(np.log(max(amplitude[peak_idx + 1], eps)))

    denom = alpha - 2.0 * beta + gamma
    if abs(denom) < 1.0e-15:
        return float(freqs_hz[peak_idx])

    delta = float(np.clip(0.5 * (alpha - gamma) / denom, -0.5, 0.5))
    df_hz = float(freqs_hz[1] - freqs_hz[0])
    return float(freqs_hz[peak_idx] + delta * df_hz)


def _select_peak_frequency(
    freqs_hz: np.ndarray,
    amplitude: np.ndarray,
    band_hz: tuple[float, float],
    excluded_freqs_hz: tuple[float, ...] = (),
    guard_hz: float = 0.06,
) -> float:
    """Pick the strongest spectral peak inside band_hz outside exclusion zones."""
    band_indices = np.flatnonzero((freqs_hz >= band_hz[0]) & (freqs_hz <= band_hz[1]))
    if len(band_indices) == 0:
        raise ValueError(f"Frequency band {band_hz} Hz contains no FFT bins.")

    band_amp = amplitude[band_indices]
    local_peaks, _ = signal.find_peaks(band_amp)

    if len(local_peaks) > 0:
        candidate_indices = band_indices[local_peaks]
    else:
        candidate_indices = np.array([band_indices[int(np.argmax(band_amp))]], dtype=int)

    if excluded_freqs_hz:
        non_harmonic = [
            int(idx)
            for idx in candidate_indices
            if all(abs(freqs_hz[idx] - ex_f) > guard_hz for ex_f in excluded_freqs_hz)
        ]
        if non_harmonic:
            best_idx = max(non_harmonic, key=lambda idx: float(amplitude[idx]))
            return parabolic_peak_interpolation(freqs_hz, amplitude, best_idx)

        # Fallback: evaluate all bins outside exclusion zones before giving up
        allowed_bins = [
            int(idx)
            for idx in band_indices
            if all(abs(freqs_hz[idx] - ex_f) > guard_hz for ex_f in excluded_freqs_hz)
        ]
        if allowed_bins:
            best_idx = max(allowed_bins, key=lambda idx: float(amplitude[idx]))
            return parabolic_peak_interpolation(freqs_hz, amplitude, best_idx)

    best_idx = int(candidate_indices[int(np.argmax(amplitude[candidate_indices]))])
    return parabolic_peak_interpolation(freqs_hz, amplitude, best_idx)


def estimate_window_rates(
    resp_win: np.ndarray,
    heart_win: np.ndarray,
    fs_hz: float,
    resp_band_hz: tuple[float, float] = (0.10, 0.60),
    heart_band_hz: tuple[float, float] = (0.80, 2.50),
    n_fft: int = 4096,
    harmonic_orders: tuple[int, ...] = (2, 3, 4),
    harmonic_guard_hz: float = 0.06,
    reject_harmonics: bool = True,
) -> tuple[float, float]:
    """Estimate respiration rate (brpm) and heart rate (bpm) on one time window.

    Harmonic rejection:
    Because breathing is non-sinusoidal and an order of magnitude stronger than
    the heartbeat (~4.5 mm vs ~0.2 mm), respiration harmonics k * f_r (k = 2, 3, 4)
    often spill into the 0.8-2.5 Hz heart band with amplitudes rivaling or
    exceeding the heartbeat. We therefore estimate f_r first and reject candidate
    heart-band peaks within +/- harmonic_guard_hz of k * f_r (for k in harmonic_orders),
    then select the strongest remaining peak.
    """
    resp_freqs, resp_amp = compute_amplitude_spectrum(resp_win, fs_hz=fs_hz, n_fft=n_fft)
    resp_hz = _select_peak_frequency(resp_freqs, resp_amp, band_hz=resp_band_hz)

    heart_freqs, heart_amp = compute_amplitude_spectrum(heart_win, fs_hz=fs_hz, n_fft=n_fft)
    excluded = tuple(k * resp_hz for k in harmonic_orders) if reject_harmonics else ()
    heart_hz = _select_peak_frequency(
        heart_freqs,
        heart_amp,
        band_hz=heart_band_hz,
        excluded_freqs_hz=excluded,
        guard_hz=harmonic_guard_hz,
    )
    return resp_hz * 60.0, heart_hz * 60.0


def estimate_rates_sliding_window(
    resp_sig: np.ndarray,
    heart_sig: np.ndarray,
    cfg: RadarConfig,
    reject_harmonics: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate respiration and heart rates over sliding windows."""
    fs = cfg.frame_rate_hz
    win_samples = int(round(cfg.window_s * fs))
    step_samples = int(round(cfg.step_s * fs))
    n_samples = len(resp_sig)

    starts = np.arange(0, n_samples - win_samples + 1, step_samples, dtype=int)
    window_centers_s = np.empty(len(starts), dtype=np.float64)
    resp_brpm = np.empty(len(starts), dtype=np.float64)
    heart_bpm = np.empty(len(starts), dtype=np.float64)

    for i, start in enumerate(starts):
        end = start + win_samples
        window_centers_s[i] = (start + 0.5 * (win_samples - 1)) / fs
        resp_brpm[i], heart_bpm[i] = estimate_window_rates(
            resp_win=resp_sig[start:end],
            heart_win=heart_sig[start:end],
            fs_hz=fs,
            resp_band_hz=cfg.resp_band_hz,
            heart_band_hz=cfg.heart_band_hz,
            n_fft=cfg.spectrum_n_fft,
            harmonic_orders=cfg.harmonic_orders,
            harmonic_guard_hz=cfg.harmonic_guard_hz,
            reject_harmonics=reject_harmonics,
        )

    return window_centers_s, resp_brpm, heart_bpm


def compute_rate_metrics(est_rate: np.ndarray, true_rate: np.ndarray) -> RateMetrics:
    """Compute MAE, RMSE, max absolute error, and bias between rate trajectories."""
    err = est_rate - true_rate
    abs_err = np.abs(err)
    return RateMetrics(
        mae=float(np.mean(abs_err)),
        rmse=float(np.sqrt(np.mean(err**2))),
        max_abs_err=float(np.max(abs_err)),
        bias=float(np.mean(err)),
    )


def run_processing_pipeline(
    beat_matrix: np.ndarray,
    cfg: RadarConfig,
    reject_harmonics: bool = True,
) -> PipelineResult:
    """Run the complete vital-sign extraction pipeline on an FMCW beat matrix."""
    range_profiles, range_axis_m = compute_range_profile(
        beat_matrix=beat_matrix,
        range_resolution_m=cfg.range_resolution_m,
    )
    selected_bin, slow_time_var = select_subject_range_bin(
        range_profiles=range_profiles,
        range_axis_m=range_axis_m,
        min_range_m=cfg.range_search_min_m,
        max_range_m=cfg.range_search_max_m,
    )
    iq_raw = range_profiles[:, selected_bin]
    iq_centered, center, radius = remove_dc_offset(iq_raw)

    wrapped_phase, unwrapped_phase, displacement_m = extract_displacement(
        iq_centered=iq_centered,
        wavelength_m=cfg.wavelength_m,
    )
    displacement_mm = displacement_m * 1.0e3

    resp_signal_mm = bandpass_filter(
        displacement_mm,
        fs_hz=cfg.frame_rate_hz,
        low_hz=cfg.resp_band_hz[0],
        high_hz=cfg.resp_band_hz[1],
        order=cfg.filter_order,
    )
    heart_signal_mm = bandpass_filter(
        displacement_mm,
        fs_hz=cfg.frame_rate_hz,
        low_hz=cfg.heart_band_hz[0],
        high_hz=cfg.heart_band_hz[1],
        order=cfg.filter_order,
    )

    window_centers_s, est_resp_brpm, est_heart_bpm = estimate_rates_sliding_window(
        resp_sig=resp_signal_mm,
        heart_sig=heart_signal_mm,
        cfg=cfg,
        reject_harmonics=reject_harmonics,
    )

    return PipelineResult(
        range_profiles=range_profiles,
        range_axis_m=range_axis_m,
        slow_time_variance=slow_time_var,
        selected_bin=selected_bin,
        selected_range_m=float(range_axis_m[selected_bin]),
        iq_raw=iq_raw,
        iq_centered=iq_centered,
        circle_center=center,
        circle_radius=radius,
        wrapped_phase_rad=wrapped_phase,
        unwrapped_phase_rad=unwrapped_phase,
        displacement_mm=displacement_mm,
        resp_signal_mm=resp_signal_mm,
        heart_signal_mm=heart_signal_mm,
        window_centers_s=window_centers_s,
        est_resp_brpm=est_resp_brpm,
        est_heart_bpm=est_heart_bpm,
    )
