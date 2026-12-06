"""Synthetic 60 GHz FMCW radar simulator for contactless vital signs."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from config import RadarConfig, SPEED_OF_LIGHT_MPS


@dataclass(frozen=True)
class SimulationResult:
    """Container for simulated FMCW beat signals and ground-truth waveforms."""

    time_s: np.ndarray
    beat_matrix: np.ndarray  # complex128, shape (n_frames, samples_per_chirp)
    static_beat_frame: np.ndarray  # complex128, shape (samples_per_chirp,)
    true_displacement_mm: np.ndarray
    true_resp_displacement_mm: np.ndarray
    true_heart_displacement_mm: np.ndarray
    true_resp_brpm: np.ndarray
    true_heart_bpm: np.ndarray
    expected_bin_noise_std: float


def _linear_modulated_phase(
    time_s: np.ndarray,
    f_start_hz: float,
    f_end_hz: float,
    duration_s: float,
    mod_amp_hz: float = 0.0,
    mod_period_s: float = 1.0,
    initial_phase_rad: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact instantaneous frequency and integrated phase for a smooth drift.

    f(t) = f_start + (f_end - f_start) * (t / T) + mod_amp * sin(2*pi*t / P)
    phi(t) = 2*pi * integral_0^t f(tau) dtau + phi_0
    """
    slope = (f_end_hz - f_start_hz) / duration_s
    if mod_amp_hz != 0.0:
        omega_m = 2.0 * np.pi / mod_period_s
        inst_freq_hz = f_start_hz + slope * time_s + mod_amp_hz * np.sin(omega_m * time_s)
        integral_cycles = (
            f_start_hz * time_s
            + 0.5 * slope * time_s**2
            + (mod_amp_hz / omega_m) * (1.0 - np.cos(omega_m * time_s))
        )
    else:
        inst_freq_hz = f_start_hz + slope * time_s
        integral_cycles = f_start_hz * time_s + 0.5 * slope * time_s**2

    phase_rad = 2.0 * np.pi * integral_cycles + initial_phase_rad
    return inst_freq_hz, phase_rad


def generate_chest_displacement(
    cfg: RadarConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate ground-truth respiration, heartbeat, and total chest displacement."""
    time_s = np.arange(cfg.n_frames, dtype=np.float64) / cfg.frame_rate_hz

    # Respiration: slightly non-sinusoidal chest motion (fundamental + 2nd & 3rd harmonics).
    # The 3rd harmonic falls inside the 0.8-2.5 Hz heart band, replicating a classic
    # vital-sign radar interference mechanism.
    resp_freq_hz, resp_phase = _linear_modulated_phase(
        time_s=time_s,
        f_start_hz=cfg.resp_freq_start_hz,
        f_end_hz=cfg.resp_freq_end_hz,
        duration_s=cfg.duration_s,
        initial_phase_rad=cfg.resp_phase_rad,
    )
    resp_mm = (
        cfg.resp_amp_mm * np.sin(resp_phase)
        + cfg.resp_harmonic2_mm * np.sin(2.0 * resp_phase + 0.4)
        + cfg.resp_harmonic3_mm * np.sin(3.0 * resp_phase - 0.3)
    )

    # Heartbeat: slowly drifting rate with low-frequency heart-rate variability (HRV)
    heart_freq_hz, heart_phase = _linear_modulated_phase(
        time_s=time_s,
        f_start_hz=cfg.heart_bpm_start / 60.0,
        f_end_hz=cfg.heart_bpm_end / 60.0,
        duration_s=cfg.duration_s,
        mod_amp_hz=cfg.heart_hrv_amp_bpm / 60.0,
        mod_period_s=cfg.heart_hrv_period_s,
        initial_phase_rad=cfg.heart_phase_rad,
    )
    heart_mm = cfg.heart_amp_mm * np.sin(heart_phase)

    micro_noise_mm = (
        rng.normal(0.0, cfg.displacement_noise_mm, size=cfg.n_frames)
        if cfg.displacement_noise_mm > 0.0
        else np.zeros(cfg.n_frames, dtype=np.float64)
    )
    total_mm = resp_mm + heart_mm + micro_noise_mm

    return (
        time_s,
        total_mm,
        resp_mm,
        heart_mm,
        resp_freq_hz * 60.0,
        heart_freq_hz * 60.0,
    )


def _fmcw_target_beat(
    ranges_m: np.ndarray,
    amplitude: complex,
    cfg: RadarConfig,
    fast_time_centered_s: np.ndarray,
) -> np.ndarray:
    """Synthesize the complex baseband FMCW beat matrix for one point scatterer.

    Using fast time centered around the chirp midpoint t_f - T_c/2 makes the
    slow-time phase at the Range FFT peak equal 4*pi*R(t)/lambda_c exactly,
    matching the physical center frequency f_c = f_0 + B/2 without the ~B/(2*f_c)
    scale bias that arises if f_c is paired with uncentered t_f in [0, T_c).
    """
    tau_s = (2.0 * ranges_m) / SPEED_OF_LIGHT_MPS  # shape (n_frames,)
    beat_freq_hz = cfg.chirp_slope_hz_per_s * tau_s  # shape (n_frames,)
    carrier_phase = (4.0 * np.pi * ranges_m) / cfg.wavelength_m  # shape (n_frames,)

    phase_matrix = (
        carrier_phase[:, np.newaxis]
        + 2.0 * np.pi * beat_freq_hz[:, np.newaxis] * fast_time_centered_s[np.newaxis, :]
    )
    return amplitude * np.exp(1j * phase_matrix)


def simulate_fmcw_recording(
    cfg: RadarConfig,
    snr_db: float | None = None,
    seed: int | None = None,
) -> SimulationResult:
    """Simulate a full complex I/Q FMCW radar frame matrix for a seated subject.

    The SNR parameter specifies the post-Range-FFT SNR of the subject's target
    bin under a Hann range window: SNR_bin = |A_subj|^2 / sigma_bin^2.
    """
    effective_snr_db = cfg.snr_db if snr_db is None else snr_db
    effective_seed = cfg.seed if seed is None else seed
    rng = np.random.default_rng(effective_seed)

    (
        time_s,
        total_mm,
        resp_mm,
        heart_mm,
        resp_brpm,
        heart_bpm,
    ) = generate_chest_displacement(cfg, rng)

    n_f = cfg.samples_per_chirp
    fast_time_centered_s = (np.arange(n_f, dtype=np.float64) - 0.5 * (n_f - 1)) / cfg.fast_time_fs_hz

    # Moving subject chest scatterer
    subject_ranges_m = cfg.subject_range_m + total_mm * 1.0e-3
    beat_matrix = _fmcw_target_beat(
        ranges_m=subject_ranges_m,
        amplitude=complex(cfg.subject_amplitude, 0.0),
        cfg=cfg,
        fast_time_centered_s=fast_time_centered_s,
    )

    # Static scene (co-located clutter + environmental reflectors) is identical in
    # every frame, so synthesize one chirp and broadcast across slow time.
    static_beat_frame = np.zeros(n_f, dtype=np.complex128)
    if abs(cfg.co_located_clutter) > 0.0:
        static_beat_frame += _fmcw_target_beat(
            ranges_m=np.array([cfg.subject_range_m], dtype=np.float64),
            amplitude=cfg.co_located_clutter,
            cfg=cfg,
            fast_time_centered_s=fast_time_centered_s,
        )[0]

    for target in cfg.static_clutter:
        clutter_amp = target.amplitude * np.exp(1j * target.phase_rad)
        static_beat_frame += _fmcw_target_beat(
            ranges_m=np.array([target.range_m], dtype=np.float64),
            amplitude=clutter_amp,
            cfg=cfg,
            fast_time_centered_s=fast_time_centered_s,
        )[0]

    beat_matrix = beat_matrix + static_beat_frame[np.newaxis, :]

    # Complex circular white Gaussian noise calibrated to the post-Range-FFT SNR
    # of a Hann-windowed bin (window normalized to unit sum).
    window = np.hanning(n_f)
    window_norm = window / np.sum(window)
    noise_gain = float(np.sum(window_norm**2))

    if np.isfinite(effective_snr_db):
        snr_linear = 10.0 ** (effective_snr_db / 10.0)
        bin_noise_var = (abs(cfg.subject_amplitude) ** 2) / snr_linear
        fast_time_noise_var = bin_noise_var / noise_gain
        sigma_iq = np.sqrt(fast_time_noise_var / 2.0)
        noise = rng.normal(0.0, sigma_iq, size=beat_matrix.shape) + 1j * rng.normal(
            0.0, sigma_iq, size=beat_matrix.shape
        )
        beat_matrix = beat_matrix + noise
        expected_bin_noise_std = float(np.sqrt(bin_noise_var))
    else:
        expected_bin_noise_std = 0.0

    return SimulationResult(
        time_s=time_s,
        beat_matrix=beat_matrix,
        static_beat_frame=static_beat_frame,
        true_displacement_mm=total_mm,
        true_resp_displacement_mm=resp_mm,
        true_heart_displacement_mm=heart_mm,
        true_resp_brpm=resp_brpm,
        true_heart_bpm=heart_bpm,
        expected_bin_noise_std=expected_bin_noise_std,
    )
