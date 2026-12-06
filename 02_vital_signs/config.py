"""Configuration and derived radar parameters for FMCW vital-sign extraction."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

SPEED_OF_LIGHT_MPS: float = 299_792_458.0


@dataclass(frozen=True)
class ClutterTarget:
    """A static reflector in the scene (e.g., desk or back wall)."""

    range_m: float
    amplitude: float
    phase_rad: float = 0.0
    label: str = "clutter"


@dataclass(frozen=True)
class RadarConfig:
    """FMCW radar, scene, physiological, and processing parameters.

    Defaults model a 60 GHz, 4 GHz bandwidth FMCW radar observing a seated
    subject at ~1.0 m with a 20 Hz slow-time frame rate over 90 s.
    """

    # RF / chirp parameters
    center_freq_hz: float = 60.0e9
    bandwidth_hz: float = 4.0e9
    chirp_duration_s: float = 64.0e-6
    samples_per_chirp: int = 128

    # Slow-time acquisition
    frame_rate_hz: float = 20.0
    duration_s: float = 90.0

    # Subject and static environment
    subject_range_m: float = 1.00
    subject_amplitude: float = 1.0
    # Co-located static clutter (e.g., chair backrest / static torso / leakage)
    # placed in the same range bin as the subject, shifting the IQ circle center.
    # Its magnitude (~1.43) exceeds subject_amplitude (1.0), so the raw IQ circle
    # does not enclose the origin.
    co_located_clutter: complex = complex(1.15, 0.85)
    static_clutter: tuple[ClutterTarget, ...] = field(
        default_factory=lambda: (
            ClutterTarget(range_m=0.60, amplitude=1.30, phase_rad=0.7, label="Desk"),
            ClutterTarget(range_m=2.80, amplitude=2.60, phase_rad=-1.2, label="Wall"),
        )
    )

    # Physiological displacement model (chest wall motion)
    # Respiration: 0.27 -> 0.295 Hz (16.2 -> 17.7 breaths/min), non-sinusoidal
    resp_freq_start_hz: float = 0.270
    resp_freq_end_hz: float = 0.295
    resp_amp_mm: float = 4.50
    resp_harmonic2_mm: float = 0.85
    resp_harmonic3_mm: float = 0.35
    resp_phase_rad: float = 0.3

    # Heartbeat: drifts from 70 to 85 bpm with mild heart-rate variability
    heart_bpm_start: float = 70.0
    heart_bpm_end: float = 85.0
    heart_hrv_amp_bpm: float = 1.8
    heart_hrv_period_s: float = 35.0
    heart_amp_mm: float = 0.20
    heart_phase_rad: float = 1.1

    # Small physiological micro-motion noise on chest displacement (mm)
    displacement_noise_mm: float = 0.015

    # Post-range-FFT SNR of the subject bin (dB) and RNG seed
    snr_db: float = 18.0
    seed: int = 42

    # Processing parameters
    range_search_min_m: float = 0.40
    range_search_max_m: float = 2.50
    resp_band_hz: tuple[float, float] = (0.10, 0.60)
    heart_band_hz: tuple[float, float] = (0.80, 2.50)
    filter_order: int = 4
    window_s: float = 20.0
    step_s: float = 1.0
    spectrum_n_fft: int = 4096
    harmonic_orders: tuple[int, ...] = (2, 3, 4)
    harmonic_guard_hz: float = 0.06

    @property
    def wavelength_m(self) -> float:
        """Carrier wavelength lambda = c / f_c in meters."""
        return SPEED_OF_LIGHT_MPS / self.center_freq_hz

    @property
    def wavelength_mm(self) -> float:
        """Carrier wavelength in millimeters."""
        return self.wavelength_m * 1.0e3

    @property
    def range_resolution_m(self) -> float:
        """FMCW range resolution delta_R = c / (2 B) in meters."""
        return SPEED_OF_LIGHT_MPS / (2.0 * self.bandwidth_hz)

    @property
    def max_range_m(self) -> float:
        """Maximum unambiguous range R_max = N_f * delta_R in meters."""
        return self.samples_per_chirp * self.range_resolution_m

    @property
    def chirp_slope_hz_per_s(self) -> float:
        """Chirp frequency slope S = B / T_c in Hz/s."""
        return self.bandwidth_hz / self.chirp_duration_s

    @property
    def fast_time_fs_hz(self) -> float:
        """Fast-time ADC sampling rate in Hz."""
        return self.samples_per_chirp / self.chirp_duration_s

    @property
    def phase_per_mm_rad(self) -> float:
        """Two-way phase sensitivity 4*pi / lambda in radians per millimeter."""
        return 4.0 * math.pi / self.wavelength_mm

    @property
    def max_unambiguous_velocity_mm_per_s(self) -> float:
        """Max radial speed satisfying |delta_phi| < pi between consecutive frames."""
        return (self.wavelength_mm * self.frame_rate_hz) / 4.0

    @property
    def n_frames(self) -> int:
        """Total number of slow-time frames."""
        return int(round(self.duration_s * self.frame_rate_hz))
