"""Window and transform dechirped samples into a range–Doppler power map."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.signal.windows import hann

from radar_config import SPEED_OF_LIGHT, RadarConfig


def power_to_db(power: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert linear power to decibels relative to one in simulation units."""
    return 10 * np.log10(np.maximum(power, np.finfo(float).tiny))


@dataclass(frozen=True)
class RangeDopplerMap:
    """Power indexed by shifted Doppler bin and positive beat frequency bin."""

    power: NDArray[np.float64]
    range_m: NDArray[np.float64]
    velocity_mps: NDArray[np.float64]

    @property
    def power_db(self) -> NDArray[np.float64]:
        return power_to_db(self.power)


def range_doppler(
    beat: NDArray[np.complex128], config: RadarConfig, *, remove_clutter: bool = False
) -> RangeDopplerMap:
    """Apply periodic Hann windows and normalize by their coherent gains."""
    if remove_clutter:
        beat = beat - beat.mean(axis=0, keepdims=True)

    fast_window = hann(config.samples_per_chirp, sym=False)
    slow_window = hann(config.chirps_per_frame, sym=False)
    beat_hz = np.fft.fftfreq(config.samples_per_chirp, d=1 / config.sample_rate_hz)
    positive = beat_hz >= 0
    range_fft = np.fft.fft(beat * fast_window, axis=1)[:, positive]
    doppler_fft = np.fft.fft(range_fft * slow_window[:, None], axis=0)
    spectrum = np.fft.fftshift(doppler_fft, axes=0) / (fast_window.sum() * slow_window.sum())
    doppler_hz = np.fft.fftshift(np.fft.fftfreq(config.chirps_per_frame, config.chirp_duration_s))

    return RangeDopplerMap(
        power=np.abs(spectrum) ** 2,
        range_m=beat_hz[positive] * SPEED_OF_LIGHT / (2 * config.chirp_slope_hz_s),
        velocity_mps=doppler_hz * config.wavelength_m / 2,
    )
