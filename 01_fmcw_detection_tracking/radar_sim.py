"""Simulate a complex dechirped FMCW burst with point scatterers and AWGN."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from radar_config import SPEED_OF_LIGHT, RadarConfig


@dataclass(frozen=True)
class Target:
    """One point target at the burst start. Positive radial velocity is receding."""

    name: str
    range_m: float
    velocity_mps: float
    rcs_m2: float


def simulate_frame(
    config: RadarConfig,
    targets: Iterable[Target],
    rng: np.random.Generator,
    noise_rms: float = 0.012,
) -> NDArray[np.complex128]:
    """Return IF samples indexed by chirp and ADC sample.

    Use start-of-burst range and velocity in the beat frequency and retain the
    coherent Doppler phase progression. Range migration within a burst is ignored.
    `noise_rms` is the RMS magnitude of the complex receiver noise.
    """
    fast_time = np.arange(config.samples_per_chirp) / config.sample_rate_hz
    slow_time = np.arange(config.chirps_per_frame) * config.chirp_duration_s
    shape = (config.chirps_per_frame, config.samples_per_chirp)
    beat = (noise_rms / np.sqrt(2)) * (
        rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    )

    for target in targets:
        doppler_hz = 2 * target.velocity_mps / config.wavelength_m
        beat_hz = 2 * config.chirp_slope_hz_s * target.range_m / SPEED_OF_LIGHT + doppler_hz
        amplitude = np.sqrt(target.rcs_m2) / target.range_m**2
        phase_cycles = (
            2 * target.range_m / config.wavelength_m
            + doppler_hz * slow_time[:, None]
            + beat_hz * fast_time[None, :]
        )
        beat += amplitude * np.exp(2j * np.pi * phase_cycles)

    return beat
