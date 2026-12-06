"""Two-dimensional cell-averaging CFAR and connected-component centroids."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage, signal

from processing import RangeDopplerMap
from radar_config import RadarConfig


@dataclass(frozen=True)
class Detection:
    """Power-weighted target centroid with integrated power over its CFAR cells."""

    range_m: float
    velocity_mps: float
    power: float


def ca_cfar(
    power: NDArray[np.float64],
    *,
    pfa: float = 1e-4,
    training: tuple[int, int] = (4, 6),
    guard: tuple[int, int] = (2, 2),
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """Test linear power with a rectangular ring of training cells.

    Window sizes are one-sided counts in (Doppler, range). Doppler wraps across
    the FFT boundary. Range edges with incomplete windows get NaN thresholds.
    """
    outer_doppler, outer_range = tuple(t + g for t, g in zip(training, guard))
    if not 0 < pfa < 1 or min(*training, *guard) < 0:
        raise ValueError("Pfa must be in (0, 1) and window counts must be nonnegative")
    kernel = np.ones((2 * outer_doppler + 1, 2 * outer_range + 1))
    kernel[
        outer_doppler - guard[0] : outer_doppler + guard[0] + 1,
        outer_range - guard[1] : outer_range + guard[1] + 1,
    ] = 0
    n_training = int(kernel.sum())
    if not n_training or any(k > n for k, n in zip(kernel.shape, power.shape)):
        raise ValueError("CFAR needs training cells and a window that fits the map")

    alpha = n_training * np.expm1(-np.log(pfa) / n_training)
    padded = np.pad(power, ((outer_doppler, outer_doppler), (0, 0)), mode="wrap")
    noise = signal.convolve2d(padded, kernel / n_training, mode="valid")
    threshold = np.full(power.shape, np.nan)
    threshold[:, outer_range : power.shape[1] - outer_range] = alpha * noise
    return power > threshold, threshold


def cluster_detections(
    rd: RangeDopplerMap, mask: NDArray[np.bool_], config: RadarConfig
) -> list[Detection]:
    """Group eight-connected hits and correct their beat-frequency range bias."""
    labels, count = ndimage.label(mask, structure=np.ones((3, 3)))
    if not count:
        return []

    clusters = np.arange(1, count + 1)
    totals = ndimage.sum_labels(rd.power, labels, clusters)
    ranges = ndimage.sum_labels(rd.power * rd.range_m, labels, clusters) / totals
    velocities = ndimage.sum_labels(rd.power * rd.velocity_mps[:, None], labels, clusters) / totals
    # f_D = 2v/lambda adds (fc/S) * v to the nominal range coordinate.
    ranges -= config.carrier_hz / config.chirp_slope_hz_s * velocities
    return [Detection(float(r), float(v), float(p)) for r, v, p in zip(ranges, velocities, totals)]
