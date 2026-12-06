"""Range/velocity Kalman tracking with gated global nearest-neighbour assignment."""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2

from cfar import Detection


def gated_assignment(
    costs: NDArray[np.float64], valid: NDArray[np.bool_]
) -> list[tuple[int, int]]:
    """Maximize valid pair count, then minimize the total cost of those pairs."""
    if not valid.any():
        return []
    # One invalid pair must cost more than all possible valid pairs combined.
    penalty = (min(costs.shape) + 1) * (costs[valid].max() + 1)
    rows, columns = linear_sum_assignment(np.where(valid, costs, penalty))
    return [(int(row), int(col)) for row, col in zip(rows, columns) if valid[row, col]]


@dataclass
class Track:
    """Internal state and lifecycle of a tentative or confirmed track."""

    track_id: int
    state: NDArray[np.float64]
    covariance: NDArray[np.float64]
    hits: deque[bool]
    misses: int = 0
    confirmed: bool = False


@dataclass(frozen=True)
class TrackEstimate:
    """Snapshot of a confirmed track after the current frame."""

    track_id: int
    range_m: float
    velocity_mps: float


class MultiTargetTracker:
    """Track [range, radial velocity] with full-state measurements at fixed intervals."""

    def __init__(
        self,
        frame_period_s: float,
        range_std_m: float,
        velocity_std_mps: float,
        *,
        acceleration_std_mps2: float = 4.0,
        gate_probability: float = 0.99,
        confirmation: tuple[int, int] = (3, 5),
        max_misses: int = 4,
    ) -> None:
        dt = frame_period_s
        self.transition = np.array([[1.0, dt], [0.0, 1.0]])
        acceleration_effect = np.array([0.5 * dt**2, dt])
        self.process_covariance = acceleration_std_mps2**2 * np.outer(
            acceleration_effect, acceleration_effect
        )
        self.measurement_covariance = np.diag([range_std_m**2, velocity_std_mps**2])
        self.gate = float(chi2.ppf(gate_probability, df=2))
        self.hits_to_confirm, self.confirmation_window = confirmation
        self.max_misses = max_misses
        self.tracks: list[Track] = []
        self.next_id = 1

    def update(self, detections: Sequence[Detection]) -> list[TrackEstimate]:
        """Predict, associate, update and manage tracks for one frame."""
        measurements = np.array([(d.range_m, d.velocity_mps) for d in detections]).reshape(-1, 2)
        costs = np.empty((len(self.tracks), len(measurements)))
        for row, track in enumerate(self.tracks):
            track.state = self.transition @ track.state
            track.covariance = (
                self.transition @ track.covariance @ self.transition.T + self.process_covariance
            )
            innovations = measurements - track.state
            innovation_covariance = track.covariance + self.measurement_covariance
            whitened = np.linalg.solve(innovation_covariance, innovations.T).T
            costs[row] = np.sum(innovations * whitened, axis=1)

        pairs = gated_assignment(costs, costs <= self.gate)
        assigned_tracks = dict(pairs)
        assigned_measurements = {column for _, column in pairs}
        for row, track in enumerate(self.tracks):
            hit = row in assigned_tracks
            track.hits.append(hit)
            if hit:
                measurement = measurements[assigned_tracks[row]]
                self._correct(track, measurement)
                track.misses = 0
                track.confirmed |= sum(track.hits) >= self.hits_to_confirm
            else:
                track.misses += 1

        self.tracks = [
            track for track in self.tracks
            if track.misses < self.max_misses
            and (track.confirmed or len(track.hits) < self.confirmation_window)
        ]
        for column, measurement in enumerate(measurements):
            if column not in assigned_measurements:
                self.tracks.append(Track(
                    track_id=self.next_id,
                    state=measurement.copy(),
                    covariance=self.measurement_covariance.copy(),
                    hits=deque([True], maxlen=self.confirmation_window),
                    confirmed=self.hits_to_confirm == 1,
                ))
                self.next_id += 1

        return [
            TrackEstimate(track.track_id, float(track.state[0]), float(track.state[1]))
            for track in self.tracks if track.confirmed
        ]

    def _correct(self, track: Track, measurement: NDArray[np.float64]) -> None:
        # H is the identity because CFAR measures both state components.
        innovation_covariance = track.covariance + self.measurement_covariance
        gain = np.linalg.solve(innovation_covariance, track.covariance.T).T
        track.state += gain @ (measurement - track.state)
        residual_gain = np.eye(2) - gain
        track.covariance = (
            residual_gain @ track.covariance @ residual_gain.T
            + gain @ self.measurement_covariance @ gain.T
        )
