"""Ground truth for a 50-frame scene with three movers and a stationary wall."""

from dataclasses import dataclass
from math import hypot

from radar_config import RadarConfig
from radar_sim import Target


@dataclass(frozen=True)
class SceneFrame:
    time_s: float
    movers: tuple[Target, ...]
    wall: Target


def make_scenario(config: RadarConfig) -> list[SceneFrame]:
    """Sample target trajectories at the start of each radar burst."""
    wall = Target("Wall", 42.0, 0.0, 2500.0)
    frames = []
    for index in range(50):
        time_s = index * config.frame_period_s
        movers = [
            Target("Pedestrian", 18.0 - 1.4 * time_s, -1.4, 0.8),
            Target("Car", 26.5 + 10.0 * time_s, 10.0, 14.0),
        ]
        if index >= 18:
            # A straight cross-range path at 8 m/s with a 29 m closest approach.
            along_path_m = 8.0 * (time_s - 3.4)
            range_m = hypot(29.0, along_path_m)
            movers.append(Target("Cyclist", range_m, 8.0 * along_path_m / range_m, 3.0))
        frames.append(SceneFrame(time_s, tuple(movers), wall))
    return frames
