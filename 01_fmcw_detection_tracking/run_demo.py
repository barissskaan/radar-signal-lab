"""Run the deterministic scene, evaluate it and save the figures used in the README."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.axes import Axes
from matplotlib.image import AxesImage
import numpy as np
from numpy.typing import NDArray

from cfar import Detection, ca_cfar, cluster_detections
from processing import RangeDopplerMap, power_to_db, range_doppler
from radar_config import RadarConfig
from radar_sim import Target, simulate_frame
from scenario import SceneFrame, make_scenario
from tracking import MultiTargetTracker, TrackEstimate, gated_assignment

OUTPUT = Path(__file__).resolve().parent / "figures"
REPRESENTATIVE_FRAME = 28


@dataclass(frozen=True)
class FrameResult:
    scene: SceneFrame
    rd: RangeDopplerMap
    threshold: NDArray[np.float64]
    detections: list[Detection]
    tracks: list[TrackEstimate]


def match_truth(
    estimates: Sequence[Detection | TrackEstimate], truth: Sequence[Target], config: RadarConfig
) -> list[tuple[int, int]]:
    """Match movers one-to-one within one range bin and one Doppler bin."""
    measured = np.array([(obj.range_m, obj.velocity_mps) for obj in estimates]).reshape(-1, 2)
    actual = np.array([(obj.range_m, obj.velocity_mps) for obj in truth]).reshape(-1, 2)
    resolution = np.array([config.range_resolution_m, config.velocity_resolution_mps])
    errors = (measured[:, None, :] - actual[None, :, :]) / resolution
    return gated_assignment(np.sum(errors**2, axis=-1), np.all(np.abs(errors) <= 1, axis=-1))


def evaluate(results: Sequence[FrameResult], config: RadarConfig) -> str:
    """Score detection and tracking separately against the moving ground truth."""
    visible = detected = false_alarms = switches = 0
    track_errors: list[tuple[float, float]] = []
    last_track_id: dict[str, int] = {}
    for frame in results:
        truth = frame.scene.movers
        visible += len(truth)
        matches = match_truth(frame.detections, truth, config)
        detected += len(matches)
        false_alarms += len(frame.detections) - len(matches)

        for track_index, truth_index in match_truth(frame.tracks, truth, config):
            track = frame.tracks[track_index]
            target = truth[truth_index]
            track_errors.append((track.range_m - target.range_m, track.velocity_mps - target.velocity_mps))
            previous_id = last_track_id.get(target.name, track.track_id)
            switches += int(previous_id != track.track_id)
            last_track_id[target.name] = track.track_id

    range_rmse = velocity_rmse = float("nan")
    if track_errors:
        range_rmse, velocity_rmse = np.sqrt(np.mean(np.square(track_errors), axis=0))
    return (
        f"Moving-target metrics ({len(results)} frames)\n"
        f"  Detection probability        {detected / visible:.2%} ({detected}/{visible})\n"
        f"  False alarms per frame       {false_alarms / len(results):.2f} ({false_alarms} total)\n"
        f"  Confirmed-track range RMSE   {range_rmse:.4f} m\n"
        f"  Confirmed-track velocity RMSE {velocity_rmse:.4f} m/s\n"
        f"  Track ID switches            {switches}\n"
        f"  Confirmed-track matches      {len(track_errors)}/{visible}\n"
    )


def draw_rd(ax: Axes, rd: RangeDopplerMap, limits_db: tuple[float, float]) -> AxesImage:
    """Use FFT bin centers as data coordinates and a shared power scale."""
    dr = rd.range_m[1] - rd.range_m[0]
    dv = rd.velocity_mps[1] - rd.velocity_mps[0]
    image = ax.imshow(
        rd.power_db, origin="lower", aspect="auto", interpolation="nearest", cmap="viridis",
        extent=(
            rd.range_m[0] - dr / 2, rd.range_m[-1] + dr / 2,
            rd.velocity_mps[0] - dv / 2, rd.velocity_mps[-1] + dv / 2,
        ),
        vmin=limits_db[0], vmax=limits_db[1],
    )
    ax.set(
        xlabel="Nominal range (m)", ylabel="Radial velocity (m/s)",
        xlim=(0, rd.range_m[-1] + dr / 2),
    )
    return image


def rd_positions(
    objects: Sequence[Target | Detection | TrackEstimate], config: RadarConfig
) -> NDArray[np.float64]:
    """Project physical positions back onto the nominal beat-range axis."""
    bias = config.carrier_hz / config.chirp_slope_hz_s
    coordinates = [(obj.range_m + bias * obj.velocity_mps, obj.velocity_mps) for obj in objects]
    return np.array(coordinates).reshape(-1, 2)


def save_detection_figures(
    frame: FrameResult, original: RangeDopplerMap, config: RadarConfig, limits_db: tuple[float, float]
) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    image = draw_rd(ax, frame.rd, limits_db)
    ax.scatter(*rd_positions(frame.detections, config).T, marker="o", s=320, facecolors="none",
               edgecolors="#ffb347", linewidths=1.3, label="CFAR centroids")
    ax.scatter(*rd_positions(frame.scene.movers, config).T, marker="x", s=14,
               color="white", linewidths=0.9, label="Moving truth")
    ax.scatter(frame.scene.wall.range_m, 0, marker="s", s=320, facecolors="none",
               edgecolors="white", linestyles="--", label="Wall (removed by clutter filter)")
    ax.set_title(f"Range–Doppler detections at {frame.scene.time_s:.2f} s")
    ax.legend(loc="upper right", facecolor="#242438", labelcolor="white", framealpha=0.9)
    fig.colorbar(image, ax=ax, label="Power (dB re 1)")
    fig.savefig(OUTPUT / "range_doppler_map.png", dpi=150)
    plt.close(fig)

    row = int(np.argmin(np.abs(frame.rd.velocity_mps - frame.scene.movers[0].velocity_mps)))
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    ax.plot(frame.rd.range_m, frame.rd.power_db[row], color="#225e91", label="Signal power")
    ax.plot(
        frame.rd.range_m, power_to_db(frame.threshold[row]), "--",
        color="#ab4b24", label="CFAR threshold",
    )
    ax.set(title=f"Pedestrian Doppler cut at {frame.rd.velocity_mps[row]:.2f} m/s",
           xlabel="Nominal range (m)", ylabel="Power (dB re 1)")
    ax.legend()
    ax.grid(alpha=0.22)
    fig.savefig(OUTPUT / "cfar_slice.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, layout="constrained")
    image = draw_rd(axes[0], original, limits_db)
    draw_rd(axes[1], frame.rd, limits_db)
    axes[0].set_title("Before mean subtraction")
    axes[1].set(title="After mean subtraction", ylabel="")
    for ax in axes:
        ax.set_ylim(-12, 12)
    axes[0].annotate("Static wall", xy=(frame.scene.wall.range_m, 0), xytext=(35, 5),
                     color="white", arrowprops={"arrowstyle": "->", "color": "white"})
    fig.colorbar(image, ax=axes, label="Power (dB re 1)")
    fig.savefig(OUTPUT / "clutter_removal.png", dpi=150)
    plt.close(fig)


def save_tracking_figure(results: Sequence[FrameResult]) -> None:
    truth: defaultdict[str, list[tuple[float, float, float]]] = defaultdict(list)
    tracks: defaultdict[int, list[tuple[float, float, float]]] = defaultdict(list)
    measurements = []
    for frame in results:
        time_s = frame.scene.time_s
        for target in frame.scene.movers:
            truth[target.name].append((time_s, target.range_m, target.velocity_mps))
        for track in frame.tracks:
            tracks[track.track_id].append((time_s, track.range_m, track.velocity_mps))
        measurements.extend((time_s, obj.range_m, obj.velocity_mps) for obj in frame.detections)

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, layout="constrained")
    raw = np.array(measurements).reshape(-1, 3)
    line_styles = ("--", "-.", ":")
    ylabels = ("Range (m)", "Radial velocity (m/s)")
    for index, (ax, ylabel) in enumerate(zip(axes, ylabels), start=1):
        ax.scatter(
            raw[:, 0], raw[:, index], s=10, color="#7b8795", alpha=0.65, label="Raw detections",
        )
        for name, trajectory in truth.items():
            coordinates = np.array(trajectory)
            ax.plot(coordinates[:, 0], coordinates[:, index], label=f"{name} truth")
        for line_index, (track_id, trajectory) in enumerate(sorted(tracks.items())):
            coordinates = np.array(trajectory)
            ax.plot(
                coordinates[:, 0], coordinates[:, index], line_styles[line_index % len(line_styles)],
                color="#202633", linewidth=1.3, label=f"Track {track_id}",
            )
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.22)
    axes[0].set_title("Moving targets and confirmed tracks")
    axes[0].legend(loc="upper center", ncols=4, fontsize=8)
    axes[1].set_xlabel("Time (s)")
    fig.savefig(OUTPUT / "tracking.png", dpi=150)
    plt.close(fig)


def save_animation(
    results: Sequence[FrameResult], config: RadarConfig, limits_db: tuple[float, float]
) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.45), layout="constrained")
    image = draw_rd(ax, results[0].rd, limits_db)
    fig.colorbar(image, ax=ax, label="Power (dB re 1)")
    detections = ax.scatter([], [], s=38, marker="o", facecolors="none", edgecolors="#ffb347")
    labels = []

    def update(index: int) -> None:
        frame = results[index]
        image.set_data(frame.rd.power_db)
        detections.set_offsets(rd_positions(frame.detections, config))
        for label in labels:
            label.remove()
        labels.clear()
        for track, (range_m, velocity) in zip(frame.tracks, rd_positions(frame.tracks, config)):
            labels.append(ax.annotate(f"ID {track.track_id}", (range_m, velocity), xytext=(4, 5),
                                      textcoords="offset points", color="white", fontsize=8))
        ax.set_title(f"Range–Doppler map | {frame.scene.time_s:.2f} s")

    animation = FuncAnimation(fig, update, frames=len(results), interval=100)
    animation.save(OUTPUT / "tracking.gif", writer=PillowWriter(fps=10), dpi=72)
    plt.close(fig)


def main() -> None:
    config = RadarConfig()
    config.print_summary()
    rng = np.random.default_rng(77)
    tracker = MultiTargetTracker(
        config.frame_period_s, config.range_resolution_m / 2, config.velocity_resolution_mps / 2
    )
    OUTPUT.mkdir(exist_ok=True)
    results = []

    for index, scene in enumerate(make_scenario(config)):
        beat = simulate_frame(config, (*scene.movers, scene.wall), rng)
        rd = range_doppler(beat, config, remove_clutter=True)
        hits, threshold = ca_cfar(rd.power)
        detections = cluster_detections(rd, hits, config)
        results.append(FrameResult(scene, rd, threshold, detections, tracker.update(detections)))
        if index == REPRESENTATIVE_FRAME:
            original = range_doppler(beat, config)

    example = results[REPRESENTATIVE_FRAME]
    limits_db = (float(np.median(example.rd.power_db)), float(np.max(original.power_db)))
    save_detection_figures(example, original, config, limits_db)
    save_tracking_figure(results)
    save_animation(results, config, limits_db)

    metrics = evaluate(results, config)
    print(f"\n{metrics}", end="")
    (OUTPUT / "metrics.txt").write_text(metrics, encoding="utf-8")


if __name__ == "__main__":
    main()
