"""End-to-end demonstration of contactless FMCW vital-sign extraction.

Generates a deterministic 60 GHz FMCW simulation, runs the full signal
processing chain, performs an SNR sweep, saves all diagnostic figures to
figures/, and writes a formatted metrics summary to figures/metrics.txt.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import RadarConfig
from processing import (
    PipelineResult,
    RateMetrics,
    compute_amplitude_spectrum,
    compute_range_profile,
    compute_rate_metrics,
    estimate_rates_sliding_window,
    run_processing_pipeline,
)
from simulate import SimulationResult, simulate_fmcw_recording


FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# Clean, colorblind-friendly palette
C_BLUE = "#1f5a99"
C_ORANGE = "#d95f02"
C_GREEN = "#1b9e77"
C_RED = "#c0392b"
C_PURPLE = "#6a3d9a"
C_GRAY = "#555555"


@dataclass(frozen=True)
class SnrSweepEntry:
    """Aggregated SNR sweep statistics at one post-Range-FFT SNR point."""

    snr_db: float
    heart_mae_mean: float
    heart_mae_std: float
    resp_mae_mean: float
    resp_mae_std: float


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _interpolate_ground_truth(
    time_s: np.ndarray,
    true_rate: np.ndarray,
    window_centers_s: np.ndarray,
) -> np.ndarray:
    """Evaluate ground-truth instantaneous rate at sliding-window centers."""
    return np.interp(window_centers_s, time_s, true_rate)


def _find_monotonic_arc_slice(unwrapped_phase: np.ndarray, n_pts: int = 8) -> slice:
    """Find a short monotonic segment spanning ~110-160 deg for clean arc display."""
    dphi = np.diff(unwrapped_phase)
    target_span = 2.4  # ~137 degrees
    best_start = 0
    best_score = np.inf
    for start in range(100, min(600, len(unwrapped_phase) - n_pts)):
        seg_diff = dphi[start : start + n_pts - 1]
        if np.all(seg_diff > 0.15):
            span = float(unwrapped_phase[start + n_pts - 1] - unwrapped_phase[start])
            score = abs(span - target_span)
            if score < best_score:
                best_score = score
                best_start = start
    return slice(best_start, best_start + n_pts)


def plot_range_profile(
    cfg: RadarConfig,
    pipe: PipelineResult,
    out_path: Path,
) -> None:
    """Figure 1: Mean range magnitude and slow-time complex variance profile."""
    ranges = pipe.range_axis_m
    mean_mag = np.mean(np.abs(pipe.range_profiles), axis=0)
    mean_db = 20.0 * np.log10(np.maximum(mean_mag, 1.0e-6))
    var_db = 10.0 * np.log10(np.maximum(pipe.slow_time_variance, 1.0e-10))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.6, 5.8), sharex=True)

    # Top: Mean magnitude (static wall dominates over the human chest)
    ax1.plot(ranges, mean_db, color=C_BLUE, lw=1.6, label="Mean range magnitude")
    ax1.axvline(
        pipe.selected_range_m,
        color=C_RED,
        ls="--",
        lw=1.2,
        label=f"Selected bin ({pipe.selected_range_m:.2f} m)",
    )

    label_offsets = {
        "Desk": (-0.42, 4.5),
        "Wall": (-0.68, 2.5),
    }
    for target in cfg.static_clutter:
        idx = int(np.argmin(np.abs(ranges - target.range_m)))
        dx, dy = label_offsets.get(target.label, (0.14, 2.0))
        ax1.annotate(
            f"{target.label}\n({target.range_m:.2f} m)",
            xy=(ranges[idx], mean_db[idx]),
            xytext=(ranges[idx] + dx, mean_db[idx] + dy),
            fontsize=8.5,
            color=C_GRAY,
            arrowprops={"arrowstyle": "->", "color": C_GRAY, "lw": 0.9},
        )

    subj_mag_db = mean_db[pipe.selected_bin]
    ax1.annotate(
        f"Subject\n({cfg.subject_range_m:.2f} m)",
        xy=(pipe.selected_range_m, subj_mag_db),
        xytext=(pipe.selected_range_m + 0.22, subj_mag_db - 8.5),
        fontsize=8.5,
        color=C_RED,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_RED, "lw": 1.0},
    )
    ax1.set_ylabel("Mean Magnitude (dB)")
    ax1.set_title("FMCW Range Profile and Automatic Subject Bin Selection")
    ax1.set_ylim(bottom=np.min(mean_db) - 3.0, top=np.max(mean_db) + 10.0)
    ax1.legend(loc="upper right")

    # Bottom: Complex slow-time variance isolates moving chest from static clutter
    ax2.axvspan(
        cfg.range_search_min_m,
        cfg.range_search_max_m,
        color=C_GREEN,
        alpha=0.10,
        label=f"Search window [{cfg.range_search_min_m:.1f}, {cfg.range_search_max_m:.1f}] m",
    )
    ax2.plot(ranges, var_db, color=C_GREEN, lw=1.6, label="Complex slow-time variance")
    ax2.plot(
        pipe.selected_range_m,
        var_db[pipe.selected_bin],
        marker="*",
        markersize=11,
        color=C_RED,
        linestyle="None",
        label=f"Selected bin #{pipe.selected_bin} ({pipe.selected_range_m:.2f} m)",
    )
    ax2.set_xlabel("Range (m)")
    ax2.set_ylabel("Slow-Time Variance (dB)")
    ax2.set_xlim(0.0, min(4.2, cfg.max_range_m))
    ax2.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_iq_arc(
    pipe: PipelineResult,
    true_center: complex,
    arc_slice: slice,
    out_path: Path,
) -> None:
    """Figure 2: Raw vs DC-removed IQ trajectory with circle fit and mean bias."""
    theta = np.linspace(0.0, 2.0 * np.pi, 400)
    fit_x = pipe.circle_center.real + pipe.circle_radius * np.cos(theta)
    fit_y = pipe.circle_center.imag + pipe.circle_radius * np.sin(theta)

    iq_arc = pipe.iq_raw[arc_slice]
    arc_mean = complex(np.mean(iq_arc))
    full_mean = complex(np.mean(pipe.iq_raw))
    arc_dur_s = (arc_slice.stop - arc_slice.start - 1) / 20.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 5.4))

    # Left: Before DC offset removal
    ax1.scatter(
        pipe.iq_raw.real,
        pipe.iq_raw.imag,
        s=7,
        alpha=0.22,
        color=C_BLUE,
        label="All frames (90 s)",
    )
    ax1.plot(
        iq_arc.real,
        iq_arc.imag,
        color=C_PURPLE,
        lw=2.6,
        marker="o",
        markersize=3.8,
        label=f"Single {arc_dur_s:.2f} s partial arc",
    )
    ax1.plot(
        fit_x,
        fit_y,
        "--",
        color=C_RED,
        lw=1.4,
        label=f"Circle fit (r = {pipe.circle_radius:.2f})",
    )
    ax1.scatter(
        [true_center.real],
        [true_center.imag],
        marker="+",
        s=120,
        linewidths=2.2,
        color=C_GREEN,
        zorder=5,
        label="True static DC offset",
    )
    ax1.scatter(
        [pipe.circle_center.real],
        [pipe.circle_center.imag],
        marker="x",
        s=75,
        linewidths=2.0,
        color=C_RED,
        zorder=6,
        label="Fitted circle center",
    )
    ax1.scatter(
        [full_mean.real],
        [full_mean.imag],
        marker="^",
        s=65,
        color=C_ORANGE,
        zorder=5,
        label="Sample mean (90 s)",
    )
    ax1.scatter(
        [arc_mean.real],
        [arc_mean.imag],
        marker="s",
        s=65,
        color=C_PURPLE,
        zorder=5,
        label="Sample mean (partial arc, biased)",
    )
    ax1.axhline(0.0, color="black", lw=0.8, alpha=0.5)
    ax1.axvline(0.0, color="black", lw=0.8, alpha=0.5)
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlabel("In-phase I")
    ax1.set_ylabel("Quadrature Q")
    ax1.set_title("Raw IQ Trajectory (With Static Clutter DC Offset)")
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2,
        framealpha=0.95,
    )

    # Right: After DC offset removal
    centered_x = pipe.circle_radius * np.cos(theta)
    centered_y = pipe.circle_radius * np.sin(theta)
    ax2.scatter(
        pipe.iq_centered.real,
        pipe.iq_centered.imag,
        s=7,
        alpha=0.25,
        color=C_BLUE,
        label="DC-removed IQ samples",
    )
    ax2.plot(
        pipe.iq_centered[arc_slice].real,
        pipe.iq_centered[arc_slice].imag,
        color=C_PURPLE,
        lw=2.6,
        marker="o",
        markersize=3.8,
        label=f"Single {arc_dur_s:.2f} s partial arc",
    )
    ax2.plot(centered_x, centered_y, "--", color=C_RED, lw=1.4, label="Centered circle")
    ax2.scatter(
        [0.0],
        [0.0],
        marker="+",
        s=120,
        linewidths=2.0,
        color="black",
        zorder=5,
        label="Origin (0, 0)",
    )
    ax2.axhline(0.0, color="black", lw=0.8, alpha=0.5)
    ax2.axvline(0.0, color="black", lw=0.8, alpha=0.5)
    ax2.set_aspect("equal", adjustable="box")
    lim = 1.40 * pipe.circle_radius
    ax2.set_xlim(-lim, lim)
    ax2.set_ylim(-lim, lim)
    ax2.set_xlabel("In-phase I (centered)")
    ax2.set_ylabel("Quadrature Q (centered)")
    ax2.set_title("After Least-Squares Circle-Center Subtraction")
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2,
        framealpha=0.95,
    )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_displacement(
    sim: SimulationResult,
    pipe: PipelineResult,
    disp_rmse_mm: float,
    out_path: Path,
) -> None:
    """Figure 3: Wrapped phase, unwrapped vs true displacement, and heart band."""
    t = sim.time_s
    mask = (t >= 20.0) & (t <= 40.0)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9.0, 7.4), sharex=True)

    # Top: Wrapped phase showing +/-pi discontinuities
    ax1.plot(
        t[mask],
        pipe.wrapped_phase_rad[mask],
        color=C_ORANGE,
        lw=1.3,
        label="Wrapped phase atan2(Q, I)",
    )
    ax1.axhline(np.pi, color=C_GRAY, ls=":", lw=0.9)
    ax1.axhline(-np.pi, color=C_GRAY, ls=":", lw=0.9)
    ax1.set_yticks([-np.pi, 0.0, np.pi])
    ax1.set_yticklabels([r"$-\pi$", "0", r"$+\pi$"])
    ax1.set_ylim(-3.6, 4.5)
    ax1.set_ylabel("Wrapped Phase (rad)")
    ax1.set_title("Phase Unwrapping and Chest Displacement Recovery (20–40 s Slice)")
    ax1.legend(loc="upper right")

    # Middle: Unwrapped displacement vs ground truth
    true_zero_mean = sim.true_displacement_mm - np.mean(sim.true_displacement_mm)
    ax2.plot(
        t[mask],
        true_zero_mean[mask],
        color="black",
        lw=1.9,
        alpha=0.75,
        label="True chest displacement",
    )
    ax2.plot(
        t[mask],
        pipe.displacement_mm[mask],
        color=C_BLUE,
        lw=1.35,
        ls="--",
        label=f"Unwrapped estimate (RMSE = {disp_rmse_mm:.3f} mm)",
    )
    ax2.set_ylim(-6.0, 7.2)
    ax2.set_ylabel("Displacement (mm)")
    ax2.legend(loc="upper right")

    # Bottom: Heart-band filtered waveform vs true heartbeat
    # Note: beating envelope arises because the 3rd respiration harmonic (0.85 Hz)
    # also passes through the 0.8-2.5 Hz band-pass filter, motivating spectral rejection.
    ax3.plot(
        t[mask],
        sim.true_heart_displacement_mm[mask],
        color="black",
        lw=1.5,
        alpha=0.75,
        label="True heartbeat (0.20 mm amp)",
    )
    ax3.plot(
        t[mask],
        pipe.heart_signal_mm[mask],
        color=C_RED,
        lw=1.2,
        alpha=0.85,
        label="Heart-band filtered (0.8–2.5 Hz; includes 3·f_r harmonic)",
    )
    ax3.set_ylim(-0.52, 0.68)
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Heart Band (mm)")
    ax3.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_spectra(
    cfg: RadarConfig,
    sim: SimulationResult,
    pipe: PipelineResult,
    out_path: Path,
) -> None:
    """Figure 4: Representative 20 s displacement spectrum and heart-band harmonic rejection."""
    win_start_s = 35.0
    win_end_s = win_start_s + cfg.window_s
    t = sim.time_s
    mask = (t >= win_start_s) & (t < win_end_s)
    t_center = 0.5 * (win_start_s + win_end_s)

    freqs, amp_total = compute_amplitude_spectrum(
        pipe.displacement_mm[mask], fs_hz=cfg.frame_rate_hz, n_fft=cfg.spectrum_n_fft
    )
    _, amp_heart = compute_amplitude_spectrum(
        pipe.heart_signal_mm[mask], fs_hz=cfg.frame_rate_hz, n_fft=cfg.spectrum_n_fft
    )

    win_idx = int(np.argmin(np.abs(pipe.window_centers_s - t_center)))
    est_f_resp = pipe.est_resp_brpm[win_idx] / 60.0
    est_f_heart = pipe.est_heart_bpm[win_idx] / 60.0
    true_f_resp = float(np.interp(t_center, t, sim.true_resp_brpm)) / 60.0
    true_f_heart = float(np.interp(t_center, t, sim.true_heart_bpm)) / 60.0

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.0, 6.5))

    # Top: Full displacement spectrum (0 - 2.5 Hz)
    ax1.axvspan(*cfg.resp_band_hz, color=C_BLUE, alpha=0.08, label="Respiration band (0.1–0.6 Hz)")
    ax1.axvspan(*cfg.heart_band_hz, color=C_RED, alpha=0.07, label="Heart band (0.8–2.5 Hz)")
    ax1.plot(freqs, amp_total, color=C_BLUE, lw=1.5, label="Unwrapped displacement spectrum")

    annotations = [
        (1, f"Resp f_r ({est_f_resp:.2f} Hz)", C_BLUE, 0.10, 0.25),
        (2, f"2·f_r ({2 * est_f_resp:.2f} Hz)", C_GRAY, 0.05, 1.05),
        (3, f"3·f_r ({3 * est_f_resp:.2f} Hz)", C_ORANGE, 0.08, 0.72),
    ]
    for mult, lbl, color, dx, dy in annotations:
        f_k = mult * est_f_resp
        idx_k = int(np.argmin(np.abs(freqs - f_k)))
        y_k = float(amp_total[idx_k])
        ax1.plot(freqs[idx_k], y_k, "o", color=color, markersize=5.5)
        ax1.annotate(
            lbl,
            xy=(freqs[idx_k], y_k),
            xytext=(freqs[idx_k] + dx, y_k + dy),
            fontsize=8.5,
            color=color,
            arrowprops={"arrowstyle": "->", "color": color, "lw": 0.9},
        )

    idx_h = int(np.argmin(np.abs(freqs - est_f_heart)))
    y_h = float(amp_total[idx_h])
    ax1.plot(freqs[idx_h], y_h, "o", color=C_RED, markersize=6.0)
    ax1.annotate(
        f"Heart f_h ({est_f_heart:.2f} Hz / {est_f_heart * 60:.1f} bpm)",
        xy=(freqs[idx_h], y_h),
        xytext=(est_f_heart + 0.14, y_h + 1.15),
        fontsize=8.8,
        fontweight="bold",
        color=C_RED,
        arrowprops={"arrowstyle": "->", "color": C_RED, "lw": 1.0},
    )

    ax1.set_xlim(0.0, 2.5)
    ax1.set_ylim(0.0, float(np.max(amp_total)) * 1.18)
    ax1.set_ylabel("Amplitude (mm)")
    ax1.set_title(f"Displacement Amplitude Spectrum ({win_start_s:.0f}–{win_end_s:.0f} s Window)")
    ax1.legend(loc="upper right")

    # Bottom: Zoomed heart-band spectrum showing harmonic rejection zones
    ax2.plot(freqs, amp_heart, color=C_RED, lw=1.6, label="Heart-band filtered spectrum")
    y_top = float(np.max(amp_heart[(freqs >= 0.65) & (freqs <= 2.35)])) * 1.28
    added_guard_label = False
    for k in cfg.harmonic_orders:
        f_harm = k * est_f_resp
        if 0.65 <= f_harm <= 2.35:
            ax2.axvspan(
                f_harm - cfg.harmonic_guard_hz,
                f_harm + cfg.harmonic_guard_hz,
                color=C_ORANGE,
                alpha=0.18,
                label="Harmonic guard zone (k·f_r ± 0.06 Hz)" if not added_guard_label else None,
            )
            added_guard_label = True
            ax2.text(
                f_harm,
                y_top * 0.93,
                f"{k}·f_r",
                ha="center",
                va="top",
                fontsize=8.5,
                color=C_ORANGE,
                fontweight="bold",
            )
            idx_k = int(np.argmin(np.abs(freqs - f_harm)))
            if k == 3:
                ax2.plot(
                    freqs[idx_k],
                    amp_heart[idx_k],
                    "x",
                    color=C_ORANGE,
                    markersize=8.5,
                    markeredgewidth=2.1,
                    label=f"Rejected 3·f_r peak ({freqs[idx_k]:.2f} Hz)",
                )

    idx_hb = int(np.argmin(np.abs(freqs - est_f_heart)))
    ax2.plot(
        est_f_heart,
        amp_heart[idx_hb],
        "*",
        color=C_GREEN,
        markersize=12,
        zorder=5,
        label=f"Selected heart peak ({est_f_heart:.3f} Hz = {est_f_heart * 60:.1f} bpm)",
    )
    ax2.axvline(
        true_f_heart,
        color="black",
        ls="--",
        lw=1.1,
        label=f"True heart rate ({true_f_heart:.3f} Hz = {true_f_heart * 60:.1f} bpm)",
    )
    ax2.set_xlim(0.65, 2.35)
    ax2.set_ylim(0.0, y_top)
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("Amplitude (mm)")
    ax2.set_title(
        f"Zoomed Heart Band: Rejecting Respiration Harmonics (true f_r = {true_f_resp:.3f} Hz)"
    )
    ax2.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_rates_over_time(
    sim: SimulationResult,
    pipe: PipelineResult,
    naive_heart_bpm: np.ndarray,
    resp_metrics: RateMetrics,
    heart_metrics: RateMetrics,
    naive_heart_metrics: RateMetrics,
    out_path: Path,
) -> None:
    """Figure 5: Estimated vs ground-truth respiration and heart rates over time."""
    t_win = pipe.window_centers_s

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.0, 6.2), sharex=True)

    # Top: Respiration rate
    ax1.plot(sim.time_s, sim.true_resp_brpm, color="black", lw=2.0, label="Ground truth")
    ax1.plot(
        t_win,
        pipe.est_resp_brpm,
        color=C_BLUE,
        lw=1.7,
        marker="o",
        markersize=2.8,
        label=f"Estimated (MAE = {resp_metrics.mae:.3f} brpm)",
    )
    ax1.set_ylabel("Respiration Rate (breaths/min)")
    ax1.set_title("Vital-Sign Rate Tracking Over Time (20 s Sliding Window, 1 s Step)")
    ax1.set_ylim(14.0, 20.5)
    ax1.legend(loc="upper left")

    # Bottom: Heart rate (with vs without harmonic rejection)
    ax2.plot(sim.time_s, sim.true_heart_bpm, color="black", lw=2.0, label="Ground truth")
    ax2.plot(
        t_win,
        pipe.est_heart_bpm,
        color=C_RED,
        lw=1.8,
        marker="o",
        markersize=2.8,
        label=f"With harmonic rejection (MAE = {heart_metrics.mae:.2f} bpm)",
    )
    ax2.plot(
        t_win,
        naive_heart_bpm,
        color=C_ORANGE,
        lw=1.4,
        ls=":",
        alpha=0.90,
        label=f"Without harmonic rejection — locks onto 3·f_r (MAE = {naive_heart_metrics.mae:.2f} bpm)",
    )
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Heart Rate (beats/min)")
    ax2.set_ylim(44.0, 98.0)
    ax2.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_snr_sweep(
    cfg: RadarConfig,
    snr_values_db: tuple[float, ...],
    n_trials: int = 5,
) -> list[SnrSweepEntry]:
    """Sweep post-Range-FFT target SNR and record heart/respiration MAE."""
    entries: list[SnrSweepEntry] = []
    for idx, snr_db in enumerate(snr_values_db):
        heart_maes: list[float] = []
        resp_maes: list[float] = []
        for trial in range(n_trials):
            trial_seed = cfg.seed + 1000 + 37 * idx + trial
            sim_t = simulate_fmcw_recording(cfg, snr_db=snr_db, seed=trial_seed)
            pipe_t = run_processing_pipeline(sim_t.beat_matrix, cfg, reject_harmonics=True)

            true_resp_win = _interpolate_ground_truth(
                sim_t.time_s, sim_t.true_resp_brpm, pipe_t.window_centers_s
            )
            true_heart_win = _interpolate_ground_truth(
                sim_t.time_s, sim_t.true_heart_bpm, pipe_t.window_centers_s
            )
            resp_maes.append(compute_rate_metrics(pipe_t.est_resp_brpm, true_resp_win).mae)
            heart_maes.append(compute_rate_metrics(pipe_t.est_heart_bpm, true_heart_win).mae)

        entries.append(
            SnrSweepEntry(
                snr_db=snr_db,
                heart_mae_mean=float(np.mean(heart_maes)),
                heart_mae_std=float(np.std(heart_maes)),
                resp_mae_mean=float(np.mean(resp_maes)),
                resp_mae_std=float(np.std(resp_maes)),
            )
        )
    return entries


def plot_snr_sweep(
    sweep: list[SnrSweepEntry],
    n_trials: int,
    out_path: Path,
) -> None:
    """Figure 6: Heart-rate (and respiration-rate) MAE vs post-Range-FFT SNR."""
    snrs = np.array([e.snr_db for e in sweep])
    hr_mean = np.array([e.heart_mae_mean for e in sweep])
    hr_std = np.array([e.heart_mae_std for e in sweep])
    rr_mean = np.array([e.resp_mae_mean for e in sweep])
    rr_std = np.array([e.resp_mae_std for e in sweep])

    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.axvspan(
        snrs[0] - 0.8,
        4.5,
        color=C_ORANGE,
        alpha=0.10,
        label="Phase-unwrapping breakdown region (SNR < 5 dB)",
    )
    ax.axhline(2.0, color=C_GREEN, ls=":", lw=1.4, label="2.0 bpm reference threshold")
    ax.errorbar(
        snrs,
        hr_mean,
        yerr=hr_std,
        color=C_RED,
        marker="o",
        lw=2.0,
        capsize=4,
        label=f"Heart-rate MAE (mean ± std, {n_trials} seeds)",
    )
    ax.errorbar(
        snrs,
        rr_mean,
        yerr=rr_std,
        color=C_BLUE,
        marker="s",
        ls="--",
        lw=1.6,
        capsize=4,
        label=f"Respiration-rate MAE (mean ± std, {n_trials} seeds)",
    )

    ax.set_xlabel("Post-Range-FFT Target Bin SNR (dB)")
    ax.set_ylabel("Mean Absolute Error (beats/min or breaths/min)")
    ax.set_title("Vital-Sign Estimation Error vs. Post-Range-FFT SNR")
    ax.set_xlim(snrs[0] - 0.8, snrs[-1] + 0.8)
    ax.set_ylim(bottom=0.0)
    ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def format_metrics_report(
    cfg: RadarConfig,
    pipe: PipelineResult,
    true_center: complex,
    arc_slice: slice,
    disp_rmse_mm: float,
    resp_metrics: RateMetrics,
    heart_metrics: RateMetrics,
    naive_heart_metrics: RateMetrics,
    sweep: list[SnrSweepEntry],
    runtime_s: float,
) -> str:
    """Build a concise plain-text report for stdout and figures/metrics.txt."""
    center_err = abs(pipe.circle_center - true_center)
    full_mean_err = abs(complex(np.mean(pipe.iq_raw)) - true_center)
    arc_mean = complex(np.mean(pipe.iq_raw[arc_slice]))
    arc_mean_err = abs(arc_mean - true_center)

    lines = [
        "=== 60 GHz FMCW Vital-Sign Extraction Metrics ===",
        "",
        "Radar & Scene Parameters:",
        f"  Center frequency f_c       : {cfg.center_freq_hz / 1e9:.2f} GHz",
        f"  Wavelength lambda          : {cfg.wavelength_mm:.3f} mm",
        f"  Bandwidth B                : {cfg.bandwidth_hz / 1e9:.2f} GHz",
        f"  Range resolution delta_R   : {cfg.range_resolution_m * 100.0:.2f} cm",
        f"  Phase sensitivity 4pi/lam  : {cfg.phase_per_mm_rad:.3f} rad/mm",
        f"  Slow-time frame rate       : {cfg.frame_rate_hz:.1f} Hz (duration {cfg.duration_s:.0f} s)",
        f"  Max unambiguous velocity   : {cfg.max_unambiguous_velocity_mm_per_s:.2f} mm/s",
        f"  Nominal post-FFT SNR       : {cfg.snr_db:.1f} dB (seed={cfg.seed})",
        "",
        "Nominal Run Results:",
        f"  True subject range         : {cfg.subject_range_m:.3f} m",
        f"  Selected range bin         : #{pipe.selected_bin} ({pipe.selected_range_m:.3f} m)",
        f"  True IQ static DC offset   : {true_center.real:+.4f} {true_center.imag:+.4f}j",
        f"  Circle-fit center          : {pipe.circle_center.real:+.4f} {pipe.circle_center.imag:+.4f}j (err = {center_err:.4f})",
        f"  Simple-mean DC (90 s)      : {np.mean(pipe.iq_raw).real:+.4f} {np.mean(pipe.iq_raw).imag:+.4f}j (err = {full_mean_err:.4f})",
        f"  Simple-mean DC (partial arc): {arc_mean.real:+.4f} {arc_mean.imag:+.4f}j (err = {arc_mean_err:.4f})",
        f"  Displacement RMSE          : {disp_rmse_mm:.4f} mm",
        "",
        "Rate Accuracy (20 s window, 1 s step):",
        (
            f"  Respiration rate           : MAE = {resp_metrics.mae:.3f} brpm, "
            f"RMSE = {resp_metrics.rmse:.3f} brpm, Max = {resp_metrics.max_abs_err:.3f} brpm"
        ),
        (
            f"  Heart rate (harmonic rej.) : MAE = {heart_metrics.mae:.3f} bpm, "
            f"RMSE = {heart_metrics.rmse:.3f} bpm, Max = {heart_metrics.max_abs_err:.3f} bpm"
        ),
        (
            f"  Heart rate (naive peak)    : MAE = {naive_heart_metrics.mae:.3f} bpm, "
            f"RMSE = {naive_heart_metrics.rmse:.3f} bpm, Max = {naive_heart_metrics.max_abs_err:.3f} bpm"
        ),
        "",
        "SNR Sweep (mean +/- std over 5 deterministic seeds per SNR):",
        "  SNR (dB) | Heart MAE (bpm)  | Resp MAE (brpm)",
        "  ---------+------------------+----------------",
    ]
    for entry in sweep:
        lines.append(
            f"  {entry.snr_db:8.1f} | {entry.heart_mae_mean:6.2f} +/- {entry.heart_mae_std:5.2f} | "
            f"{entry.resp_mae_mean:5.2f} +/- {entry.resp_mae_std:4.2f}"
        )

    lines.extend(["", f"Total demo runtime: {runtime_s:.2f} s"])
    return "\n".join(lines) + "\n"


def main() -> None:
    """Run the full nominal demo + SNR sweep and save all outputs."""
    t0 = time.perf_counter()
    _configure_matplotlib()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    cfg = RadarConfig()
    sim = simulate_fmcw_recording(cfg)
    pipe = run_processing_pipeline(sim.beat_matrix, cfg, reject_harmonics=True)

    # Exact noiseless static DC offset in the selected range bin
    static_rp, _ = compute_range_profile(
        sim.static_beat_frame[np.newaxis, :],
        range_resolution_m=cfg.range_resolution_m,
    )
    true_center = complex(static_rp[0, pipe.selected_bin])
    arc_slice = _find_monotonic_arc_slice(pipe.unwrapped_phase_rad, n_pts=8)

    # Baseline comparison without harmonic rejection
    _, _, naive_heart_bpm = estimate_rates_sliding_window(
        resp_sig=pipe.resp_signal_mm,
        heart_sig=pipe.heart_signal_mm,
        cfg=cfg,
        reject_harmonics=False,
    )

    # Ground-truth alignment and error statistics
    true_disp_zero_mean = sim.true_displacement_mm - np.mean(sim.true_displacement_mm)
    disp_rmse_mm = float(np.sqrt(np.mean((pipe.displacement_mm - true_disp_zero_mean) ** 2)))

    true_resp_win = _interpolate_ground_truth(
        sim.time_s, sim.true_resp_brpm, pipe.window_centers_s
    )
    true_heart_win = _interpolate_ground_truth(
        sim.time_s, sim.true_heart_bpm, pipe.window_centers_s
    )

    resp_metrics = compute_rate_metrics(pipe.est_resp_brpm, true_resp_win)
    heart_metrics = compute_rate_metrics(pipe.est_heart_bpm, true_heart_win)
    naive_heart_metrics = compute_rate_metrics(naive_heart_bpm, true_heart_win)

    # SNR sweep resolving the phase-unwrapping threshold around 2-6 dB
    snr_values_db = (-2.0, 2.0, 4.0, 6.0, 10.0, 14.0, 18.0, 24.0)
    n_trials = 5
    sweep = run_snr_sweep(cfg, snr_values_db=snr_values_db, n_trials=n_trials)

    # Generate all 6 required figures
    plot_range_profile(cfg, pipe, FIGURES_DIR / "range_profile.png")
    plot_iq_arc(pipe, true_center, arc_slice, FIGURES_DIR / "iq_arc.png")
    plot_displacement(sim, pipe, disp_rmse_mm, FIGURES_DIR / "displacement.png")
    plot_spectra(cfg, sim, pipe, FIGURES_DIR / "spectra.png")
    plot_rates_over_time(
        sim,
        pipe,
        naive_heart_bpm,
        resp_metrics,
        heart_metrics,
        naive_heart_metrics,
        FIGURES_DIR / "rates_over_time.png",
    )
    plot_snr_sweep(sweep, n_trials=n_trials, out_path=FIGURES_DIR / "snr_sweep.png")

    runtime_s = time.perf_counter() - t0
    report = format_metrics_report(
        cfg=cfg,
        pipe=pipe,
        true_center=true_center,
        arc_slice=arc_slice,
        disp_rmse_mm=disp_rmse_mm,
        resp_metrics=resp_metrics,
        heart_metrics=heart_metrics,
        naive_heart_metrics=naive_heart_metrics,
        sweep=sweep,
        runtime_s=runtime_s,
    )
    (FIGURES_DIR / "metrics.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
