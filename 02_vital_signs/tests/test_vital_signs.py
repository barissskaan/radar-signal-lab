"""Unit and integration tests for FMCW radar vital-sign extraction."""

from __future__ import annotations

import math
import numpy as np
import pytest

from config import RadarConfig
from processing import (
    compute_range_profile,
    compute_rate_metrics,
    extract_displacement,
    fit_circle_least_squares,
    phase_difference,
    run_processing_pipeline,
    select_subject_range_bin,
)
from simulate import simulate_fmcw_recording


def test_derived_radar_parameters() -> None:
    """Derived physical parameters match standard 60 GHz / 4 GHz FMCW equations."""
    cfg = RadarConfig()
    assert math.isclose(cfg.wavelength_mm, 4.99654, rel_tol=1e-4)
    assert math.isclose(cfg.range_resolution_m, 0.037474, rel_tol=1e-4)
    assert math.isclose(cfg.phase_per_mm_rad, 4.0 * math.pi / cfg.wavelength_mm, rel_tol=1e-9)
    # 0.2 mm heartbeat produces ~0.503 rad at 60 GHz
    assert math.isclose(0.20 * cfg.phase_per_mm_rad, 0.503, abs_tol=0.005)
    assert math.isclose(cfg.max_unambiguous_velocity_mm_per_s, 24.98, abs_tol=0.05)


def test_phase_unwrapping_recovers_known_displacement() -> None:
    """(a) Phase extraction + unwrapping recover a multi-radian known displacement."""
    cfg = RadarConfig()
    t = np.arange(600, dtype=np.float64) / cfg.frame_rate_hz  # 30 s at 20 Hz

    # +/- 6 mm respiration + 0.25 mm heartbeat => > 30 rad peak-to-peak (> 4 wraps)
    true_disp_m = (6.0 * np.sin(2.0 * np.pi * 0.25 * t) + 0.25 * np.sin(2.0 * np.pi * 1.25 * t)) * 1e-3
    true_phase = (4.0 * np.pi / cfg.wavelength_m) * (cfg.subject_range_m + true_disp_m)
    iq_centered = 0.9 * np.exp(1j * true_phase)

    wrapped, unwrapped, est_disp_m = extract_displacement(iq_centered, wavelength_m=cfg.wavelength_m)

    # Confirm wrapping actually occurred on the raw atan2 phase
    assert np.max(np.abs(wrapped)) <= np.pi + 1e-12
    assert np.ptp(unwrapped) > 4.0 * 2.0 * np.pi

    true_zero_mean_mm = (true_disp_m - np.mean(true_disp_m)) * 1e3
    est_mm = est_disp_m * 1e3
    assert np.max(np.abs(est_mm - true_zero_mean_mm)) < 1e-6

    # Optional phase differencing preserves instantaneous frequency proportionality
    dphi_dt = phase_difference(unwrapped, fs_hz=cfg.frame_rate_hz)
    assert dphi_dt.shape == unwrapped.shape
    assert np.all(np.isfinite(dphi_dt))


def test_circle_fit_recovers_known_center_on_partial_arc() -> None:
    """(b) Circle fit accurately recovers center on a noisy partial arc where mean fails."""
    rng = np.random.default_rng(123)
    true_center = complex(1.35, -0.90)
    true_radius = 0.80

    # Partial 115-degree arc: simple sample mean is strongly biased toward the arc midpoint
    angles = np.linspace(0.25, 2.25, 400)
    noise = rng.normal(0.0, 0.008, size=angles.shape) + 1j * rng.normal(0.0, 0.008, size=angles.shape)
    iq_arc = true_center + true_radius * np.exp(1j * angles) + noise

    est_center, est_radius = fit_circle_least_squares(iq_arc)
    naive_mean = complex(np.mean(iq_arc))

    assert abs(est_center - true_center) < 0.015
    assert abs(est_radius - true_radius) < 0.015
    # Verify simple mean really is heavily biased on this arc
    assert abs(naive_mean - true_center) > 0.50


@pytest.mark.parametrize("target_range_m", [1.00, 1.65])
def test_range_bin_selection_finds_subject(target_range_m: float) -> None:
    """(d) Slow-time complex variance selects the subject despite stronger static clutter."""
    cfg = RadarConfig(subject_range_m=target_range_m, snr_db=20.0, seed=7)
    sim = simulate_fmcw_recording(cfg)
    range_profiles, range_axis_m = compute_range_profile(
        sim.beat_matrix, range_resolution_m=cfg.range_resolution_m
    )
    selected_bin, _ = select_subject_range_bin(
        range_profiles,
        range_axis_m,
        min_range_m=cfg.range_search_min_m,
        max_range_m=cfg.range_search_max_m,
    )

    expected_bin = int(np.argmin(np.abs(range_axis_m - target_range_m)))
    assert selected_bin == expected_bin
    assert abs(range_axis_m[selected_bin] - target_range_m) <= 0.5 * cfg.range_resolution_m + 1e-9


def test_clean_signal_recovers_rates_within_2_per_minute() -> None:
    """(c) Clean signal yields respiration and heart rate within +/- 2 per minute."""
    cfg = RadarConfig(snr_db=30.0, displacement_noise_mm=0.0, seed=99)
    sim = simulate_fmcw_recording(cfg)
    pipe = run_processing_pipeline(sim.beat_matrix, cfg, reject_harmonics=True)

    true_resp_win = np.interp(pipe.window_centers_s, sim.time_s, sim.true_resp_brpm)
    true_heart_win = np.interp(pipe.window_centers_s, sim.time_s, sim.true_heart_bpm)

    resp_metrics = compute_rate_metrics(pipe.est_resp_brpm, true_resp_win)
    heart_metrics = compute_rate_metrics(pipe.est_heart_bpm, true_heart_win)

    assert resp_metrics.mae < 1.0
    assert resp_metrics.max_abs_err < 2.0
    assert heart_metrics.mae < 1.0
    assert heart_metrics.max_abs_err < 2.0


def test_harmonic_rejection_avoids_respiration_harmonic_in_heart_band() -> None:
    """Harmonic rejection tracks true heartbeat even when 3*f_r dominates the heart band."""
    cfg = RadarConfig(snr_db=25.0, displacement_noise_mm=0.0, seed=11)
    sim = simulate_fmcw_recording(cfg)

    pipe_with = run_processing_pipeline(sim.beat_matrix, cfg, reject_harmonics=True)
    pipe_naive = run_processing_pipeline(sim.beat_matrix, cfg, reject_harmonics=False)

    true_heart_win = np.interp(pipe_with.window_centers_s, sim.time_s, sim.true_heart_bpm)
    mae_with = compute_rate_metrics(pipe_with.est_heart_bpm, true_heart_win).mae
    mae_naive = compute_rate_metrics(pipe_naive.est_heart_bpm, true_heart_win).mae

    assert mae_with < 1.0
    assert mae_naive > 10.0  # Naive picker locks onto 3*f_r (~50 bpm) instead of 70-85 bpm
