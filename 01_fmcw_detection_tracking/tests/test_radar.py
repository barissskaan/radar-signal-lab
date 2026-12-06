"""Check waveform calibration, detection accuracy, Pfa and filter convergence."""

import numpy as np
import pytest

from cfar import Detection, ca_cfar, cluster_detections
from processing import range_doppler
from radar_config import RadarConfig
from radar_sim import Target, simulate_frame
from tracking import MultiTargetTracker


def test_single_target_within_one_cell() -> None:
    config = RadarConfig()
    target = Target("Test target", 32.37, -8.13, 4.0)
    beat = simulate_frame(config, [target], np.random.default_rng(42))
    rd = range_doppler(beat, config, remove_clutter=True)
    hits, _ = ca_cfar(rd.power)
    detections = cluster_detections(rd, hits, config)
    strongest = max(detections, key=lambda detection: detection.power)
    assert abs(strongest.range_m - target.range_m) < config.range_resolution_m
    assert abs(strongest.velocity_mps - target.velocity_mps) < config.velocity_resolution_mps


def test_noise_only_cfar_false_alarm_probability() -> None:
    rng = np.random.default_rng(24)
    design_pfa = 2e-3
    false_alarms = tested = 0
    for _ in range(32):
        # Independent complex Gaussian bins have exponentially distributed power.
        noise = rng.standard_normal((64, 80)) + 1j * rng.standard_normal((64, 80))
        hits, threshold = ca_cfar(np.abs(noise) ** 2, pfa=design_pfa)
        false_alarms += np.count_nonzero(hits)
        tested += np.count_nonzero(np.isfinite(threshold))
    assert 0.7 * design_pfa < false_alarms / tested < 1.4 * design_pfa


def test_kalman_filter_converges_on_constant_velocity() -> None:
    rng = np.random.default_rng(7)
    dt = 0.05
    noise_std = np.array([0.30, 0.20])
    tracker = MultiTargetTracker(dt, *noise_std, acceleration_std_mps2=0.1, confirmation=(1, 1))
    errors = []
    for frame in range(50):
        truth = np.array([20.0 + 2.0 * dt * frame, 2.0])
        noise = np.array([0.7, 0.4]) if frame == 0 else rng.normal(scale=noise_std)
        measured_range, measured_velocity = truth + noise
        tracks = tracker.update([Detection(measured_range, measured_velocity, 1.0)])
        assert [track.track_id for track in tracks] == [1]
        estimate = np.array([tracks[0].range_m, tracks[0].velocity_mps])
        errors.append(estimate - truth)

    early_rmse = np.sqrt(np.mean(np.square(errors[:10]), axis=0))
    late_rmse = np.sqrt(np.mean(np.square(errors[-10:]), axis=0))
    assert np.all(late_rmse < 0.5 * early_rmse)


def test_config_derivations() -> None:
    config = RadarConfig()
    c = 299_792_458
    wavelength = c / 77e9
    assert config.wavelength_m == pytest.approx(wavelength)
    assert config.chirp_slope_hz_s == pytest.approx(300e6 / 40e-6)
    assert config.sample_rate_hz == pytest.approx(256 / 40e-6)
    assert config.burst_duration_s == pytest.approx(128 * 40e-6)
    assert config.range_resolution_m == pytest.approx(c / (2 * 300e6))
    assert config.max_range_m == pytest.approx(c * 256 / (4 * 300e6))
    assert config.velocity_resolution_mps == pytest.approx(wavelength / (2 * 128 * 40e-6))
    assert config.max_velocity_mps == pytest.approx(wavelength / (4 * 40e-6))
