# Contactless Vital-Sign Extraction from Simulated 60 GHz FMCW Radar

A compact, reproducible Python implementation of respiration and heart-rate extraction from a simulated 60 GHz FMCW radar observing a seated subject at ~1 m.

## Motivation

Contactless vital-sign sensing measures chest-wall micro-displacements caused by breathing (millimeter scale) and cardiac activity (sub-millimeter scale) without electrodes, cuffs, or camera privacy concerns. Applications include sleep and ICU monitoring, automotive driver-state sensing, and elder care. Millimeter-wave FMCW radar is well suited to this task because its short wavelength converts sub-millimeter chest motion into easily measurable slow-time phase shifts while bandwidth resolves the subject from surrounding static clutter.

## Signal Processing Chain

```text
FMCW I/Q Beat Matrix [M frames x N_f samples]
       │
       ▼  1. Hann-windowed Range FFT (per frame)
Range Profiles X[m, k]
       │
       ▼  2. Subject bin selection (max complex slow-time variance in [0.4, 2.5] m)
Complex Slow-Time Signal s[m] = C_static + A * exp(j * phi[m]) + n[m]
       │
       ▼  3. Static DC offset removal (least-squares circle fitting: Kasa init + geometric LS)
Centered IQ Signal s_c[m]
       │
       ▼  4. Phase extraction & unwrapping: atan2 -> unwrap -> x_hat(t) = lambda * phi / (4*pi)
Chest Displacement x_hat(t) [mm]
       │
       ├──► 5a. Zero-phase Butterworth BP (0.1–0.6 Hz) ──► Sliding-window FFT + parabolic peak ──► Respiration Rate (brpm)
       │                                                            │
       │                                                            ▼ (harmonic guard zones k * f_r, k = 2, 3, 4)
       └──► 5b. Zero-phase Butterworth BP (0.8–2.5 Hz) ──► Sliding-window FFT + harmonic rejection ──► Heart Rate (bpm)
```

## Key Physics and Equations

### Range Resolution and Slow-Time Phase

For an FMCW chirp with center frequency $f_c = 60\text{ GHz}$ ($\lambda = c/f_c \approx 5.00\text{ mm}$) and sweep bandwidth $B = 4\text{ GHz}$, the range resolution is:

$$\Delta R = \frac{c}{2 B} \approx 3.75\text{ cm}$$

Chest motion ($|x(t)| \lesssim 5\text{ mm} \ll \Delta R$) stays inside a single range bin, so it is measured via the slow-time carrier phase of that bin rather than range-bin migration:

$$\varphi(t) = \frac{4\pi \left(R_0 + x(t)\right)}{\lambda}$$

The two-way phase sensitivity at $60\text{ GHz}$ is:

$$\frac{d\varphi}{dx} = \frac{4\pi}{\lambda} \approx 2.515\text{ rad/mm}$$

Consequently, a heartbeat with displacement amplitude $A_h = 0.20\text{ mm}$ produces a phase modulation of:

$$\Delta\varphi_h = \frac{4\pi}{\lambda} A_h \approx 2.515\text{ rad/mm} \times 0.20\text{ mm} \approx 0.503\text{ rad} \approx 28.8^\circ$$

That is why $60\text{ GHz}$ radar can resolve a $0.2\text{ mm}$ heartbeat in the slow-time phase even though the radar's range resolution is $3.75\text{ cm}$ (nearly $200\times$ coarser).

### Phase Wrapping and the Unwrapping Condition

For respiration with amplitude $A_r = 4.5\text{ mm}$ (plus harmonics, $\approx 9\text{ mm}$ peak-to-peak), the total phase excursion exceeds $22\text{ rad}$ ($\approx 3.6$ full $2\pi$ cycles). Because `atan2(Q, I)` returns principal values in $[-\pi, \pi]$, the raw phase wraps repeatedly and must be unwrapped before converting back to displacement via $\hat{x}(t) = \frac{\lambda}{4\pi}\varphi_{\text{unwrap}}(t)$.

Unwrapping succeeds reliably only if consecutive slow-time frames satisfy the phase-sampling condition:

$$|\Delta \varphi_m| = |\varphi(t_m) - \varphi(t_{m-1})| < \pi \iff |v_{\text{chest}}| < \frac{\lambda f_{\text{slow}}}{4}$$

At $f_{\text{slow}} = 20\text{ Hz}$ and $\lambda \approx 5.00\text{ mm}$, the maximum unambiguous radial velocity is $v_{\max} \approx 25.0\text{ mm/s}$, comfortably above quiet breathing speeds ($\sim 10\text{ mm/s}$). When SNR drops below $\sim 5\text{ dB}$, complex noise pushes samples across the origin and triggers $\pm 2\pi$ cycle slips that corrupt the unwrapped waveform.

### Why Circle Fitting Beats Mean Subtraction for IQ DC Offset Removal

Static clutter in the subject's range bin (chair backrest, stationary torso, antenna leakage) adds a complex DC offset $C_{\text{static}}$ that shifts the IQ trajectory away from the origin. Simply subtracting the arithmetic sample mean is biased:

- On a partial circular arc (short observation or shallow breathing), the sample mean lies inside the chord toward the arc midpoint rather than at the circle center.
- Even over multiple full revolutions, sinusoidal chest motion spends more time near inhalation/exhalation turning points, biasing the mean by $r J_0(4\pi A_r / \lambda) e^{j\varphi_0} \neq 0$.

Instead, we estimate the circle center via a closed-form Kåsa algebraic fit followed by bounded geometric least-squares refinement (`fit_circle_least_squares`).

### Respiration Harmonic Rejection in the Heart Band

Non-sinusoidal breathing ($A_r \approx 4.5\text{ mm}$) generates harmonics $k f_r$ whose 3rd or 4th order can fall inside the $0.8\text{–}2.5\text{ Hz}$ heart band with amplitude rivaling or exceeding the $0.20\text{ mm}$ heartbeat. Here, the breathing rate $\hat{f}_r$ is estimated first, and candidate peaks in the heart band within $\pm 0.06\text{ Hz}$ of $k\hat{f}_r$ ($k \in \{2, 3, 4\}$) are excluded before selecting the strongest remaining peak with parabolic log-magnitude interpolation. Limiting rejection to $k \le 4$ avoids carving up the entire heart band with negligible higher-order harmonics; if all candidates fall inside guard zones, the estimator falls back to the strongest in-band peak.

## Results (Nominal Run & SNR Sweep)

All figures and numbers below come from a deterministic run (`seed = 42`, $T = 90\text{ s}$, post-Range-FFT SNR $= 18\text{ dB}$, respiration drifting $16.2 \to 17.7\text{ brpm}$, heart rate drifting $70 \to 85\text{ bpm}$ with mild HRV).

### Summary Metrics

| Metric | Value | Notes |
| --- | --- | --- |
| Center frequency $f_c$ / wavelength $\lambda$ | $60.00\text{ GHz}$ / $4.997\text{ mm}$ | Phase sensitivity $2.515\text{ rad/mm}$ |
| Bandwidth $B$ / range resolution $\Delta R$ | $4.00\text{ GHz}$ / $3.75\text{ cm}$ | $N_f = 128$, $R_{\max} = 4.80\text{ m}$ |
| Selected range bin | `#27` ($1.012\text{ m}$) | Closest bin to true $1.000\text{ m}$ despite $2.80\text{ m}$ wall |
| IQ DC center error (circle fit) | $0.0175$ | vs. $0.0364$ (90 s mean) and $0.4021$ (0.35 s arc mean) |
| Chest displacement RMSE | $0.0385\text{ mm}$ | Unwrapped estimate vs. true displacement |
| Respiration rate MAE / RMSE / Max | $0.002$ / $0.002$ / $0.008\text{ brpm}$ | 20 s sliding window, 1 s step |
| Heart rate MAE / RMSE / Max (harmonic rej.) | $0.183$ / $0.207$ / $0.350\text{ bpm}$ | Rejecting $k\hat{f}_r$ ($k=2,3,4$) |
| Heart rate MAE / RMSE / Max (naive peak) | $26.668$ / $26.815$ / $32.449\text{ bpm}$ | Locks onto $3 f_r$ ($\sim 50\text{ bpm}$) |

### SNR Sweep (Mean $\pm$ Std over 5 Deterministic Seeds)

| Post-Range-FFT SNR (dB) | Heart-Rate MAE (bpm) | Respiration-Rate MAE (brpm) |
| ---: | ---: | ---: |
| $-2.0$ | $13.44 \pm 2.26$ | $0.83 \pm 0.69$ |
| $2.0$ | $6.45 \pm 4.42$ | $0.12 \pm 0.03$ |
| $4.0$ | $2.66 \pm 1.95$ | $0.06 \pm 0.02$ |
| $6.0$ | $0.44 \pm 0.32$ | $0.03 \pm 0.02$ |
| $10.0$ | $0.19 \pm 0.01$ | $0.00 \pm 0.00$ |
| $14.0$ | $0.17 \pm 0.02$ | $0.00 \pm 0.00$ |
| $18.0$ | $0.17 \pm 0.01$ | $0.00 \pm 0.00$ |
| $24.0$ | $0.18 \pm 0.00$ | $0.00 \pm 0.00$ |

## Diagnostic Figures

### 1. Range Profile and Automatic Subject Bin Selection
Static clutter (the back wall at $2.80\text{ m}$ and desk at $0.60\text{ m}$) dominates the mean magnitude profile, whereas complex slow-time variance isolates the breathing subject at bin `#27` ($1.01\text{ m}$).

![Range profile and slow-time variance](figures/range_profile.png)

### 2. IQ Trajectory and Least-Squares Circle Fitting
Co-located static clutter shifts the raw IQ circle away from the origin. Least-squares circle fitting recovers the true DC offset closely, whereas simple mean subtraction is strongly biased on a partial arc.

![IQ trajectory before and after DC offset removal](figures/iq_arc.png)

### 3. Phase Unwrapping and Chest Displacement Recovery
Wrapped phase exhibits sharp $\pm\pi$ discontinuities several times per breath; unwrapping recovers the chest waveform to $0.039\text{ mm}$ RMSE. In the heart band ($0.8\text{–}2.5\text{ Hz}$), beating arises from the 3rd respiration harmonic overlapping the filter passband.

![Wrapped phase and unwrapped chest displacement](figures/displacement.png)

### 4. Displacement Spectrum and Harmonic Rejection
In a representative 20 s window ($35\text{–}55\text{ s}$), the 3rd respiration harmonic ($0.85\text{ Hz}$) is stronger than the heartbeat ($1.32\text{ Hz}$). Masking narrow guard zones around $k\hat{f}_r$ cleanly selects the true cardiac peak.

![Displacement spectrum and zoomed heart band](figures/spectra.png)

### 5. Estimated vs. Ground-Truth Rates Over Time
Both respiration rate ($16.2 \to 17.7\text{ brpm}$) and time-varying heart rate ($70 \to 85\text{ bpm}$ with HRV) are tracked accurately across the recording, whereas naive peak picking locks onto $3 f_r$.

![Vital-sign rates over time](figures/rates_over_time.png)

### 6. Heart-Rate Error vs. Post-Range-FFT SNR
Below $\sim 5\text{ dB}$ post-Range-FFT SNR, noise-induced phase-unwrapping cycle slips cause heart-rate error to rise steeply; above $6\text{ dB}$, heart-rate MAE stays below $0.5\text{ bpm}$.

![Heart-rate and respiration-rate MAE vs SNR](figures/snr_sweep.png)

## Project Structure

- [`config.py`](config.py) — Frozen `RadarConfig` dataclass and derived physical parameters ($\lambda$, $\Delta R$, $4\pi/\lambda$, $v_{\max}$).
- [`simulate.py`](simulate.py) — Center-referenced 60 GHz FMCW beat-signal simulator with non-sinusoidal respiration, drifting heart rate (HRV), static clutter, and calibrated complex AWGN.
- [`processing.py`](processing.py) — Modular processing steps: Range FFT, complex-variance bin selection, Kåsa + geometric circle fitting, phase unwrapping (plus optional phase differencing), zero-phase SOS Butterworth filters, parabolic spectral peak interpolation, and harmonic rejection.
- [`run_demo.py`](run_demo.py) — End-to-end deterministic demo, SNR sweep, figure generation, and metrics report.
- [`tests/test_vital_signs.py`](tests/test_vital_signs.py) — Pytest unit and integration tests.
- [`figures/`](figures/) — Generated PNG figures and [`metrics.txt`](figures/metrics.txt).

## How to Run

From inside `02_vital_signs/`:

```bash
# Run the full simulation, processing chain, SNR sweep, and regenerate figures/
../.venv/bin/python run_demo.py

# Run unit and integration tests
../.venv/bin/python -m pytest -q
```

## Limitations

- **The numbers are optimistic:** The simulated rates change slowly and smoothly and the noise is white, so the sub-bpm errors above show that the chain is implemented correctly, not how it would perform on a real person. Errors of several bpm are typical on real measurements.
- **Simulation only:** Data are generated from an idealized point-scatterer FMCW model; real radar hardware adds phase noise, I/Q imbalance, thermal drift, and non-ideal antenna patterns.
- **Single still subject:** Assumes one stationary seated person inside a known range window (`0.4–2.5 m`). Multi-person scenes require beamforming (MIMO angle estimation) and tracking.
- **No random body motion (RBM) compensation:** Large torso or limb movements violate $|\Delta\varphi| < \pi$, shift the target across range bins, and overwhelm the $0.2\text{ mm}$ cardiac signal.
- **No multipath or chest-surface modeling:** The chest is treated as a single point target without multipath reflections, clothing/aspect-angle losses, or spatial phase variation across the thorax.
- **Harmonic overlap edge case:** Spectral masking around $k\hat{f}_r$ cannot separate the heartbeat if the true heart rate coincides directly with a strong respiration harmonic ($f_h \approx k f_r$).

## Next Steps

1. **Clinical dataset validation:** Evaluate and adapt the chain on a public clinical radar vital-sign dataset with synchronized ECG and respiration reference sensors, such as Schellenberger et al. (*Scientific Data*, 2020, *"A dataset of clinical recordings of radar vital signs"*), adding RBM detection/rejection and harmonic-canceling time-domain models (e.g., adaptive comb filtering or Kalman tracking).
2. **Embedded real-time implementation:** Port the fixed-window Range FFT, recursive DC-offset tracking, SOS IIR filtering, and peak estimation to C/C++ (fixed-point or single-precision float) on a microcontroller / DSP paired with a 60 GHz radar transceiver (e.g., Infineon BGT60 or TI IWR6843).
