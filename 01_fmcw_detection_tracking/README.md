# FMCW radar simulation · range–Doppler detection and tracking

I built this simulation to follow a radar return from the dechirped samples through to a track, with intermediate plots that show where detection and association can go wrong. The 50-frame scene has an approaching pedestrian, a receding car, a cyclist that enters mid-sequence on a cross-range path, and a stationary wall.

## Processing chain

~~~text
Complex IF → [optional chirp-mean subtraction] → Hann + range FFT
     → Hann + shifted Doppler FFT → linear power → 2D CA-CFAR
     → connected-component centroids → Kalman tracker + global assignment
~~~

For an up-chirp of slope $S=B/T_c$, the dechirped tone for stationary range $R$ has frequency $f_b=2SR/c$. With the chosen dechirp convention, a receding target has positive radial velocity $v$ and adds $f_D=2v/\lambda$ to the beat frequency. The complex return has amplitude proportional to $\sqrt{\sigma}/R^2$ for RCS $\sigma$. Each burst also contains circular complex white Gaussian noise.

$$
\Delta R=\frac{c}{2B},\qquad R_{\max}=\frac{c f_s}{4S},\qquad
\lambda=\frac{c}{f_c}
$$

$$
v=\frac{\lambda\,\Delta\varphi}{4\pi T_c},\qquad
\Delta v=\frac{\lambda}{2N_c T_c},\qquad
v_{\max}=\frac{\lambda}{4T_c}
$$

Here $T_c$ is both the chirp duration and the chirp repetition interval within a burst, $N_c$ is the number of chirps per burst, and $f_s$ is the ADC sample rate. The range map retains beat frequencies $0\leq f_b<f_s/2$, so $R_{\max}$ is the nominal stationary-target limit. Detections carry physical range after subtracting the Doppler contribution from the nominal range coordinate. The Hann windows widen the main lobes relative to the nominal bin spacings listed below.

Given the mean linear power $\widehat{P}_n$ from $N$ training cells, CA-CFAR tests a cell against $\alpha\widehat{P}_n$.

$$
\alpha=N\left(P_{\mathrm{fa}}^{-1/N}-1\right)
$$

The demo uses $P_{\mathrm{fa}}=10^{-4}$ with 196 training cells and a $5\times5$ excluded guard region including the cell under test. The training window wraps in Doppler. The first and last eight range bins have incomplete windows and are left untested. Eight-connected hits yield power-weighted centroids. A Kalman filter predicts the state $[r,v]^\mathsf{T}$ with constant velocity and updates both components from each associated detection. A 99% two-degree-of-freedom chi-square gate limits the Hungarian assignment. A track confirms after three hits in its first five frames and is deleted after four consecutive misses.

## Radar parameters

| Quantity | Value |
|---|---:|
| Carrier frequency | 77.00 GHz |
| Sweep bandwidth | 300.00 MHz |
| Chirp duration and repetition interval | 40.00 µs |
| ADC samples per chirp | 256 |
| Chirps per frame | 128 |
| Frame period | 50.00 ms |
| Burst duration | 5.12 ms |
| ADC sample rate | 6.40 MS/s |
| Wavelength | 3.8934 mm |
| Chirp slope | 7.50 MHz/µs |
| Nominal range resolution | 0.4997 m |
| Maximum nominal range | 63.9557 m |
| Nominal velocity resolution | 0.3802 m/s |
| Maximum unambiguous speed | 24.3338 m/s |

## Results

| Moving-target metric (50 frames) | Demo result |
|---|---:|
| Detection probability | 100.00% (132/132) |
| False alarms per frame | 1.62 (81 total) |
| Confirmed-track range RMSE | 0.0048 m |
| Confirmed-track velocity RMSE | 0.0245 m/s |
| Track ID switches | 0 |
| Confirmed-track matches | 126/132 |

Detections and confirmed tracks are each matched one-to-one to visible moving truth, with at most one bin of error in each dimension. The assignment maximizes the number of matches, then minimizes the sum of squared errors in bin units. Unmatched detection centroids count as false alarms. RMSE uses matched confirmed tracks, including any predictions made during short gaps. An ID switch occurs when the same target's next matched track has a different ID. The six target observations without a confirmed match occur during the two-frame confirmation delay for each mover. These results come from one seeded simulation with isolated point returns. The design $P_{\mathrm{fa}}$ applies to independent exponential-power cells, while the demo uses windowed FFT bins and counts clusters per frame.

**Range–Doppler map at 1.40 s.** Circles mark CFAR centroids, crosses mark moving ground truth, and the square marks the wall position after clutter subtraction.

![Range–Doppler power map with CFAR centroids and ground truth](figures/range_doppler_map.png)

**CFAR threshold at the pedestrian's Doppler bin.** The range cut shows the signal power and the local threshold. The threshold rises where the pedestrian enters the training window.

![Signal power and CA-CFAR threshold versus nominal range](figures/cfar_slice.png)

**Static clutter suppression.** Both panels use the same power scale. Subtracting the chirp mean suppresses the wall at zero radial velocity.

![Range–Doppler maps before and after mean subtraction](figures/clutter_removal.png)

**Tracking over time.** Colored lines show ground truth, gray dots show raw detections, and dark broken lines show confirmed tracks.

![Ground truth, raw detections, and confirmed tracks in range and radial velocity](figures/tracking.png)

**Animated range–Doppler map.** Detections are circled and confirmed tracks carry an ID. The 10 fps GIF plays the 20 Hz simulation at half speed.

![Animated range–Doppler map with detections and track IDs](figures/tracking.gif)

## How to run

Run the demo and tests from this directory. The commands use the parent virtual environment with NumPy, SciPy, Matplotlib, Pillow, and pytest installed.

~~~sh
../.venv/bin/python run_demo.py
../.venv/bin/python -m pytest -q
~~~

The demo writes the figures and metrics to `figures/`. The tests cover single-target accuracy, CFAR false-alarm probability on independent noise, Kalman convergence, and the waveform formulas. [Metrics report](figures/metrics.txt)

## Limitations

- The simulator uses point targets and a single receiver channel, with no angle estimation, MIMO, or multipath. RCS is fixed and intra-burst range migration and chirp-reset transients are ignored.
- The tracker uses one-dimensional range and radial velocity. Targets that overlap in both coordinates can merge into one detection. Clusters that straddle the Doppler wrap can split.
- Mean subtraction attenuates targets near zero radial velocity. The noise-only CFAR test uses independent bins because the Hann windows and clutter filter change the statistics of the processed bins.

## Next steps

- Port the FFT and CFAR stages to C++ and measure stage latency and memory use.
- Prototype real-time execution on an STM32 with an ARM Cortex-M4 using CMSIS-DSP.
- Add angle estimation with a MIMO virtual array.
- Evaluate detection and tracking on real radar measurements.
