# radar-signal-lab

Small, self-contained radar signal processing experiments in Python, built while studying
Computer Engineering at RWTH Aachen (courses: Systemtheorie, Kommunikationstechnik).
Each project simulates the radar signal from first principles and then processes it the way a
real radar pipeline would.

| Project | What it does |
|---|---|
| [01 – FMCW detection & tracking](01_fmcw_detection_tracking/) | 77 GHz FMCW radar simulation → range-Doppler map → 2D CA-CFAR detection → clustering → Kalman multi-target tracking |
| [02 – Vital signs](02_vital_signs/) | 60 GHz FMCW radar, contactless respiration and heart-rate estimation from the phase of the chest reflection |

## How to run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cd 01_fmcw_detection_tracking && ../.venv/bin/python run_demo.py && ../.venv/bin/python -m pytest -q
cd ../02_vital_signs && ../.venv/bin/python run_demo.py && ../.venv/bin/python -m pytest -q
```

## Planned next

- C++ port of the range/Doppler FFT + CFAR chain with timing measurements.
- Real-time version on an STM32 Nucleo board (ARM Cortex-M4F) using CMSIS-DSP.
- Validation of the vital-sign pipeline on real measurement data.
