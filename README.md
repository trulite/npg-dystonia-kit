# npg-dystonia-kit

Zero-surgery, pure-NumPy closed-loop surface EMG toolkit for **dystonic cerebral palsy** — built for the wireless battery-powered **NPG Lite Beast Pack** (ESP32-C6 + 6-ch BioAmp + `VibZ+` haptic motor), a **pillow-safe 2-piece adjustable TPU neckband** (`hardware/pillow_safe_adjustable_band.scad`), and standard Android tablet speakers (no headsets needed).

> **Research & Assistive Prototype Disclaimer:** This repository is for educational, signal-processing, and non-electrical assistive prototyping only (passive battery-powered EMG sensing + gentle mechanical vibration cues). It is **not** a medical device. Never connect skin electrodes to wall-powered hardware, and never apply DIY electrical stimulation to the head, neck, or body.

## Architecture

```text
  [NPG Lite Beast Pack (6-ch BLE, Battery-Only) + Pillow-Safe Adjustable TPU Neckband]
                       │
                       ▼  (250 Hz, 0.9 µs/sample causal biquads — ESP32-C6 ready)
  [50/60 Hz Notch ─► 20 Hz HP ─► Rectify abs(x) ─► 4–12 Hz Dystonic vs. 0–3 Hz Voluntary]
                       │
         ┌─────────────┴───────────────────────────────────┐
         ▼                                                 ▼
  [HDM 1-Shot Matcher + Click Gate]           [Sham-Controlled Discounted Bandit]
  • Strips 4–12 Hz co-contraction bursts      • Mandatory 20% SILENT_SHAM control
  • Passes clean intent ─► Android YouTube    • 40–100 Hz VibZ+ cues on neck/wrist band
    (normal tablet speakers — pillow-safe!)   • 150 ms buzz-blanking guard (ignores TPU shake)
                                              • Scores 0.15–4 s (penalizes rebound, auto-bans TVR)
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v test_suite.py
```

### 1. Compare Healthy Baseline (`you.csv`) vs. Target (`him.csv`)
Export 4-channel CSVs from Chords-Python (`ch1=neck/shoulder, ch2=opp_back, ch3=forearm_flex, ch4=forearm_ext`):

```bash
python analyze_monday.py \
  --you you.csv \
  --him him.csv \
  --fs 250 \
  --mains 50 \
  --out monday_report.html
```

Outputs electrode quality flags, 4–12 Hz cross-muscle coherence, Neck→Forearm spark lag (Case A vs. Case B), and a standalone HTML SVG report.

### 2. Run the Step-by-Step AM Demodulator & Bandit Benchmarks

```bash
python simulate_demodulator.py   # 4-stage AM demodulation + 50 Hz hum rejection
python benchmark_sim.py          # Healthy vs. 6 Hz lock + Active/Null-World Bandit
```

### 3. 3D-Printable Pillow-Safe Adjustable Neckband
Open `hardware/pillow_safe_adjustable_band.scad` in OpenSCAD to export two flat-printing 85A/95A TPU mirror side-arms joined behind the neck by a flat `1 mm` micro-Velcro bridge (`±5 cm` sizing, zero rear buckle against pillows).

*(Optional experimental audio cues: `shokz_taps.py` generates smooth 55–60 Hz bone-conduction WAVs for upright users, though skipping headsets is preferred for bed/pillow comfort.)*

### 4. Validate on Real Public Human EMG (Optional)
- `real_grabmyo_eval.py`: Pure-NumPy WFDB reader for **PhysioNet GRABMyo 1.0.2** forearm EMG.
- `real_cp_vs_td_eval.py`: Pure-NumPy BioSemi 24-bit BDF reader for **NEMAR `NM001358`** (Cerebral Palsy vs. Typically Developing controls).
- `replay_action_sim.py`: 250 Hz sample-by-sample causal streaming replay (`0.9 µs/sample`).

## Modules

| File | Purpose |
| :--- | :--- |
| `dsp.py` | Pure-NumPy causal & zero-phase IIR biquads, AM demodulator, Welch coherence, lag estimator |
| `bandit_hdm.py` | 1-shot cosine `HDMPrototypeMatcher` + `ShamControlledBandit` (20% sham, rebound penalty, auto-ban) |
| `analyze_monday.py` | CLI + zero-dependency HTML report comparing baseline vs. target Chords CSVs |
| `replay_action_sim.py` | Sample-by-sample 250 Hz causal YouTube click gate + 150 ms buzz-blanking Bandit replay |
| `hardware/pillow_safe_adjustable_band.scad` | 3D-printable 2-piece open-front TPU neckband (flat micro-Velcro rear bridge, pillow-safe) |
| `shokz_taps.py` | Optional click-free 55–60 Hz stereo bone-conduction WAV generator (for upright use) |
| `benchmark_sim.py` | Semi-synthetic broadband EMG + wandering 6 Hz lock + Null-World Bandit tests |
| `test_suite.py` | Pytest verification suite (`8/8` passing) |
