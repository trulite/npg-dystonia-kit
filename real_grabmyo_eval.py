"""Run the AM EMG Demodulator on REAL human forearm EMG from PhysioNet GRABMyo 1.0.2.

Tests two things cleanly:
  1. Pure real untouched human forearm EMG (GRABMyo participant 1, 32-ch @ 2048 Hz -> 256 Hz):
     checks real-skin 4-12 Hz power & cross-muscle coherence (opposing forearm sites F1 vs F5).
  2. Clean semi-synthetic dystonia using REAL GRABMyo biological EMG as the carrier:
     AM-modulates real human motor-unit activity with a wandering 5.6-6.4 Hz CNS drive
     shifted by +180 ms + 50 Hz mains hum + 0.7 Hz drift, then verifies exact lag & separation.
"""

from __future__ import annotations

import os
import re
import numpy as np

from dsp import (
    am_demodulate_emg,
    biquad_zero_phase,
    design_lowpass,
    estimate_envelope_lag_ms,
    welch_coherence_band,
)


def load_wfdb_16(hea_path: str) -> tuple[np.ndarray, float, list[str]]:
    """Pure-NumPy reader for WFDB format-16 (.hea + .dat) files."""
    with open(hea_path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]

    header = lines[0].split()
    n_sig = int(header[1])
    fs = float(header[2])
    n_samples = int(header[3])

    gains = np.ones(n_sig, dtype=np.float64)
    baselines = np.zeros(n_sig, dtype=np.float64)
    names: list[str] = []
    dat_file = os.path.splitext(hea_path)[0] + ".dat"

    for i in range(n_sig):
        parts = lines[1 + i].split()
        # e.g. "109223.811(4352)/mV"
        m = re.match(r"([0-9.eE+-]+)(?:\(([0-9+-]+)\))?", parts[2])
        if m:
            gains[i] = float(m.group(1))
            if m.group(2) is not None:
                baselines[i] = float(m.group(2))
        names.append(parts[-1])

    raw = np.fromfile(dat_file, dtype="<i2").reshape(n_samples, n_sig).astype(np.float64)
    mv = (raw - baselines[None, :]) / gains[None, :]
    return mv, fs, names


def downsample_clean(x: np.ndarray, fs_in: float, fs_out: float = 256.0) -> np.ndarray:
    """Anti-aliased decimation (2048 Hz -> 256 Hz = factor 8, matching NPG Lite)."""
    factor = int(round(fs_in / fs_out))
    lp = design_lowpass(fs_in, fc=0.42 * fs_out)
    out = np.empty((x.shape[0] // factor, x.shape[1]), dtype=np.float64)
    for c in range(x.shape[1]):
        filt = biquad_zero_phase(x[:, c], lp)
        out[:, c] = filt[::factor]
    return out


def main() -> None:
    data_dir = os.path.join(os.path.dirname(__file__), "data", "grabmyo")
    trials = []
    fs_raw = 2048.0
    names: list[str] = []
    for k in (1, 2, 3):
        mv, fs_raw, names = load_wfdb_16(os.path.join(data_dir, f"gesture10_trial{k}.hea"))
        trials.append(mv)
    mv_cat = np.vstack(trials)  # 15 seconds of real human forearm EMG @ 2048 Hz
    fs = 256.0
    emg_256 = downsample_clean(mv_cat, fs_raw, fs_out=fs)

    # 1) PURE REAL UNTOUCHED HEALTHY HUMAN EMG (You baseline)
    # Opposing forearm sites from same trial (F1 vs F5) + independent muscle (different trial)
    ch_a = emg_256[:, 0]  # Real forearm site F1
    ch_b = emg_256[:, 4]  # Real forearm site F5 (opposite side of same forearm)
    da = am_demodulate_emg(ch_a, fs, mains_hz=60.0, causal=False)
    db = am_demodulate_emg(ch_b, fs, mains_hz=60.0, causal=False)
    coh_real_forearm, _, _ = welch_coherence_band(da["rectified"], db["rectified"], fs, 4.0, 12.0)

    # Independent real biological carriers (time-disjoint trials -> zero shared 0-ms gesture!)
    t1 = downsample_clean(trials[0], fs_raw, fs_out=fs)
    t2 = downsample_clean(trials[1], fs_raw, fs_out=fs)
    t3 = downsample_clean(trials[2], fs_raw, fs_out=fs)
    # Concatenate 3x with distinct trial order per channel -> 15 s of time-disjoint real EMG
    neck_car = np.concatenate([t1[:, 0], t2[:, 0], t3[:, 0]])
    flex_car = np.concatenate([t2[:, 4], t3[:, 4], t1[:, 4]])
    ext_car = np.concatenate([t3[:, 8], t1[:, 8], t2[:, 8]])

    # Healthy independent-muscle coherence (e.g., neck vs forearm on real human EMG)
    dn_h = am_demodulate_emg(neck_car, fs, mains_hz=60.0, causal=False)
    df_h = am_demodulate_emg(flex_car, fs, mains_hz=60.0, causal=False)
    coh_real_indep, _, _ = welch_coherence_band(dn_h["rectified"], df_h["rectified"], fs, 4.0, 12.0)

    # 2) SEMI-SYNTHETIC DYSTONIA ON REAL TIME-DISJOINT GRABMYO CARRIERS (+180 ms neck lead)
    rng = np.random.default_rng(7)
    n = len(neck_car)
    t = np.arange(n, dtype=np.float64) / fs
    inst_freq = 6.0 + 0.45 * np.sin(2.0 * np.pi * 0.15 * t)
    phase = 2.0 * np.pi * np.cumsum(inst_freq) / fs
    flare_gate = np.maximum(0.0, np.sin(2.0 * np.pi * 0.22 * t)) ** 1.5
    drive = flare_gate * (0.5 * (1.0 + np.sin(phase)))
    shift = int(round(0.180 * fs))
    arm_drive = np.concatenate([np.zeros(shift), drive[:-shift]])

    # Normalize real carriers and inject AM-modulated dystonic wave + 50 Hz India hum + drift
    def inject(real_sig: np.ndarray, mod: np.ndarray) -> np.ndarray:
        s = real_sig / (np.std(real_sig) + 1e-12)
        hum = 0.6 * np.sin(2.0 * np.pi * 50.0 * t + rng.uniform(0, 2 * np.pi))
        drift = 1.0 * np.sin(2.0 * np.pi * 0.7 * t + rng.uniform(0, 2 * np.pi))
        return s * (0.25 + 1.5 * mod) + hum + drift

    neck_semi = inject(neck_car, drive)
    flex_semi = inject(flex_car, arm_drive)
    ext_semi = inject(ext_car, arm_drive)

    dn = am_demodulate_emg(neck_semi, fs, mains_hz=50.0, causal=False)
    df = am_demodulate_emg(flex_semi, fs, mains_hz=50.0, causal=False)
    de = am_demodulate_emg(ext_semi, fs, mains_hz=50.0, causal=False)

    coh_semi_nf, _, _ = welch_coherence_band(dn["rectified"], df["rectified"], fs, 4.0, 12.0)
    coh_semi_fe, _, _ = welch_coherence_band(df["rectified"], de["rectified"], fs, 4.0, 12.0)
    # Use aperiodic 4-12 Hz POWER ENVELOPE (avoids 167 ms cycle-slip of periodic 6 Hz wave!)
    lag_ms_power, lag_corr_power = estimate_envelope_lag_ms(dn["power_4_12"], df["power_4_12"], fs, max_lag_ms=400.0)
    lag_ms_wave, _ = estimate_envelope_lag_ms(dn["dystonic_4_12"], df["dystonic_4_12"], fs, max_lag_ms=400.0)

    print(f"Loaded REAL PhysioNet GRABMyo participant 1: {mv_cat.shape[0]} samples @ {fs_raw:.0f} Hz -> {n} samples @ {fs:.0f} Hz")
    print("")
    print("=== 1. PURE REAL UNTOUCHED HUMAN EMG (GRABMyo Healthy) ===")
    print(f"  Same-forearm crosstalk (F1 vs F5)    : coh = {coh_real_forearm:.3f}")
    print(f"  Independent muscles (disjoint trials): coh = {coh_real_indep:.3f}")
    print("")
    print("=== 2. REAL GRABMYO CARRIER + INJECTED 6 Hz BURSTS (+180 ms lag + 50 Hz hum) ===")
    print(f"  4-12 Hz coherence (Neck-Flex)        : {coh_semi_nf:.3f}")
    print(f"  4-12 Hz coherence (Flex-Ext)         : {coh_semi_fe:.3f}")
    print(f"  Lag on raw 4-12 Hz wave (periodic)   : {lag_ms_wave:+.1f} ms")
    print(f"  Lag on 4-12 Hz POWER env (aperiodic) : {lag_ms_power:+.1f} ms  (truth = +180.0 ms, corr = {lag_corr_power:.2f})")


if __name__ == "__main__":
    main()
