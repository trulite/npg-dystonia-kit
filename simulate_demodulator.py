"""Step-by-step simulation of the AM EMG Demodulator (Raw -> Clean -> Rectified -> 4-12 Hz).

Prints exact stage-by-stage SNR / ground-truth recovery metrics and ASCII waveforms
comparing Healthy (You) vs. 6 Hz Dystonic Lock (Him) on a 250 Hz NPG Lite stream.
"""

from __future__ import annotations

import numpy as np

from dsp import am_demodulate_emg, estimate_envelope_lag_ms, welch_coherence_band
from benchmark_sim import _add_real_world_artifacts, _broadband_emg_carrier


def ascii_wave(x: np.ndarray, width: int = 64) -> str:
    """Compact 1-line sparkline of a signal."""
    blocks = " ▁▂▃▄▅▆▇█"
    idx = np.linspace(0, len(x) - 1, width).astype(int)
    s = x[idx]
    lo, hi = float(np.min(s)), float(np.max(s))
    if hi - lo < 1e-12:
        return blocks[0] * width
    norm = (s - lo) / (hi - lo)
    return "".join(blocks[int(round(v * (len(blocks) - 1)))] for v in norm)


def run_demo(fs: float = 250.0, duration_s: float = 20.0, seed: int = 10) -> None:
    rng = np.random.default_rng(seed)
    n = int(round(fs * duration_s))
    t = np.arange(n, dtype=np.float64) / fs

    # Hidden ground-truth 6 Hz CNS dystonic drive (wandering 5.6-6.4 Hz)
    inst_freq = 6.0 + 0.4 * np.sin(2.0 * np.pi * 0.15 * t)
    phase = 2.0 * np.pi * np.cumsum(inst_freq) / fs
    true_cns_neck = 0.5 * (1.0 + np.sin(phase))
    lead_samples = int(round(0.180 * fs))  # +180 ms neck lead
    true_cns_arm = np.concatenate([np.zeros(lead_samples), true_cns_neck[:-lead_samples]])

    # Build raw signals with heavy 50 Hz mains hum + 0.7 Hz wire-wiggle drift
    neck_raw = _add_real_world_artifacts(_broadband_emg_carrier(n, fs, rng) * (0.25 + 1.1 * true_cns_neck), fs, rng)
    arm_raw = _add_real_world_artifacts(_broadband_emg_carrier(n, fs, rng) * (0.25 + 1.1 * true_cns_arm), fs, rng)
    healthy_raw = _add_real_world_artifacts(_broadband_emg_carrier(n, fs, rng) * (0.25 + 0.9 * np.maximum(0.0, np.sin(2.0 * np.pi * 0.2 * t))), fs, rng)

    # Demodulate (both offline zero-phase and live causal ESP32-C6 mode)
    d_neck = am_demodulate_emg(neck_raw, fs, causal=False)
    d_arm = am_demodulate_emg(arm_raw, fs, causal=False)
    d_neck_causal = am_demodulate_emg(neck_raw, fs, causal=True)
    d_healthy = am_demodulate_emg(healthy_raw, fs, causal=False)

    # Slice a clean 2-second zoom window (t = 5.0s .. 7.0s) for visualization & correlation
    s0, s1 = int(5.0 * fs), int(7.0 * fs)
    corr_offline = float(np.corrcoef(true_cns_neck[s0:s1], d_neck["dystonic_4_12"][s0:s1])[0, 1])
    # Causal filter has a small group delay (~50-70 ms); check peak correlation within +-120 ms
    causal_delay_ms, corr_causal = estimate_envelope_lag_ms(
        true_cns_neck[s0:s1], d_neck_causal["dystonic_4_12"][s0:s1], fs, max_lag_ms=150.0
    )
    lag_ms, lag_corr = estimate_envelope_lag_ms(
        d_neck["dystonic_4_12"], d_arm["dystonic_4_12"], fs, max_lag_ms=400.0
    )
    coh_dyst, _, _ = welch_coherence_band(d_neck["rectified"], d_arm["rectified"], fs, 4.0, 12.0)
    coh_hlth, _, _ = welch_coherence_band(d_healthy["rectified"], d_arm["rectified"], fs, 4.0, 12.0)

    # Measure 50 Hz hum rejection in dB
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    i50 = int(np.argmin(np.abs(freqs - 50.0)))
    raw_50 = float(np.abs(np.fft.rfft(neck_raw))[i50])
    clean_50 = float(np.abs(np.fft.rfft(d_neck["clean_emg"]))[i50])
    hum_rej_db = 20.0 * np.log10((raw_50 + 1e-12) / (clean_50 + 1e-12))

    print("=== AM DEMODULATOR STEP-BY-STEP SIMULATION (2.0 s Zoom, Fs = 250 Hz) ===")
    print(f"0. Hidden True 6 Hz CNS Wave : {ascii_wave(true_cns_neck[s0:s1])}")
    print(f"1. Raw Skin EMG (+50Hz+Drift): {ascii_wave(neck_raw[s0:s1])}")
    print(f"2. After 50Hz Notch + 20Hz HP: {ascii_wave(d_neck['clean_emg'][s0:s1])}")
    print(f"3. After Rectify abs(x)      : {ascii_wave(d_neck['rectified'][s0:s1])}")
    print(f"4. Recovered 4-12 Hz (Offl.) : {ascii_wave(d_neck['dystonic_4_12'][s0:s1])}")
    print(f"5. Recovered 4-12 Hz (Causal): {ascii_wave(d_neck_causal['dystonic_4_12'][s0:s1])}")
    print(f"6. Healthy 4-12 Hz (You)     : {ascii_wave(d_healthy['dystonic_4_12'][s0:s1])}")
    print("")
    print("=== QUANTITATIVE VERIFICATION ===")
    print(f"  50 Hz mains hum rejected     : -{hum_rej_db:.1f} dB")
    print(f"  True CNS <-> Offline 4-12 Hz : r = {corr_offline:.3f} (0 ms phase shift)")
    print(f"  True CNS <-> Causal  4-12 Hz : r = {corr_causal:.3f} (live filter delay = {causal_delay_ms:+.1f} ms)")
    print(f"  Neck -> Arm recovered lag    : {lag_ms:+.1f} ms (ground truth = +180.0 ms, corr = {lag_corr:.2f})")
    print(f"  4-12 Hz Coherence            : Dystonic = {coh_dyst:.2f}  vs.  Healthy = {coh_hlth:.2f}")


if __name__ == "__main__":
    run_demo()
