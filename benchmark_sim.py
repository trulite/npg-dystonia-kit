"""Clean semi-synthetic EMG benchmark (Healthy vs. 6 Hz Dystonic Lock + Bandit).

Biophysical hygiene:
  - Uses colored broadband EMG carrier (20-110 Hz @ 250 Hz Fs) or a real CSV carrier.
  - Adds realistic 50 Hz mains hum + 0.5-2 Hz motion/electrode drift.
  - Injects AM-modulated 4.5-7.5 Hz wandering dystonic drive (NOT a pure sine wave!)
    with exact known neck-to-forearm lag so AM demodulation is genuinely tested.
  - Verifies Bandit catches real relief, rejects rebound traps, auto-bans TVR, and
    never hallucinates a winner in the Null World (all arms = sham).
"""

from __future__ import annotations

import numpy as np

from dsp import (
    am_demodulate_emg,
    biquad_zero_phase,
    design_highpass,
    design_lowpass,
    estimate_envelope_lag_ms,
    welch_coherence_band,
)
from bandit_hdm import (
    HDMPrototypeMatcher,
    ShamControlledBandit,
    compute_rebound_aware_reward,
)


def _broadband_emg_carrier(n: int, fs: float, rng: np.random.Generator) -> np.ndarray:
    """Realistic broadband EMG carrier (25-110 Hz colored noise)."""
    w = rng.normal(0.0, 1.0, size=n)
    hp = design_highpass(fs, fc=25.0)
    lp = design_lowpass(fs, fc=min(110.0, 0.42 * fs))
    c = biquad_zero_phase(biquad_zero_phase(w, hp), lp)
    return c / (np.std(c) + 1e-12)


def _add_real_world_artifacts(x: np.ndarray, fs: float, rng: np.random.Generator) -> np.ndarray:
    """Add 50 Hz India mains hum + slow 0.8 Hz wire-wiggle drift."""
    t = np.arange(len(x), dtype=np.float64) / fs
    hum = 0.6 * np.sin(2.0 * np.pi * 50.0 * t + rng.uniform(0, 2 * np.pi))
    drift = 1.2 * np.sin(2.0 * np.pi * 0.7 * t + rng.uniform(0, 2 * np.pi))
    return x + hum + drift


def simulate_healthy_session(
    duration_s: float = 60.0,
    fs: float = 250.0,
    seed: int = 1,
    real_carrier: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Healthy baseline: quiet neck, alternating flexor/extensor slow reaches (0.5-1.5 Hz)."""
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * fs))
    t = np.arange(n, dtype=np.float64) / fs

    def carrier(col: int) -> np.ndarray:
        if real_carrier is not None and real_carrier.shape[0] >= n and real_carrier.shape[1] > col:
            c = real_carrier[:n, col].astype(np.float64)
            return c / (np.std(c) + 1e-12)
        return _broadband_emg_carrier(n, fs, rng)

    # Slow alternating voluntary reaches (every ~6 seconds)
    reach_wave = np.sin(2.0 * np.pi * 0.16 * t)
    flex_env = 0.25 + 1.0 * np.maximum(0.0, reach_wave)
    ext_env = 0.25 + 1.0 * np.maximum(0.0, -reach_wave)
    neck_env = 0.20 + 0.05 * np.sin(2.0 * np.pi * 0.3 * t)

    return {
        "neck": _add_real_world_artifacts(carrier(0) * neck_env, fs, rng),
        "flexor": _add_real_world_artifacts(carrier(1) * flex_env, fs, rng),
        "extensor": _add_real_world_artifacts(carrier(2) * ext_env, fs, rng),
    }


def simulate_dystonic_session(
    duration_s: float = 60.0,
    fs: float = 250.0,
    neck_lead_ms: float = 180.0,
    mod_depth: float = 1.1,
    seed: int = 2,
    real_carrier: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Dystonic CP: shared wandering ~6 Hz CNS drive AM-modulating neck & co-contracting forearm."""
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * fs))
    t = np.arange(n, dtype=np.float64) / fs

    def carrier(col: int) -> np.ndarray:
        if real_carrier is not None and real_carrier.shape[0] >= n and real_carrier.shape[1] > col:
            c = real_carrier[:n, col].astype(np.float64)
            return c / (np.std(c) + 1e-12)
        return _broadband_emg_carrier(n, fs, rng)

    # Wandering 5.5-6.5 Hz central oscillator (NOT a rigid crystal sine!)
    inst_freq = 6.0 + 0.6 * np.sin(2.0 * np.pi * 0.12 * t)
    phase = 2.0 * np.pi * np.cumsum(inst_freq) / fs
    burst_gate = 0.35 + 0.65 * (0.5 * (1.0 + np.sin(2.0 * np.pi * 0.20 * t)))
    drive = burst_gate * (0.5 * (1.0 + np.sin(phase)))

    shift = int(round((neck_lead_ms / 1000.0) * fs))
    if shift > 0:
        arm_drive = np.concatenate([np.zeros(shift), drive[:-shift]])
    elif shift < 0:
        s = -shift
        arm_drive = np.concatenate([drive[s:], np.zeros(s)])
    else:
        arm_drive = drive.copy()

    neck_env = 0.25 + mod_depth * drive
    # Co-contraction: BOTH flexor and extensor locked to the same delayed CNS wave!
    flex_env = 0.25 + mod_depth * arm_drive
    ext_env = 0.25 + 0.9 * mod_depth * arm_drive

    return {
        "neck": _add_real_world_artifacts(carrier(0) * neck_env, fs, rng),
        "flexor": _add_real_world_artifacts(carrier(1) * flex_env, fs, rng),
        "extensor": _add_real_world_artifacts(carrier(2) * ext_env, fs, rng),
    }


def analyze_session(sig: dict[str, np.ndarray], fs: float = 250.0) -> dict[str, float]:
    """Run offline zero-phase AM demodulation, 4-12 Hz coherence, and neck->forearm lag."""
    neck = am_demodulate_emg(sig["neck"], fs, causal=False)
    flex = am_demodulate_emg(sig["flexor"], fs, causal=False)
    ext = am_demodulate_emg(sig["extensor"], fs, causal=False)

    coh_neck_flex, _, _ = welch_coherence_band(neck["rectified"], flex["rectified"], fs, 4.0, 12.0)
    coh_flex_ext, _, _ = welch_coherence_band(flex["rectified"], ext["rectified"], fs, 4.0, 12.0)
    lag_ms, lag_corr = estimate_envelope_lag_ms(neck["dystonic_4_12"], flex["dystonic_4_12"], fs, max_lag_ms=400.0)

    return {
        "neck_4_12_power": float(np.mean(neck["power_4_12"])),
        "flex_4_12_power": float(np.mean(flex["power_4_12"])),
        "coh_neck_flex": coh_neck_flex,
        "coh_flex_ext": coh_flex_ext,
        "neck_to_flex_lag_ms": lag_ms,
        "lag_corr": lag_corr,
    }


def run_bandit_simulation(null_world: bool = False, n_trials: int = 80, seed: int = 7) -> dict:
    """Simulate 5-min sham-controlled VibZ+/Shokz Bandit trials."""
    rng = np.random.default_rng(seed)
    arms = ["SILENT_SHAM", "VIBZ_GOOD", "VIBZ_REBOUND", "VIBZ_TVR_BAD", "SHOKZ_LEFT_GOOD"]
    bandit = ShamControlledBandit(arms, sham_name="SILENT_SHAM", sham_prob=0.20, seed=seed)

    for _ in range(n_trials):
        arm = bandit.select_arm()
        pre = float(rng.uniform(0.8, 1.2))
        # Natural flare decay in sham: ~10% early drop, ~15% late drop + noise
        early = pre * float(rng.normal(0.90, 0.08))
        late = pre * float(rng.normal(0.85, 0.08))

        if not null_world:
            if arm == "VIBZ_GOOD":
                early = pre * float(rng.normal(0.60, 0.07))
                late = pre * float(rng.normal(0.55, 0.07))
            elif arm == "SHOKZ_LEFT_GOOD":
                early = pre * float(rng.normal(0.68, 0.07))
                late = pre * float(rng.normal(0.62, 0.07))
            elif arm == "VIBZ_REBOUND":
                # Drops early, then snaps back +35% WORSE than pre-flare!
                early = pre * float(rng.normal(0.65, 0.07))
                late = pre * float(rng.normal(1.35, 0.08))
            elif arm == "VIBZ_TVR_BAD":
                # Tonic Vibration Reflex: tightens immediately and stays tighter
                early = pre * float(rng.normal(1.28, 0.08))
                late = pre * float(rng.normal(1.22, 0.08))

        reward = compute_rebound_aware_reward(pre, max(0.05, early), max(0.05, late))
        bandit.update(arm, reward)

    return bandit.report_vs_sham()


if __name__ == "__main__":
    fs = 250.0
    h = analyze_session(simulate_healthy_session(60.0, fs), fs)
    d180 = analyze_session(simulate_dystonic_session(60.0, fs, neck_lead_ms=180.0), fs)
    d0 = analyze_session(simulate_dystonic_session(60.0, fs, neck_lead_ms=0.0), fs)

    print("=== YOU (Healthy) vs. HIM (Semi-Synthetic 6 Hz Dystonic Lock) ===")
    print(f"Healthy:          coh(neck-flex)={h['coh_neck_flex']:.2f}  coh(flex-ext)={h['coh_flex_ext']:.2f}  lag={h['neck_to_flex_lag_ms']:+.1f} ms")
    print(f"Dystonic +180ms:  coh(neck-flex)={d180['coh_neck_flex']:.2f}  coh(flex-ext)={d180['coh_flex_ext']:.2f}  lag={d180['neck_to_flex_lag_ms']:+.1f} ms")
    print(f"Dystonic   0ms:   coh(neck-flex)={d0['coh_neck_flex']:.2f}  coh(flex-ext)={d0['coh_flex_ext']:.2f}  lag={d0['neck_to_flex_lag_ms']:+.1f} ms")

    print("\n=== Sham-Controlled Bandit (Active World) ===")
    for k, v in run_bandit_simulation(null_world=False).items():
        print(f"  {k:16s}: {v}")

    print("\n=== Sham-Controlled Bandit (Null World: All Arms = Sham) ===")
    for k, v in run_bandit_simulation(null_world=True).items():
        print(f"  {k:16s}: {v}")
