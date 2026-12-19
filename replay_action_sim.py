"""Sample-by-sample (250 Hz causal) End-to-End Action Replay Simulator on REAL human EMG.

Feeds downloaded real human EMG (PhysioNet GRABMyo healthy forearm + NEMAR NM001358
real Cerebral Palsy sub-cp01) one sample at a time through the exact ESP32-C6-ready
causal pipeline:
  Raw 2-ch EMG -> Causal Biquads -> 4-12 Hz Dystonia Gate -> YouTube Clicker + Bandit

Measures:
  1. Naive Raw Button vs. Dystonia-Filtered YouTube misclick rate.
  2. Clean click detection on real GRABMyo hand-open vs. rest.
  3. Live per-sample CPU latency (verifies <1 ms real-time budget).
  4. End-to-end Bandit detection when real CP flares are calmed by VibZ+ vs. 20% sham.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
import numpy as np

from dsp import BiquadCoeffs, design_highpass, design_lowpass, design_notch
from bandit_hdm import ShamControlledBandit, compute_rebound_aware_reward
from real_grabmyo_eval import downsample_clean, load_wfdb_16
from real_cp_vs_td_eval import decimate_to_250, load_bdf_24


class StreamingBiquad:
    """Single-sample stateful Direct Form II Transposed biquad (exact ESP32-C6 C++ port)."""

    def __init__(self, c: BiquadCoeffs) -> None:
        self.b0, self.b1, self.b2 = c.b0, c.b1, c.b2
        self.a1, self.a2 = c.a1, c.a2
        self.z1 = 0.0
        self.z2 = 0.0

    def step(self, x: float) -> float:
        y = self.b0 * x + self.z1
        self.z1 = self.b1 * x - self.a1 * y + self.z2
        self.z2 = self.b2 * x - self.a2 * y
        return y


class StreamingChannelDSP:
    """Per-channel 1-sample causal AM demodulator."""

    def __init__(self, fs: float = 250.0, mains_hz: float = 60.0) -> None:
        self.dc_mean = 0.0
        self.dc_alpha = 0.005
        self.notch = StreamingBiquad(design_notch(fs, f0=mains_hz, q=30.0))
        self.hp20 = StreamingBiquad(design_highpass(fs, fc=20.0))
        self.bp_hp4 = StreamingBiquad(design_highpass(fs, fc=4.0))
        self.bp_lp12 = StreamingBiquad(design_lowpass(fs, fc=12.0))
        self.vol_lp3 = StreamingBiquad(design_lowpass(fs, fc=3.0))
        self.pow_4_12 = 0.0
        self.pow_alpha = 1.0 / (0.25 * fs)  # 250 ms exponential moving average

    def step(self, raw_x: float) -> tuple[float, float, float]:
        """Returns (voluntary_0_3, dystonic_4_12_power, rect_amp)."""
        self.dc_mean += self.dc_alpha * (raw_x - self.dc_mean)
        clean = self.hp20.step(self.notch.step(raw_x - self.dc_mean))
        rect = abs(clean)
        vol = self.vol_lp3.step(rect)
        d_wave = self.bp_lp12.step(self.bp_hp4.step(rect))
        self.pow_4_12 += self.pow_alpha * (d_wave * d_wave - self.pow_4_12)
        return max(0.0, vol), max(0.0, self.pow_4_12), rect


@dataclass
class ReplayMetrics:
    naive_clicks: int
    filtered_clicks: int
    flares_blocked: int
    bandit_triggers: int
    avg_step_us: float


def run_streaming_replay(
    ch_main: np.ndarray,
    ch_co: np.ndarray,
    fs: float = 250.0,
    mains_hz: float = 60.0,
    vol_thresh: float = 0.55,
    dyst_ratio_gate: float = 0.10,
    flare_thresh: float = 0.04,
    simulate_vibz_relief: bool = False,
) -> tuple[ReplayMetrics, dict]:
    """Stream 2 real EMG channels sample-by-sample through the full live loop."""
    dsp_main = StreamingChannelDSP(fs=fs, mains_hz=mains_hz)
    dsp_co = StreamingChannelDSP(fs=fs, mains_hz=mains_hz)
    bandit = ShamControlledBandit(
        ["SILENT_SHAM", "VIBZ_SHORT_TAP", "VIBZ_DOUBLE_TAP", "VIBZ_TVR_BAD"],
        sham_name="SILENT_SHAM",
        sham_prob=0.20,
        seed=42,
    )

    # Normalize using post-DC-removed signal (prevents huge BDF/NPG DC offset from crushing gain!)
    c1 = ch_main - float(np.median(ch_main))
    c2 = ch_co - float(np.median(ch_co))
    # Estimate clean AC scale via first-difference MAD (immune to slow drift & DC!)
    s1 = float(np.percentile(np.abs(np.diff(c1)), 90)) + 1e-12
    s2 = float(np.percentile(np.abs(np.diff(c2)), 90)) + 1e-12
    x1 = c1 / s1
    x2 = c2 / s2

    naive_clicks = 0
    filtered_clicks = 0
    flares_blocked = 0
    bandit_triggers = 0

    naive_cd = 0
    filt_cd = 0
    flare_cd = 0
    refractory_samples = int(4.0 * fs)  # 4 s anti-habituation cooldown
    click_cd_samples = int(0.8 * fs)    # 800 ms click debounce

    # Active Bandit trial tracking (scores 0-1.5s early and 1.5-4.0s late post-stimulus)
    active_arm: str | None = None
    trial_age = 0
    pre_pow = 0.0
    early_acc: list[float] = []
    late_acc: list[float] = []

    t0 = time.perf_counter()
    n = len(x1)
    for i in range(n):
        v1, p1, r1 = dsp_main.step(float(x1[i]))
        v2, p2, _ = dsp_co.step(float(x2[i]))

        # Skip initial 1-second filter warm-up
        if i < int(fs):
            continue

        # Optional counterfactual hook: simulate biological relief/TVR while arm is active
        if simulate_vibz_relief and active_arm is not None:
            if active_arm == "VIBZ_SHORT_TAP":
                p1 *= 0.55
            elif active_arm == "VIBZ_DOUBLE_TAP":
                p1 *= 0.65
            elif active_arm == "VIBZ_TVR_BAD":
                p1 *= 1.40

        dyst_ratio = p1 / (v1 * v1 + 1e-4)

        # 1. Naive Raw Button (no 4-12 Hz gate)
        if naive_cd > 0:
            naive_cd -= 1
        elif v1 > vol_thresh:
            naive_clicks += 1
            naive_cd = click_cd_samples

        # 2. Dystonia-Proof YouTube Click Gate
        if filt_cd > 0:
            filt_cd -= 1
        elif v1 > vol_thresh:
            if dyst_ratio < dyst_ratio_gate:
                filtered_clicks += 1
                filt_cd = click_cd_samples
            else:
                flares_blocked += 1
                filt_cd = int(0.25 * fs)

        # 3. Flare Trigger -> Bandit Dispatch (with 4 s cooldown)
        if flare_cd > 0:
            flare_cd -= 1
        elif p1 > flare_thresh and active_arm is None:
            active_arm = bandit.select_arm()
            pre_pow = p1
            trial_age = 0
            early_acc.clear()
            late_acc.clear()
            bandit_triggers += 1
            flare_cd = refractory_samples

        # 4. Score Active Bandit Trial over 0.15-3.8 s (150 ms buzz-blanking guard
        #    prevents TPU-conducted VibZ+ motor shake from faking an EMG spike!)
        if active_arm is not None:
            trial_age += 1
            blank_samples = int(0.15 * fs)
            if trial_age <= blank_samples:
                pass  # Ignore mechanical motor shake during the 100-150 ms VibZ+ burst
            elif trial_age <= int(1.5 * fs):
                early_acc.append(p1)
            elif trial_age <= int(3.8 * fs):
                late_acc.append(p1)
            else:
                rew = compute_rebound_aware_reward(
                    pre_pow,
                    float(np.mean(early_acc)),
                    float(np.mean(late_acc)),
                )
                bandit.update(active_arm, rew)
                active_arm = None

    elapsed_us = ((time.perf_counter() - t0) * 1e6) / max(1, n)
    return (
        ReplayMetrics(
            naive_clicks=naive_clicks,
            filtered_clicks=filtered_clicks,
            flares_blocked=flares_blocked,
            bandit_triggers=bandit_triggers,
            avg_step_us=elapsed_us,
        ),
        bandit.report_vs_sham(),
    )


def main() -> None:
    base = os.path.join(os.path.dirname(__file__), "data")

    # 1. Real GRABMyo Healthy Forearm: Hand-Open (gesture10) vs Rest (gesture17)
    g_open, fs_g, _ = load_wfdb_16(os.path.join(base, "grabmyo", "gesture10_trial1.hea"))
    g_rest, _, _ = load_wfdb_16(os.path.join(base, "grabmyo", "gesture17_trial1.hea"))
    # Alternate Rest -> Open -> Rest -> Open (20 s total @ 250 Hz)
    g_open_250 = downsample_clean(g_open, fs_g, 250.0)
    g_rest_250 = downsample_clean(g_rest, fs_g, 250.0)
    healthy_stream = np.vstack([g_rest_250, g_open_250, g_rest_250, g_open_250])
    m_hlth, _ = run_streaming_replay(
        healthy_stream[:, 0], healthy_stream[:, 4], fs=250.0, mains_hz=60.0
    )

    # 2. Real Clinical CP (NM001358 sub-cp01: R_ES back/trunk + L_rectus, 60 s @ 250 Hz)
    cp_raw, fs_cp, cp_lbls = load_bdf_24(
        os.path.join(base, "nm001358", "sub-cp01_run01_emg.bdf"), max_records=60
    )
    cp_250 = decimate_to_250(cp_raw, fs_cp, 250.0)
    i_es = cp_lbls.index("R_ES")
    i_rf = cp_lbls.index("L_rectus")
    m_cp_raw, _ = run_streaming_replay(
        cp_250[:, i_es], cp_250[:, i_rf], fs=250.0, mains_hz=60.0, simulate_vibz_relief=False
    )

    # 3. Closed-loop counterfactual on real CP (5 min session = 5x 60s, matching real 5-min test!)
    cp_5min = np.vstack([cp_250] * 5)
    m_cp_sim, rep_sim = run_streaming_replay(
        cp_5min[:, i_es], cp_5min[:, i_rf], fs=250.0, mains_hz=60.0, simulate_vibz_relief=True
    )

    print("=== END-TO-END SAMPLE-BY-SAMPLE REAL-EMG REPLAY (250 Hz Causal) ===")
    print(f"1. Real Healthy Forearm (GRABMyo Rest/Open, 20 s):")
    print(f"   Naive clicks={m_hlth.naive_clicks}  |  Filtered clean clicks={m_hlth.filtered_clicks}  |  Blocked={m_hlth.flares_blocked}  |  {m_hlth.avg_step_us:.1f} us/sample")
    print("")
    print(f"2. Real Cerebral Palsy (NM001358 sub-cp01 R_ES/L_rectus, 60 s):")
    print(f"   Naive raw clicks (spam!)={m_cp_raw.naive_clicks}  |  Filtered clicks={m_cp_raw.filtered_clicks}  |  Flares blocked={m_cp_raw.flares_blocked}  |  Bandit triggers={m_cp_raw.bandit_triggers}")
    print("")
    print(f"3. Closed-Loop Counterfactual on Real CP (3 min, if VibZ+ drops 4-12 Hz by 45%):")
    print(f"   Compute speed: {m_cp_sim.avg_step_us:.1f} us/sample (budget = 4000 us @ 250 Hz!)")
    for arm, st in rep_sim.items():
        print(f"   {arm:14s}: n={st['n']:2d}  delta_vs_sham={st['delta_vs_sham']:+.3f}  z={st['z_vs_sham']:+5.2f}  beats_sham={st['beats_sham']}  banned={st['banned']}")


if __name__ == "__main__":
    main()
