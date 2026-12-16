"""Run our AM EMG Demodulator on REAL Cerebral Palsy (sub-cp01) vs Healthy (sub-td08)
surface EMG from NEMAR NM001358 (16-ch bilateral trunk + lower-limb EMG @ 2000 Hz).

Pure-NumPy BioSemi 24-bit BDF parser -> anti-aliased decimation to 250 Hz (NPG Lite rate)
-> 4-12 Hz AM demodulation, opposing-muscle co-contraction & cross-muscle coherence.
"""

from __future__ import annotations

import os
import numpy as np

from dsp import (
    am_demodulate_emg,
    biquad_zero_phase,
    design_lowpass,
    estimate_envelope_lag_ms,
    welch_coherence_band,
)


def load_bdf_24(path: str, max_records: int | None = 60) -> tuple[np.ndarray, float, list[str]]:
    """Pure-NumPy BioSemi 24-bit BDF reader (returns [n_samples, n_emg], fs, labels)."""
    with open(path, "rb") as f:
        hdr = f.read(256)
        n_records = int(hdr[236:244].decode("ascii").strip())
        rec_dur = float(hdr[244:252].decode("ascii").strip())
        n_sig = int(hdr[252:256].decode("ascii").strip())
        if max_records is not None:
            n_records = min(n_records, max_records)

        shdr = f.read(n_sig * 256)
        off = 0

        def read_field(width: int) -> list[str]:
            nonlocal off
            vals = [
                shdr[off + i * width : off + (i + 1) * width].decode("ascii", errors="ignore").strip()
                for i in range(n_sig)
            ]
            off += n_sig * width
            return vals

        labels = read_field(16)
        _ = read_field(80)  # transducer
        _ = read_field(8)   # phys dim
        phys_min = np.array([float(v) for v in read_field(8)], dtype=np.float64)
        phys_max = np.array([float(v) for v in read_field(8)], dtype=np.float64)
        dig_min = np.array([float(v) for v in read_field(8)], dtype=np.float64)
        dig_max = np.array([float(v) for v in read_field(8)], dtype=np.float64)
        _ = read_field(80)  # prefilter
        n_samp = [int(v) for v in read_field(8)]
        _ = read_field(32)  # reserved

        # Keep EMG channels that share the primary sample rate (skip Status/annotation channels)
        keep = [i for i, lbl in enumerate(labels) if "status" not in lbl.lower() and "annot" not in lbl.lower()]
        sp = n_samp[keep[0]]
        fs = sp / rec_dur
        rec_bytes = sum(n_samp) * 3
        raw_bytes = np.frombuffer(f.read(n_records * rec_bytes), dtype=np.uint8)
        n_records = len(raw_bytes) // rec_bytes
        raw_bytes = raw_bytes[: n_records * rec_bytes].reshape(n_records, rec_bytes)

    out = np.empty((n_records * sp, len(keep)), dtype=np.float64)
    # Precompute byte offsets inside each record
    ch_offsets = np.cumsum([0] + [ns * 3 for ns in n_samp[:-1]])
    for out_idx, ch in enumerate(keep):
        b0 = int(ch_offsets[ch])
        b1 = b0 + n_samp[ch] * 3
        b = raw_bytes[:, b0:b1].reshape(-1, 3).astype(np.int32)
        vals = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        vals = np.where(vals >= (1 << 23), vals - (1 << 24), vals)
        scale = (phys_max[ch] - phys_min[ch]) / (dig_max[ch] - dig_min[ch] + 1e-12)
        out[:, out_idx] = (vals - dig_min[ch]) * scale + phys_min[ch]

    kept_labels = [labels[i] for i in keep]
    return out, fs, kept_labels


def decimate_to_250(x: np.ndarray, fs_in: float, fs_out: float = 250.0) -> np.ndarray:
    factor = max(1, int(round(fs_in / fs_out)))
    lp = design_lowpass(fs_in, fc=0.42 * fs_out)
    out = np.empty((x.shape[0] // factor, x.shape[1]), dtype=np.float64)
    for c in range(x.shape[1]):
        out[:, c] = biquad_zero_phase(x[:, c], lp)[::factor]
    return out


def analyze_subject(bdf_path: str, tag: str) -> dict:
    raw, fs_in, labels = load_bdf_24(bdf_path, max_records=60)
    fs = 250.0
    sig = decimate_to_250(raw, fs_in, fs_out=fs)
    n_ch = sig.shape[1]

    # Demodulate every channel (US data -> 60 Hz mains notch)
    demods = [am_demodulate_emg(sig[:, c], fs, mains_hz=60.0, causal=False) for c in range(n_ch)]

    # Compute pairwise 4-12 Hz coherence across all channel pairs
    cohs = []
    pair_details = []
    for i in range(n_ch):
        for j in range(i + 1, n_ch):
            c, _, _ = welch_coherence_band(demods[i]["rectified"], demods[j]["rectified"], fs, 4.0, 12.0)
            cohs.append(c)
            pair_details.append((c, labels[i], labels[j], i, j))
    pair_details.sort(reverse=True)

    # Ratio of 4-12 Hz dystonic power to 0.5-3 Hz voluntary power (normalized per channel)
    ratios = []
    for d in demods:
        p_dyst = float(np.mean(d["dystonic_4_12"] ** 2))
        p_vol = float(np.mean((d["voluntary_0_3"] - np.mean(d["voluntary_0_3"])) ** 2)) + 1e-12
        ratios.append(p_dyst / p_vol)

    top_c, l1, l2, i1, i2 = pair_details[0]
    lag_ms, lag_corr = estimate_envelope_lag_ms(
        demods[i1]["dystonic_4_12"], demods[i2]["dystonic_4_12"], fs, max_lag_ms=300.0
    )

    print(f"=== {tag} ({sig.shape[0] / fs:.1f}s @ {fs:.0f} Hz, {n_ch} EMG channels) ===")
    print(f"  Channels: {', '.join(labels[:8])}{' ...' if n_ch > 8 else ''}")
    print(f"  Mean pairwise 4-12 Hz coherence : {np.mean(cohs):.3f}  (max = {top_c:.3f} on {l1} <-> {l2})")
    print(f"  4-12 Hz / 0-3 Hz power ratio    : {np.mean(ratios):.3f}")
    print(f"  Top-pair lag ({l1} -> {l2}) : {lag_ms:+.1f} ms (corr = {lag_corr:.2f})")
    return {"mean_coh": float(np.mean(cohs)), "max_coh": float(top_c), "ratio": float(np.mean(ratios))}


if __name__ == "__main__":
    base = os.path.join(os.path.dirname(__file__), "data", "nm001358")
    cp = analyze_subject(os.path.join(base, "sub-cp01_run01_emg.bdf"), "REAL CEREBRAL PALSY (sub-cp01)")
    print("")
    td = analyze_subject(os.path.join(base, "sub-td08_run01_emg.bdf"), "REAL HEALTHY CONTROL (sub-td08)")
    print("")
    print(f"=== CP vs. HEALTHY DELTA ===")
    print(f"  Mean 4-12 Hz coherence : CP {cp['mean_coh']:.3f} vs. Healthy {td['mean_coh']:.3f}  ({cp['mean_coh']/max(1e-6, td['mean_coh']):.2f}x)")
    print(f"  4-12 / 0-3 Hz ratio    : CP {cp['ratio']:.3f} vs. Healthy {td['ratio']:.3f}  ({cp['ratio']/max(1e-6, td['ratio']):.2f}x)")
