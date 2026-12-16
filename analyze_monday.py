"""Monday-ready NPG Lite / Chords CSV Analyzer (You vs. Him).

Usage:
  python analyze_monday.py --you you.csv --him him.csv --fs 250 --mains 50 --out monday_report.html

Expected CSV format (Chords-Python / generic CSV):
  Columns: [optional timestamp], ch1 (neck), ch2 (neck2/back), ch3 (forearm_flex), ch4 (forearm_ext)
  Auto-detects headers, auto-skips monotonic timestamp column, checks for loose/dead pads,
  computes 4-12 Hz AM-demodulated power, cross-muscle coherence, Neck->Forearm spark lag,
  and writes a zero-dependency standalone HTML visual report.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from dsp import (
    am_demodulate_emg,
    estimate_envelope_lag_ms,
    load_emg_csv,
    welch_coherence_band,
)


@dataclass
class SubjectReport:
    name: str
    fs: float
    duration_s: float
    ch_names: List[str]
    quality_flags: Dict[str, str]
    demods: Dict[str, Dict[str, np.ndarray]]
    ratio_4_12_to_0_3: Dict[str, float]
    coh_neck_flex: float
    coh_flex_ext: float
    neck_to_flex_lag_ms: float
    lag_corr: float


def _strip_timestamp_col(data: np.ndarray) -> np.ndarray:
    """If col 0 is strictly monotonic increasing (timestamp/sample index), drop it."""
    if data.shape[1] >= 4:
        diffs = np.diff(data[: min(500, len(data)), 0])
        if np.all(diffs > 0):
            return data[:, 1:]
    return data


def _check_channel_quality(x: np.ndarray) -> str:
    """Flag dead/flatlined or heavily saturated/loose electrode channels."""
    ac = np.diff(x)
    mad = float(np.median(np.abs(ac)))
    std = float(np.std(x))
    if std < 1e-9 or mad < 1e-9:
        return "DEAD_OR_UNPLUGGED"
    # Check for extreme railing (>15% samples stuck at min or max)
    hi = np.max(x)
    lo = np.min(x)
    railed = float(np.mean((x >= hi - 1e-6 * std) | (x <= lo + 1e-6 * std)))
    if railed > 0.15:
        return "SATURATED_LOOSE_PAD"
    return "OK"


def analyze_csv(
    path: str,
    name: str,
    fs: float = 250.0,
    mains_hz: float = 50.0,
    ch_names: List[str] | None = None,
) -> SubjectReport:
    raw = _strip_timestamp_col(load_emg_csv(path))
    n_ch = min(4, raw.shape[1])
    if ch_names is None:
        default_names = ["neck", "back_or_neck2", "forearm_flex", "forearm_ext"]
        ch_names = default_names[:n_ch]

    quality: Dict[str, str] = {}
    demods: Dict[str, Dict[str, np.ndarray]] = {}
    ratios: Dict[str, float] = {}

    for idx, cname in enumerate(ch_names):
        sig = raw[:, idx].astype(np.float64)
        quality[cname] = _check_channel_quality(sig)
        # DC-immune AC normalization before demodulation
        sig_c = sig - float(np.median(sig))
        scale = float(np.percentile(np.abs(np.diff(sig_c)), 90)) + 1e-12
        d = am_demodulate_emg(sig_c / scale, fs=fs, mains_hz=mains_hz, causal=False)
        demods[cname] = d
        p_dyst = float(np.mean(d["dystonic_4_12"] ** 2))
        v = d["voluntary_0_3"]
        p_vol = float(np.mean((v - np.mean(v)) ** 2)) + 1e-12
        ratios[cname] = p_dyst / p_vol

    neck_key = ch_names[0]
    flex_key = ch_names[2] if n_ch >= 3 else ch_names[1]
    ext_key = ch_names[3] if n_ch >= 4 else flex_key

    coh_nf, _, _ = welch_coherence_band(
        demods[neck_key]["rectified"], demods[flex_key]["rectified"], fs, 4.0, 12.0
    )
    coh_fe, _, _ = welch_coherence_band(
        demods[flex_key]["rectified"], demods[ext_key]["rectified"], fs, 4.0, 12.0
    )
    lag_ms, lag_corr = estimate_envelope_lag_ms(
        demods[neck_key]["dystonic_4_12"],
        demods[flex_key]["dystonic_4_12"],
        fs,
        max_lag_ms=400.0,
    )

    return SubjectReport(
        name=name,
        fs=fs,
        duration_s=len(raw) / fs,
        ch_names=ch_names,
        quality_flags=quality,
        demods=demods,
        ratio_4_12_to_0_3=ratios,
        coh_neck_flex=coh_nf,
        coh_flex_ext=coh_fe,
        neck_to_flex_lag_ms=lag_ms,
        lag_corr=lag_corr,
    )


def _svg_polyline(y: np.ndarray, width: int = 760, height: int = 90, color: str = "#2563eb") -> str:
    idx = np.linspace(0, len(y) - 1, min(len(y), 380)).astype(int)
    s = y[idx]
    lo, hi = float(np.min(s)), float(np.max(s))
    span = (hi - lo) if (hi - lo) > 1e-12 else 1.0
    pts = []
    for k, val in enumerate(s):
        px = (k / max(1, len(s) - 1)) * width
        py = height - 6 - ((val - lo) / span) * (height - 12)
        pts.append(f"{px:.1f},{py:.1f}")
    return (
        f'<svg viewBox="0 0 {width} {height}" style="width:100%;height:{height}px;background:#0f172a;border-radius:8px">'
        f'<polyline fill="none" stroke="{color}" stroke-width="1.6" points="{" ".join(pts)}" />'
        f"</svg>"
    )


def write_html_report(you: SubjectReport, him: SubjectReport, out_path: str) -> None:
    if him.coh_neck_flex > max(0.35, you.coh_neck_flex + 0.15) and him.neck_to_flex_lag_ms > 50.0:
        verdict = (
            f"CASE A — NECK LEADS HAND (+{him.neck_to_flex_lag_ms:.0f} ms): "
            "Start VibZ+ / Shokz search on his neck/shoulder trigger first!"
        )
    elif him.coh_neck_flex > max(0.35, you.coh_neck_flex + 0.15):
        verdict = (
            f"CASE B — PARALLEL CNS DRIVE ({him.neck_to_flex_lag_ms:+.0f} ms lag): "
            "Use decentralized forearm pair for YouTube + trunk support together."
        )
    else:
        verdict = (
            "LOW NECK-TO-ARM LOCK: Start decentralized on his better forearm pair "
            "(flexor + extensor) for YouTube control & local VibZ+ sham tests."
        )

    # 3-second zoom window for clean SVG wave view
    n_zoom_y = min(int(3.0 * you.fs), len(you.demods[you.ch_names[0]]["dystonic_4_12"]))
    n_zoom_h = min(int(3.0 * him.fs), len(him.demods[him.ch_names[0]]["dystonic_4_12"]))
    s0_y = min(int(2.0 * you.fs), max(0, len(you.demods[you.ch_names[0]]["dystonic_4_12"]) - n_zoom_y))
    s0_h = min(int(2.0 * him.fs), max(0, len(him.demods[him.ch_names[0]]["dystonic_4_12"]) - n_zoom_h))

    fk_y = you.ch_names[2] if len(you.ch_names) >= 3 else you.ch_names[1]
    fk_h = him.ch_names[2] if len(him.ch_names) >= 3 else him.ch_names[1]

    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>NPG Lite You vs. Him Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; background:#020617; color:#e2e8f0; max-width:920px; margin:24px auto; padding:0 16px; }}
  .card {{ background:#1e293b; border-radius:12px; padding:16px 20px; margin:16px 0; }}
  .verdict {{ background:#064e3b; border:1px solid #10b981; border-radius:10px; padding:14px 18px; font-weight:600; }}
  table {{ width:100%; border-collapse:collapse; margin-top:8px; }}
  th, td {{ text-align:left; padding:8px 10px; border-bottom:1px solid #334155; }}
  .muted {{ color:#94a3b8; font-size:13px; }}
</style></head><body>
<h2>NPG Lite — You vs. Him 4–12 Hz Analysis</h2>
<div class="verdict">{verdict}</div>

<div class="card">
  <h3>1. Summary Scorecard</h3>
  <table>
    <tr><th>Metric</th><th>{you.name} ({you.duration_s:.1f}s)</th><th>{him.name} ({him.duration_s:.1f}s)</th><th>Ratio (Him / You)</th></tr>
    <tr><td>4–12 Hz Sync (Neck ↔ Flexor)</td><td>{you.coh_neck_flex:.3f}</td><td><b>{him.coh_neck_flex:.3f}</b></td><td>{him.coh_neck_flex / max(1e-6, you.coh_neck_flex):.2f}×</td></tr>
    <tr><td>4–12 Hz Sync (Flexor ↔ Extensor)</td><td>{you.coh_flex_ext:.3f}</td><td><b>{him.coh_flex_ext:.3f}</b></td><td>{him.coh_flex_ext / max(1e-6, you.coh_flex_ext):.2f}×</td></tr>
    <tr><td>Mean 4–12 / 0–3 Hz Power Ratio</td><td>{np.mean(list(you.ratio_4_12_to_0_3.values())):.3f}</td><td><b>{np.mean(list(him.ratio_4_12_to_0_3.values())):.3f}</b></td><td>{np.mean(list(him.ratio_4_12_to_0_3.values())) / max(1e-6, np.mean(list(you.ratio_4_12_to_0_3.values()))):.2f}×</td></tr>
    <tr><td>Neck → Flexor Lag</td><td>{you.neck_to_flex_lag_ms:+.1f} ms (r={you.lag_corr:.2f})</td><td><b>{him.neck_to_flex_lag_ms:+.1f} ms</b> (r={him.lag_corr:.2f})</td><td>—</td></tr>
    <tr><td>Electrode Quality</td><td>{you.quality_flags}</td><td>{him.quality_flags}</td><td>—</td></tr>
  </table>
</div>

<div class="card">
  <h3>2. Demodulated 4–12 Hz Envelopes (3-second Zoom)</h3>
  <p class="muted">{you.name} — {you.ch_names[0]} (cyan) &amp; {fk_y} (blue)</p>
  {_svg_polyline(you.demods[you.ch_names[0]]["dystonic_4_12"][s0_y:s0_y+n_zoom_y], color="#38bdf8")}
  {_svg_polyline(you.demods[fk_y]["dystonic_4_12"][s0_y:s0_y+n_zoom_y], color="#818cf8")}
  <p class="muted" style="margin-top:14px">{him.name} — {him.ch_names[0]} (orange) &amp; {fk_h} (rose)</p>
  {_svg_polyline(him.demods[him.ch_names[0]]["dystonic_4_12"][s0_h:s0_h+n_zoom_h], color="#fb923c")}
  {_svg_polyline(him.demods[fk_h]["dystonic_4_12"][s0_h:s0_h+n_zoom_h], color="#fb7185")}
</div>
</body></html>
"""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze NPG Lite You vs. Him EMG CSVs.")
    ap.add_argument("--you", required=True, help="Path to healthy baseline CSV (You)")
    ap.add_argument("--him", required=True, help="Path to target CSV (Him)")
    ap.add_argument("--fs", type=float, default=250.0, help="Sampling rate Hz (default 250)")
    ap.add_argument("--mains", type=float, default=50.0, help="Mains hum Hz (50 India, 60 US)")
    ap.add_argument("--out", default="monday_report.html", help="Output HTML report path")
    args = ap.parse_args()

    you = analyze_csv(args.you, "You (Baseline)", fs=args.fs, mains_hz=args.mains)
    him = analyze_csv(args.him, "Him (Target)", fs=args.fs, mains_hz=args.mains)
    write_html_report(you, him, args.out)

    print("=== MONDAY ANALYZER SUMMARY ===")
    print(f"You quality : {you.quality_flags}")
    print(f"Him quality : {him.quality_flags}")
    print(f"4-12 Hz Sync (Neck-Flex) : You={you.coh_neck_flex:.3f}  vs  Him={him.coh_neck_flex:.3f}  ({him.coh_neck_flex/max(1e-6,you.coh_neck_flex):.2f}x)")
    print(f"4-12 Hz Sync (Flex-Ext)  : You={you.coh_flex_ext:.3f}  vs  Him={him.coh_flex_ext:.3f}  ({him.coh_flex_ext/max(1e-6,you.coh_flex_ext):.2f}x)")
    print(f"4-12/0-3 Hz Power Ratio  : You={np.mean(list(you.ratio_4_12_to_0_3.values())):.3f}  vs  Him={np.mean(list(him.ratio_4_12_to_0_3.values())):.3f}")
    print(f"Him Neck -> Flexor Lag   : {him.neck_to_flex_lag_ms:+.1f} ms (corr={him.lag_corr:.2f})")
    print(f"Visual HTML report saved : {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
