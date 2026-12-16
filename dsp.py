"""Pure-NumPy EMG DSP, AM demodulation (4-12 Hz), coherence, and lag estimation.

Designed with two strict modes:
1. Causal IIR biquads (live streaming, 1-to-1 portable to ESP32-C6 C++).
2. Zero-phase forward-backward filtering (offline analysis, zero phase bias on lag).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class BiquadCoeffs:
    b0: float
    b1: float
    b2: float
    a1: float
    a2: float


def design_notch(fs: float, f0: float = 50.0, q: float = 30.0) -> BiquadCoeffs:
    """RBJ Audio EQ Cookbook notch biquad (50 Hz for India / 60 Hz for US)."""
    w0 = 2.0 * math.pi * f0 / fs
    alpha = math.sin(w0) / (2.0 * q)
    cos_w0 = math.cos(w0)
    a0 = 1.0 + alpha
    return BiquadCoeffs(
        b0=1.0 / a0,
        b1=(-2.0 * cos_w0) / a0,
        b2=1.0 / a0,
        a1=(-2.0 * cos_w0) / a0,
        a2=(1.0 - alpha) / a0,
    )


def design_highpass(fs: float, fc: float = 20.0, q: float = 0.70710678) -> BiquadCoeffs:
    """2nd-order Butterworth high-pass biquad."""
    w0 = 2.0 * math.pi * fc / fs
    alpha = math.sin(w0) / (2.0 * q)
    cos_w0 = math.cos(w0)
    a0 = 1.0 + alpha
    return BiquadCoeffs(
        b0=((1.0 + cos_w0) / 2.0) / a0,
        b1=(-(1.0 + cos_w0)) / a0,
        b2=((1.0 + cos_w0) / 2.0) / a0,
        a1=(-2.0 * cos_w0) / a0,
        a2=(1.0 - alpha) / a0,
    )


def design_lowpass(fs: float, fc: float = 12.0, q: float = 0.70710678) -> BiquadCoeffs:
    """2nd-order Butterworth low-pass biquad."""
    w0 = 2.0 * math.pi * fc / fs
    alpha = math.sin(w0) / (2.0 * q)
    cos_w0 = math.cos(w0)
    a0 = 1.0 + alpha
    return BiquadCoeffs(
        b0=((1.0 - cos_w0) / 2.0) / a0,
        b1=(1.0 - cos_w0) / a0,
        b2=((1.0 - cos_w0) / 2.0) / a0,
        a1=(-2.0 * cos_w0) / a0,
        a2=(1.0 - alpha) / a0,
    )


def biquad_causal(x: np.ndarray, c: BiquadCoeffs) -> np.ndarray:
    """Direct Form II Transposed causal biquad (exact match to ESP32-C6 C++)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.empty_like(x)
    z1 = 0.0
    z2 = 0.0
    b0, b1, b2, a1, a2 = c.b0, c.b1, c.b2, c.a1, c.a2
    for i in range(x.shape[0]):
        xi = float(x[i])
        yi = b0 * xi + z1
        z1 = b1 * xi - a1 * yi + z2
        z2 = b2 * xi - a2 * yi
        y[i] = yi
    return y


def biquad_zero_phase(x: np.ndarray, c: BiquadCoeffs) -> np.ndarray:
    """Forward-backward filtering for offline lag/coherence analysis (0 phase shift)."""
    pad = min(len(x) - 1, 100)
    if pad > 0:
        left = 2.0 * x[0] - x[pad:0:-1]
        right = 2.0 * x[-1] - x[-2:-pad - 2:-1]
        xp = np.concatenate([left, x, right])
    else:
        xp = x.copy()
    fwd = biquad_causal(xp, c)
    bwd = biquad_causal(fwd[::-1], c)[::-1]
    return bwd[pad:len(bwd) - pad] if pad > 0 else bwd


def am_demodulate_emg(
    raw: np.ndarray,
    fs: float,
    mains_hz: float = 50.0,
    hp_hz: float = 20.0,
    env_low_hz: float = 4.0,
    env_high_hz: float = 12.0,
    causal: bool = False,
) -> dict[str, np.ndarray]:
    """AM-demodulate raw surface EMG into clean broadband carrier + 4-12 Hz CNS drive.

    Steps:
      1. Notch 50 Hz (mains hum) + High-pass 20 Hz (electrode/motion drift).
      2. Full-wave rectify: abs(clean_emg).
      3. Extract voluntary low-freq envelope (0.5-3 Hz) and dystonic envelope (4-12 Hz).
    """
    filt = biquad_causal if causal else biquad_zero_phase
    notch = design_notch(fs, f0=mains_hz, q=30.0)
    hp = design_highpass(fs, fc=hp_hz)
    env_hp = design_highpass(fs, fc=env_low_hz)
    env_lp = design_lowpass(fs, fc=env_high_hz)
    vol_lp = design_lowpass(fs, fc=3.0)

    clean = filt(filt(raw - np.mean(raw), notch), hp)
    rect = np.abs(clean)
    dystonic_4_12 = filt(filt(rect, env_hp), env_lp)
    voluntary_0_3 = filt(rect, vol_lp)
    # Instantaneous 4-12 Hz power envelope (smoothed RMS over ~250 ms)
    win = max(3, int(round(0.25 * fs)))
    kernel = np.ones(win, dtype=np.float64) / win
    power_4_12 = np.convolve(dystonic_4_12 ** 2, kernel, mode="same")
    return {
        "clean_emg": clean,
        "rectified": rect,
        "dystonic_4_12": dystonic_4_12,
        "voluntary_0_3": voluntary_0_3,
        "power_4_12": power_4_12,
    }


def welch_coherence_band(
    x: np.ndarray,
    y: np.ndarray,
    fs: float,
    f_low: float = 4.0,
    f_high: float = 12.0,
    seg_sec: float = 2.0,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Welch magnitude-squared coherence between two envelopes in [f_low, f_high]."""
    nperseg = max(64, int(round(seg_sec * fs)))
    nperseg = min(nperseg, len(x))
    step = max(1, nperseg // 2)
    win = np.hanning(nperseg)
    norm = np.sum(win ** 2)

    pxx = np.zeros(nperseg // 2 + 1, dtype=np.float64)
    pyy = np.zeros(nperseg // 2 + 1, dtype=np.float64)
    pxy = np.zeros(nperseg // 2 + 1, dtype=np.complex128)
    count = 0

    for start in range(0, len(x) - nperseg + 1, step):
        xs = (x[start:start + nperseg] - np.mean(x[start:start + nperseg])) * win
        ys = (y[start:start + nperseg] - np.mean(y[start:start + nperseg])) * win
        fx = np.fft.rfft(xs)
        fy = np.fft.rfft(ys)
        pxx += (np.abs(fx) ** 2) / norm
        pyy += (np.abs(fy) ** 2) / norm
        pxy += (fx * np.conj(fy)) / norm
        count += 1

    if count == 0:
        return 0.0, np.array([]), np.array([])

    denom = pxx * pyy + 1e-18
    coh = (np.abs(pxy) ** 2) / denom
    freqs = np.fft.rfftfreq(nperseg, d=1.0 / fs)
    mask = (freqs >= f_low) & (freqs <= f_high)
    band_coh = float(np.max(coh[mask])) if np.any(mask) else 0.0
    return band_coh, freqs, coh


def estimate_envelope_lag_ms(
    lead_env: np.ndarray,
    follow_env: np.ndarray,
    fs: float,
    max_lag_ms: float = 500.0,
) -> Tuple[float, float]:
    """Estimate signed lag (ms) where `lead_env` precedes `follow_env`.

    Positive lag_ms means `lead_env` happened BEFORE `follow_env` by lag_ms.
    Returns (lag_ms, peak_normalized_corr).
    """
    a = lead_env - np.mean(lead_env)
    b = follow_env - np.mean(follow_env)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-18
    max_shift = int(round((max_lag_ms / 1000.0) * fs))
    best_corr = -2.0
    best_shift = 0
    n = len(a)

    for shift in range(-max_shift, max_shift + 1):
        if shift >= 0:
            c = float(np.dot(a[:n - shift], b[shift:])) / denom
        else:
            s = -shift
            c = float(np.dot(a[s:], b[:n - s])) / denom
        if c > best_corr:
            best_corr = c
            best_shift = shift

    lag_ms = (best_shift / fs) * 1000.0
    return lag_ms, best_corr


def load_emg_csv(path: str, cols: list[int] | None = None) -> np.ndarray:
    """Load multi-channel EMG from a CSV (handles optional header row cleanly)."""
    with open(path, "r", encoding="utf-8") as f:
        first = f.readline().strip()
    skip = 1 if any(ch.isalpha() for ch in first) else 0
    data = np.loadtxt(path, delimiter=",", skiprows=skip)
    if data.ndim == 1:
        data = data[:, None]
    if cols is not None:
        data = data[:, cols]
    return data
