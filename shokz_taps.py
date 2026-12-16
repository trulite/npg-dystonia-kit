"""Generate smooth Hann-windowed stereo 55 Hz bone-conduction WAVs for Shokz.

Run once, put on your Shokz while watching YouTube, and play the WAVs at low
volume to dial in a subtle, non-distracting cheekbone micro-tap.
"""

from __future__ import annotations

import os
import wave
import numpy as np


def make_shokz_pulse(
    freq_hz: float = 55.0,
    duration_ms: float = 100.0,
    left_gain: float = 0.25,
    right_gain: float = 0.25,
    double_tap: bool = False,
    fs: int = 44100,
) -> np.ndarray:
    """Create a click-free Hann-windowed stereo sine burst (int16)."""
    n = int(round(fs * duration_ms / 1000.0))
    t = np.arange(n, dtype=np.float64) / fs
    env = np.hanning(n)
    burst = np.sin(2.0 * np.pi * freq_hz * t) * env

    if double_tap:
        gap = np.zeros(int(round(fs * 0.070)), dtype=np.float64)
        mono = np.concatenate([burst, gap, burst])
    else:
        mono = burst

    stereo = np.stack([mono * left_gain, mono * right_gain], axis=1)
    stereo = np.clip(stereo, -0.95, 0.95)
    return (stereo * 32767.0).astype(np.int16)


def write_wav(path: str, stereo_int16: np.ndarray, fs: int = 44100) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(fs)
        wf.writeframes(stereo_int16.tobytes())


def generate_default_pack(out_dir: str) -> list[str]:
    specs = {
        "shokz_55hz_left.wav": dict(freq_hz=55.0, duration_ms=100.0, left_gain=0.25, right_gain=0.0),
        "shokz_55hz_right.wav": dict(freq_hz=55.0, duration_ms=100.0, left_gain=0.0, right_gain=0.25),
        "shokz_55hz_both.wav": dict(freq_hz=55.0, duration_ms=100.0, left_gain=0.22, right_gain=0.22),
        "shokz_60hz_double.wav": dict(freq_hz=60.0, duration_ms=80.0, left_gain=0.22, right_gain=0.22, double_tap=True),
    }
    paths = []
    for name, kw in specs.items():
        p = os.path.join(out_dir, name)
        write_wav(p, make_shokz_pulse(**kw))
        paths.append(p)
    return paths


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(__file__), "shokz_wavs")
    files = generate_default_pack(out)
    print("Generated Shokz test WAVs:")
    for f in files:
        print(" ", f)
