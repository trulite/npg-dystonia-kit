"""Strict pytest suite verifying DSP, lag, coherence, HDM, and Sham-Bandit invariants."""

from __future__ import annotations

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from dsp import am_demodulate_emg
from bandit_hdm import HDMPrototypeMatcher
from benchmark_sim import (
    analyze_session,
    run_bandit_simulation,
    simulate_dystonic_session,
    simulate_healthy_session,
)
from shokz_taps import generate_default_pack


def test_healthy_has_low_4_12_coherence():
    res = analyze_session(simulate_healthy_session(60.0, fs=250.0, seed=11), fs=250.0)
    assert res["coh_neck_flex"] < 0.25, f"Healthy neck-flex coherence too high: {res}"
    assert res["coh_flex_ext"] < 0.25, f"Healthy flex-ext coherence too high: {res}"


def test_dystonic_recovers_exact_180ms_neck_lead_and_high_coherence():
    res = analyze_session(
        simulate_dystonic_session(60.0, fs=250.0, neck_lead_ms=180.0, seed=22),
        fs=250.0,
    )
    assert res["coh_neck_flex"] > 0.45, f"Expected high 4-12 Hz lock: {res}"
    assert res["coh_flex_ext"] > 0.45, f"Expected high flex-ext lock: {res}"
    assert abs(res["neck_to_flex_lag_ms"] - 180.0) <= 15.0, f"Lag error: {res}"


def test_dystonic_recovers_0ms_parallel_drive():
    res = analyze_session(
        simulate_dystonic_session(60.0, fs=250.0, neck_lead_ms=0.0, seed=33),
        fs=250.0,
    )
    assert abs(res["neck_to_flex_lag_ms"]) <= 15.0, f"0ms lag error: {res}"


def test_causal_demodulator_tracks_dystonic_vs_healthy_power():
    fs = 250.0
    h = simulate_healthy_session(20.0, fs=fs, seed=4)
    d = simulate_dystonic_session(20.0, fs=fs, neck_lead_ms=180.0, seed=5)
    h_pow = float(np.mean(am_demodulate_emg(h["neck"], fs, causal=True)["power_4_12"][500:]))
    d_pow = float(np.mean(am_demodulate_emg(d["neck"], fs, causal=True)["power_4_12"][500:]))
    assert d_pow > 4.0 * h_pow, f"Causal 4-12 Hz power did not separate: healthy={h_pow}, dyst={d_pow}"


def test_bandit_finds_winners_and_bans_tvr_and_rebound():
    rep = run_bandit_simulation(null_world=False, n_trials=90, seed=42)
    assert rep["VIBZ_GOOD"]["beats_sham"], f"Failed to detect VIBZ_GOOD: {rep}"
    assert rep["VIBZ_TVR_BAD"]["banned"], f"Failed to auto-ban TVR arm: {rep}"
    assert rep["VIBZ_REBOUND"]["banned"], f"Failed to auto-ban rebound arm: {rep}"


def test_bandit_null_world_does_not_hallucinate_winners():
    rep = run_bandit_simulation(null_world=True, n_trials=90, seed=99)
    winners = [k for k, v in rep.items() if v["beats_sham"]]
    assert len(winners) == 0, f"Hallucinated winners in null world: {winners} -> {rep}"


def test_hdm_1shot_adaptation():
    hdm = HDMPrototypeMatcher(dim=4)
    hdm.add_example("clean_click", np.array([0.05, 0.9, 0.1, 0.05]))
    hdm.add_example("dystonic_flare", np.array([0.85, 0.8, 0.8, 0.75]))
    pred_clean, _ = hdm.predict(np.array([0.08, 0.85, 0.12, 0.08]))
    pred_flare, _ = hdm.predict(np.array([0.80, 0.75, 0.82, 0.70]))
    assert pred_clean == "clean_click"
    assert pred_flare == "dystonic_flare"


def test_shokz_wav_generation(tmp_path):
    files = generate_default_pack(str(tmp_path))
    assert len(files) == 4
    for f in files:
        assert os.path.exists(f) and os.path.getsize(f) > 1000
