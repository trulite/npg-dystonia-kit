# NPG Dystonia Kit — Roadmap

## Phase 1: Monday N=1 Signal Harvest & YouTube Autonomy (Current)
- **Hardware (Pillow-Safe, Zero Headsets):** NPG Lite Beast Pack (6-ch wireless EMG + `VibZ+` haptic motor) + **2-piece adjustable open-front TPU neckband** (`hardware/pillow_safe_adjustable_band.scad`, flat `1 mm` micro-Velcro rear bridge) + 3M Red Dot Ag/AgCl snap electrodes + Android tablet on an eye-level stand (normal tablet speakers — skip Shokz for bed/pillow comfort).
- **Step 1:** Record 3-min **You vs. Him** baseline (`analyze_monday.py`) to confirm 4–12 Hz cross-muscle coherence and test **Case A (neck leads forearm)** vs. **Case B (parallel drive)**.
- **Step 2:** Enable causal 4–12 Hz YouTube click gate (`replay_action_sim.py` / Wireless ADB) so accidental dystonic clenches stop causing misclicks.

## Phase 2: Decentralized Closed-Loop Sham-Controlled Bandit (Weeks 1–4)
- Run 5-minute batched sessions while he watches YouTube, logging `(pre_EMG, cue_or_sham, post_EMG_0.15_to_4s)` with a mandatory **20% silent sham** and a **150 ms buzz-blanking guard** (ignores TPU-conducted motor shake).
- Search Konczak-informed **40–100 Hz** cue space across **VibZ+ (soft neck/shoulder/wrist band)** + optional gentle pressure micro-servo or second coin motor for spatial anti-habituation.
- Keep discounted sliding-window Bandit + rebound penalty (0.15–4 s) + auto-ban for tightening/TVR arms; graduate standalone loop to on-device Android (BLE + Accessibility Service) or ESP32-C6.

## Phase 3: Multi-Patient Dystonia Response Simulator (N=10 → N=100+)
- Partner with clinical PM&R / neurology teams (ethics/IRB-approved) to collect standardized, anonymized `(EMG_state, cue_or_sham, ΔEMG_next_4s)` trajectories.
- **Architecture idea to revisit (from OLM — [arXiv:2612.22806](https://arxiv.org/abs/2612.22806), *"Operator Language Model: a world model of PDEs with the precision of numerical solvers"*):**
  - Use a **JEPA latent dynamics prior** trained on sparse 6-channel surface EMG to infer **unobserved coupled internal CNS oscillator states** even as dystonia drifts over time.
  - Pair the neural prior with a **coupled-oscillator / biophysical corrector** (predictor–corrector pattern) to warm-start new patients' Bandits in minutes instead of weeks.
