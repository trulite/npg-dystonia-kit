"""Lightweight HDM associative matcher + sham-controlled discounted Bandit.

Both components use tiny fixed-size arrays so they port 1-to-1 to ESP32-C6 C++
(<20 KB RAM) while running full sham-controlled offline evaluation on laptop.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np


class HDMPrototypeMatcher:
    """1-shot associative memory over normalized EMG feature vectors.

    Adapts to daily electrode/posture drift by storing or updating normalized
    class prototypes without gradient backprop or catastrophic forgetting.
    """

    def __init__(self, dim: int, lr: float = 0.25) -> None:
        self.dim = dim
        self.lr = lr
        self.prototypes: Dict[str, np.ndarray] = {}

    @staticmethod
    def _norm(v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=np.float64).ravel()
        return v / (float(np.linalg.norm(v)) + 1e-12)

    def add_example(self, label: str, feat: np.ndarray) -> None:
        u = self._norm(feat)
        if label not in self.prototypes:
            self.prototypes[label] = u
        else:
            blended = (1.0 - self.lr) * self.prototypes[label] + self.lr * u
            self.prototypes[label] = self._norm(blended)

    def predict(self, feat: np.ndarray) -> Tuple[str, Dict[str, float]]:
        u = self._norm(feat)
        scores = {k: float(np.dot(u, p)) for k, p in self.prototypes.items()}
        best = max(scores, key=scores.get)
        return best, scores


@dataclass
class ArmStats:
    name: str
    rewards: List[float] = field(default_factory=list)
    banned: bool = False


class ShamControlledBandit:
    """Discounted Thompson-Sampling Bandit with mandatory 20% silent sham & safety bans.

    Key scientific safeguards:
      1. `SILENT_SHAM` is always sampled with >= sham_prob (default 20%).
      2. Rebound-aware reward: scores 0-1.5s AND 1.5-4.0s post-stimulus so rebound
         patterns that snap back harder are penalized.
      3. Auto-ban: any arm that significantly worsens flares vs. sham (e.g. TVR) is banned.
      4. Discounted sliding window (forgetting factor) prevents habituation lock-in.
    """

    def __init__(
        self,
        arm_names: List[str],
        sham_name: str = "SILENT_SHAM",
        sham_prob: float = 0.20,
        window: int = 25,
        seed: int = 42,
    ) -> None:
        if sham_name not in arm_names:
            raise ValueError(f"Mandatory sham arm '{sham_name}' missing from arm_names")
        self.sham_name = sham_name
        self.sham_prob = sham_prob
        self.window = window
        self.rng = np.random.default_rng(seed)
        self.arms: Dict[str, ArmStats] = {n: ArmStats(n) for n in arm_names}
        self._last_arm: str | None = None
        self._streak: int = 0

    def select_arm(self) -> str:
        # Mandatory sham allocation for honest counterfactual baseline
        if self.rng.random() < self.sham_prob:
            return self.sham_name

        candidates = [
            a for name, a in self.arms.items()
            if name != self.sham_name and not a.banned
        ]
        if not candidates:
            return self.sham_name

        best_arm = candidates[0].name
        best_sample = -1e9
        for a in candidates:
            recent = a.rewards[-self.window:]
            if len(recent) < 2:
                # Optimistic exploration on un-tested arms
                sample = 1.0 + float(self.rng.normal(0.0, 0.2))
            else:
                mu = float(np.mean(recent))
                sd = float(np.std(recent, ddof=1)) + 0.05
                se = sd / math.sqrt(len(recent))
                sample = float(self.rng.normal(mu, se))
            # Anti-habituation streak penalty
            if a.name == self._last_arm and self._streak >= 2:
                sample -= 0.15
            if sample > best_sample:
                best_sample = sample
                best_arm = a.name

        if best_arm == self._last_arm:
            self._streak += 1
        else:
            self._last_arm = best_arm
            self._streak = 1
        return best_arm

    def update(self, arm_name: str, reward: float) -> None:
        self.arms[arm_name].rewards.append(float(reward))
        self._check_safety_bans()

    def _check_safety_bans(self) -> None:
        sham_r = self.arms[self.sham_name].rewards[-self.window:]
        if len(sham_r) < 3:
            return
        sham_mu = float(np.mean(sham_r))
        sham_var = float(np.var(sham_r, ddof=1)) + 1e-4

        for name, a in self.arms.items():
            if name == self.sham_name or a.banned:
                continue
            r = a.rewards[-self.window:]
            if len(r) < 2:
                continue
            mu = float(np.mean(r))
            var = float(np.var(r, ddof=1)) + 1e-4
            se = math.sqrt(var / len(r) + sham_var / len(sham_r))
            z = (mu - sham_mu) / se
            # Auto-ban if clearly worse than silent sham (e.g., Tonic Vibration Reflex / rebound)
            if (len(r) >= 4 and z < -2.0) or (len(r) >= 2 and mu < -0.15 and z < -2.5):
                a.banned = True

    def report_vs_sham(self) -> Dict[str, dict]:
        """Compute sham-corrected effect size and z-score for every arm."""
        sham_r = self.arms[self.sham_name].rewards[-self.window:]
        sham_mu = float(np.mean(sham_r)) if sham_r else 0.0
        sham_var = float(np.var(sham_r, ddof=1)) if len(sham_r) > 1 else 0.05
        out: Dict[str, dict] = {}
        for name, a in self.arms.items():
            r = a.rewards[-self.window:]
            mu = float(np.mean(r)) if r else 0.0
            var = float(np.var(r, ddof=1)) if len(r) > 1 else 0.05
            if name == self.sham_name or not sham_r or not r:
                z = 0.0
            else:
                se = math.sqrt(var / max(1, len(r)) + sham_var / max(1, len(sham_r)) + 1e-8)
                z = (mu - sham_mu) / se
            out[name] = {
                "n": len(r),
                "mean_reward": round(mu, 4),
                "delta_vs_sham": round(mu - sham_mu, 4),
                "z_vs_sham": round(z, 2),
                "banned": a.banned,
                "beats_sham": (name != self.sham_name and not a.banned and z > 2.0),
            }
        return out


def compute_rebound_aware_reward(
    pre_power: float,
    early_post_power: float,
    late_post_power: float,
    rebound_weight: float = 1.5,
) -> float:
    """Reward = % drop in 4-12 Hz power over 0-4s, penalizing late rebound (1.5-4s)."""
    base = pre_power + 1e-9
    early_drop = (pre_power - early_post_power) / base
    late_drop = (pre_power - late_post_power) / base
    # If late_drop < 0 (spasm snapped back harder than pre-flare!), penalize heavily
    if late_drop < 0.0:
        return 0.5 * early_drop + rebound_weight * late_drop
    return 0.5 * early_drop + 0.5 * late_drop
