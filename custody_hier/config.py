"""Experiment and environment configuration.

Original marl_custody_model_new_5.py is left untouched; this package is the
communication-aware hierarchical paper code.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict


MAX_SATS = 12
MAX_TARGETS = 4
MAX_NEIGHBORS = 6
# neighbor message: fuel + assignment one-hot (MAX_TARGETS+1) + per-target (dlat, dlon, conf)
MSG_DIM = 1 + (MAX_TARGETS + 1) + MAX_TARGETS * 3  # 18

FEATURES_PER_TARGET = 8  # dlat, dlon, dist, visible, conf, snr, my_hold, held_local


def obs_dim() -> int:
    # one-hot id + fuel,power,degree,assigned_oh + targets + neighbor msgs + mask
    return (
        MAX_SATS
        + 3
        + (MAX_TARGETS + 1)
        + MAX_TARGETS * FEATURES_PER_TARGET
        + MAX_NEIGHBORS * MSG_DIM
        + MAX_NEIGHBORS
    )


@dataclass
class EnvConfig:
    num_sats: int = 4
    num_targets: int = 2
    max_steps: int = 240
    dt_sec: float = 60.0
    altitude_km: float = 550.0
    inclination_deg: float = 45.0
    fov_deg: float = 58.0
    comm_range_km: float = 3500.0
    packet_dropout: float = 0.05
    sensor_noise_std: float = 0.04  # degrees
    false_positive_rate: float = 0.15
    false_negative_rate: float = 0.0
    ghost_lifetime: int = 6
    fuel_init: float = 1.0
    fuel_dv_cost: float = 0.045
    dv_mps: float = 2.0
    power_init: float = 1.0
    power_tip_cost: float = 0.004
    power_regen: float = 0.003
    cluster_deg: float = 4.0  # consensus gate for shared detections
    persist_deg: float = 3.5  # local track persistence
    inplane_sep_deg: float = 25.0  # pair spacing when N>=8
    seed: int = 0

    def targets_for_sats(self) -> int:
        return {4: 2, 8: 3, 12: 4}.get(self.num_sats, max(2, self.num_sats // 3))


EASY = EnvConfig(
    comm_range_km=2.0e4,
    packet_dropout=0.0,
    sensor_noise_std=0.01,
    false_positive_rate=0.0,
    fuel_init=1.0,
    fuel_dv_cost=0.02,
)

MEDIUM = EnvConfig(
    comm_range_km=11000.0,
    packet_dropout=0.12,
    sensor_noise_std=0.08,
    false_positive_rate=0.35,
    false_negative_rate=0.08,
    fuel_init=0.70,
    fuel_dv_cost=0.05,
)

# Hard: intermittent ISL (adjacent planes ~9800 km), clutter overwrites
# the *labeled* target slots so "copy vis bit → tip" is no longer optimal.
HARD = EnvConfig(
    comm_range_km=11000.0,
    packet_dropout=0.35,
    sensor_noise_std=0.16,
    false_positive_rate=0.40,
    false_negative_rate=0.10,
    ghost_lifetime=8,
    fuel_init=0.38,
    fuel_dv_cost=0.08,
)


def with_sats(cfg: EnvConfig, num_sats: int) -> EnvConfig:
    out = replace(cfg, num_sats=num_sats)
    out.num_targets = out.targets_for_sats()
    return out


PRESETS: Dict[str, EnvConfig] = {"easy": EASY, "medium": MEDIUM, "hard": HARD}
