"""EO–SAR tip-and-cue environment configuration (Remote Sensing paper).

Isolated from custody_hier / marl_custody_*. Cloud-blocked optical collection
is the constraint; ISL clutter fusion is out of scope.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict


MAX_SATS = 8
MAX_SITES = 6  # AOIs + optional movers, padded in observations
FEATURES_PER_SITE = 5  # access, cloud_est, collected_recent, tip_in, tip_out


def obs_dim() -> int:
    # id one-hot + type, energy, last_ok, last_fail, team_cloud_cue + per-site
    return MAX_SATS + 5 + MAX_SITES * FEATURES_PER_SITE


@dataclass
class EnvConfig:
    num_eo: int = 3
    num_sar: int = 2
    num_aois: int = 3
    num_movers: int = 0
    max_steps: int = 300
    dt_sec: float = 60.0
    altitude_km: float = 550.0
    inclination_deg: float = 51.6
    # Taskable collect cone (nadir angle). Wider than a real imager FOV so
    # a 300-step episode has several access windows; still intermittent.
    access_deg: float = 16.0
    cloud_threshold: float = 0.35
    cloud_mean: float = 0.45
    cloud_std: float = 0.22
    cloud_temporal_corr: float = 0.90
    cloud_spatial_sigma_deg: float = 6.0
    cloud_advect_lon_deg: float = 0.18  # eastward drift per step
    cloud_obs_noise: float = 0.08
    eo_quality: float = 1.0
    sar_quality: float = 0.55
    sar_cloud_degrade: float = 0.12  # mild quality loss under opaque cloud
    energy_init: float = 1.0
    collect_energy: float = 0.020
    tip_energy: float = 0.008
    energy_regen: float = 0.012
    tip_ttl_steps: int = 8
    confirm_window: int = 24
    seed: int = 0
    obs_mode: str = "local"  # local | team | privileged

    @property
    def num_sats(self) -> int:
        return int(self.num_eo + self.num_sar)

    @property
    def num_sites(self) -> int:
        return int(self.num_aois + self.num_movers)


CLEAR = EnvConfig(
    cloud_mean=0.08,
    cloud_std=0.06,
    cloud_obs_noise=0.03,
)

MIXED = EnvConfig(
    cloud_mean=0.45,
    cloud_std=0.22,
    cloud_obs_noise=0.08,
)

HEAVY = EnvConfig(
    cloud_mean=0.78,
    cloud_std=0.12,
    cloud_obs_noise=0.10,
)

PRESETS: Dict[str, EnvConfig] = {"clear": CLEAR, "mixed": MIXED, "heavy": HEAVY}


def with_obs(cfg: EnvConfig, obs_mode: str) -> EnvConfig:
    return replace(cfg, obs_mode=obs_mode)
