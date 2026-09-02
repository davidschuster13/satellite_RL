"""PettingZoo EO–SAR tip-and-cue collection environment."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from .clouds import CloudField
from .config import FEATURES_PER_SITE, MAX_SATS, MAX_SITES, MIXED, EnvConfig, obs_dim
from .orbits import (
    advance_mean_anomaly,
    circular_state,
    eci_to_latlon,
    in_access,
)

# Discrete actions: 0 = idle; 1..K collect site k; K+1..2K tip partner for site k.
SENSOR_EO = 0
SENSOR_SAR = 1


class EOSARTipEnv(ParallelEnv):
    metadata = {"name": "eosar_tip_v1", "render_modes": []}

    def __init__(self, config: Optional[EnvConfig] = None):
        super().__init__()
        self.cfg = config or MIXED
        assert 1 <= self.cfg.num_sats <= MAX_SATS
        assert 1 <= self.cfg.num_sites <= MAX_SITES
        self.num_eo = int(self.cfg.num_eo)
        self.num_sar = int(self.cfg.num_sar)
        self.num_sats = int(self.cfg.num_sats)
        self.num_aois = int(self.cfg.num_aois)
        self.num_movers = int(self.cfg.num_movers)
        self.num_sites = int(self.cfg.num_sites)
        self.max_steps = int(self.cfg.max_steps)
        self.obs_mode = self.cfg.obs_mode

        self.sensor = np.array(
            [SENSOR_EO] * self.num_eo + [SENSOR_SAR] * self.num_sar, dtype=int
        )
        self.agents = [
            f"{'eo' if self.sensor[i] == SENSOR_EO else 'sar'}_{self._local_idx(i)}"
            for i in range(self.num_sats)
        ]
        self.possible_agents = self.agents[:]
        self._odim = obs_dim()
        n_act = 1 + 2 * self.num_sites
        self.observation_spaces = {
            a: spaces.Box(-1.0, 1.0, shape=(self._odim,), dtype=np.float32)
            for a in self.agents
        }
        self.action_spaces = {
            a: spaces.Discrete(n_act) for a in self.agents
        }
        self.rng = np.random.RandomState(self.cfg.seed)
        self.clouds = CloudField(self.cfg, self.rng)
        self._init_arrays()

    def _local_idx(self, s: int) -> int:
        if self.sensor[s] == SENSOR_EO:
            return int(s)
        return int(s - self.num_eo)

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    def _init_arrays(self):
        n, k = self.num_sats, self.num_sites
        self.m_deg = np.zeros(n)
        self.raan_deg = np.zeros(n)
        self.lat = np.zeros(n)
        self.lon = np.zeros(n)
        self.energy = np.ones(n)
        self.site_lat = np.zeros(k)
        self.site_lon = np.zeros(k)
        self.site_vlat = np.zeros(k)
        self.site_vlon = np.zeros(k)
        self.true_cloud = np.zeros(k)
        self.est_cloud = np.zeros((n, k))
        self.access = np.zeros((n, k), dtype=bool)
        self.collected = np.zeros(k, dtype=bool)  # success this episode
        self.collected_recent = np.zeros(k, dtype=int)
        self.sar_imaged = np.zeros(k, dtype=bool)
        self.pending_tip_to = np.full(k, -1, dtype=int)  # SENSOR_* or -1
        self.pending_tip_ttl = np.zeros(k, dtype=int)
        self.pending_from = np.full(k, -1, dtype=int)
        self.t_sec = 0.0
        self.step_count = 0
        self.event_log: List[dict] = []
        self.frame_log: List[dict] = []
        self.last_success = np.zeros(n, dtype=bool)
        self.last_fail = np.zeros(n, dtype=bool)
        self.ep_stats = self._empty_stats()

    def _empty_stats(self) -> dict:
        return {
            "eo_attempts": 0,
            "eo_success": 0,
            "eo_fail_cloud": 0,
            "eo_fail_access": 0,
            "sar_attempts": 0,
            "sar_success": 0,
            "tips": 0,
            "tip_success": 0,
            "collect_success": 0,
            "collect_attempts": 0,
            "idle": 0,
            "cloud_sum": 0.0,
            "cloud_n": 0,
            "site_access_steps": 0,
            "return_sum": 0.0,
            "quality_sum": 0.0,
        }

    def reset(self, seed: Optional[int] = None, options=None):
        if seed is not None:
            self.rng = np.random.RandomState(int(seed))
            self.clouds = CloudField(self.cfg, self.rng)
        self._init_arrays()
        self.energy[:] = self.cfg.energy_init
        self.t_sec = 0.0
        self.step_count = 0
        self._place_sats()
        self._place_sites()
        self.clouds.reset()
        self._update_geometry_and_clouds()
        self.agents = self.possible_agents[:]
        return self._get_obs(), {a: {} for a in self.agents}

    def _place_sats(self):
        n = self.num_sats
        for s in range(n):
            self.raan_deg[s] = (360.0 * s) / max(1, n)
            self.m_deg[s] = (360.0 * s * 0.37) % 360.0
            if self.sensor[s] == SENSOR_SAR:
                self.m_deg[s] = (self.m_deg[s] + 40.0) % 360.0

    def _place_sites(self):
        # Theater AOIs (N Africa / Med) so 51.6° LEO overflies.
        defaults = [
            (36.8, 10.2),   # Tunis
            (32.9, 13.2),   # Tripoli
            (36.2, 29.1),   # Antalya
            (30.0, 31.2),   # Cairo
            (41.0, 28.9),   # Istanbul
            (28.0, 16.0),
        ]
        for t in range(self.num_aois):
            self.site_lat[t], self.site_lon[t] = defaults[t % len(defaults)]
            jitter = 0.4 * self.rng.randn(2)
            self.site_lat[t] = float(np.clip(self.site_lat[t] + jitter[0], 20.0, 50.0))
            self.site_lon[t] = float(self.site_lon[t] + jitter[1])
        for m in range(self.num_movers):
            t = self.num_aois + m
            self.site_lat[t] = float(self.rng.uniform(28.0, 42.0))
            self.site_lon[t] = float(self.rng.uniform(-5.0, 35.0))
            self.site_vlat[t] = float(self.rng.uniform(-0.04, 0.04))
            self.site_vlon[t] = float(self.rng.uniform(-0.06, 0.06))

    def _update_geometry_and_clouds(self):
        for s in range(self.num_sats):
            r, _ = circular_state(
                self.cfg.altitude_km,
                self.cfg.inclination_deg,
                float(self.raan_deg[s]),
                float(self.m_deg[s]),
            )
            self.lat[s], self.lon[s] = eci_to_latlon(r, self.t_sec)
        self.true_cloud = self.clouds.opacities(self.site_lat, self.site_lon)
        noise = self.cfg.cloud_obs_noise
        for s in range(self.num_sats):
            for t in range(self.num_sites):
                self.access[s, t] = in_access(
                    self.lat[s], self.lon[s],
                    self.site_lat[t], self.site_lon[t],
                    self.cfg.access_deg,
                )
                if self.obs_mode == "privileged":
                    self.est_cloud[s, t] = self.true_cloud[t]
                elif self.access[s, t]:
                    self.est_cloud[s, t] = float(
                        np.clip(self.true_cloud[t] + self.rng.normal(0.0, noise), 0.0, 1.0)
                    )
                else:
                    self.est_cloud[s, t] = 0.0

    def parse_action(self, act: int) -> Tuple[str, int]:
        a = int(act)
        k = self.num_sites
        if a <= 0:
            return "idle", -1
        if 1 <= a <= k:
            return "collect", a - 1
        if k + 1 <= a <= 2 * k:
            return "tip", a - k - 1
        return "idle", -1

    def step(self, actions):
        self.step_count += 1
        n, k = self.num_sats, self.num_sites
        self.last_success[:] = False
        self.last_fail[:] = False
        rewards = {a: 0.0 for a in self.agents}
        self.energy = np.clip(self.energy + self.cfg.energy_regen, 0.0, 1.0)
        self.collected_recent = np.maximum(self.collected_recent - 1, 0)
        self.ep_stats["site_access_steps"] += int(self.access.any(axis=0).sum())

        # Expire tips
        for t in range(k):
            if self.pending_tip_ttl[t] > 0:
                self.pending_tip_ttl[t] -= 1
                if self.pending_tip_ttl[t] <= 0:
                    self.pending_tip_to[t] = -1
                    self.pending_from[t] = -1

        for agent, act in actions.items():
            s = self.agents.index(agent)
            kind, site = self.parse_action(int(np.asarray(act).reshape(-1)[0]))
            if kind == "idle":
                self.ep_stats["idle"] += 1
                if self.access[s].any() and self.energy[s] >= self.cfg.collect_energy:
                    rewards[agent] -= 0.45  # wasted access
                continue
            if kind == "tip":
                rewards[agent] += self._do_tip(s, site)
            elif kind == "collect":
                rewards[agent] += self._do_collect(s, site)

        # Team bonus: confirmed coverage (EO after SAR, or vice versa, same site)
        n_ok = int(self.collected.sum())
        rewards = {a: rewards[a] + 2.0 * n_ok / max(1, k) for a in self.agents}
        self.ep_stats["return_sum"] += float(sum(rewards.values()) / max(1, len(rewards)))

        for t in range(self.num_movers):
            idx = self.num_aois + t
            self.site_lat[idx] = float(np.clip(self.site_lat[idx] + self.site_vlat[idx], 22.0, 50.0))
            self.site_lon[idx] = ((self.site_lon[idx] + self.site_vlon[idx] + 180.0) % 360.0) - 180.0

        for s in range(n):
            self.m_deg[s] = advance_mean_anomaly(
                float(self.m_deg[s]), self.cfg.altitude_km, self.cfg.dt_sec
            )
        self.t_sec += self.cfg.dt_sec
        self.clouds.step()
        self._update_geometry_and_clouds()
        self.ep_stats["cloud_sum"] += float(self.true_cloud.mean())
        self.ep_stats["cloud_n"] += 1
        ev = [e for e in self.event_log if e["step"] == self.step_count]
        self.frame_log.append(
            {
                "step": self.step_count,
                "cloud_mean": float(self.true_cloud.mean()),
                "clouds": self.true_cloud.copy(),
                "eo_ok": sum(e["kind"] == "eo_ok" for e in ev),
                "eo_fail": sum(e["kind"] == "eo_fail" for e in ev),
                "sar_ok": sum(e["kind"] == "sar_ok" for e in ev),
                "tips": sum(e["kind"] == "tip" for e in ev),
            }
        )

        done = self.step_count >= self.max_steps
        term = {a: done for a in self.agents}
        trunc = {a: False for a in self.agents}
        term["__all__"] = done
        trunc["__all__"] = False
        infos = {a: dict(self._info()) for a in self.agents}
        return self._get_obs(), rewards, term, trunc, infos

    def _do_tip(self, s: int, site: int) -> float:
        if site < 0 or site >= self.num_sites:
            return -0.2
        if self.energy[s] < self.cfg.tip_energy:
            return -0.15
        self.energy[s] -= self.cfg.tip_energy
        partner = SENSOR_SAR if self.sensor[s] == SENSOR_EO else SENSOR_EO
        self.pending_tip_to[site] = partner
        self.pending_tip_ttl[site] = self.cfg.tip_ttl_steps
        self.pending_from[site] = s
        self.ep_stats["tips"] += 1
        self.event_log.append(
            {
                "step": self.step_count,
                "kind": "tip",
                "sat": s,
                "site": site,
                "to": partner,
                "cloud": float(self.true_cloud[site]),
            }
        )
        return -0.05  # wasted unless a partner later collects

    def _do_collect(self, s: int, site: int) -> float:
        if site < 0 or site >= self.num_sites:
            return -0.2
        self.ep_stats["collect_attempts"] += 1
        is_eo = self.sensor[s] == SENSOR_EO
        if is_eo:
            self.ep_stats["eo_attempts"] += 1
        else:
            self.ep_stats["sar_attempts"] += 1

        if self.energy[s] < self.cfg.collect_energy:
            self.last_fail[s] = True
            return -0.2
        if not self.access[s, site]:
            self.last_fail[s] = True
            if is_eo:
                self.ep_stats["eo_fail_access"] += 1
            return -0.15

        self.energy[s] -= self.cfg.collect_energy
        cloud = float(self.true_cloud[site])
        clear = cloud < self.cfg.cloud_threshold

        if is_eo:
            if not clear:
                self.last_fail[s] = True
                self.ep_stats["eo_fail_cloud"] += 1
                self.event_log.append(
                    {
                        "step": self.step_count,
                        "kind": "eo_fail",
                        "sat": s,
                        "site": site,
                        "cloud": cloud,
                    }
                )
                return -0.45
            q = self.cfg.eo_quality
            r = 3.6
            if self.sar_imaged[site]:
                r += 1.1  # visual confirm after SAR
            if self.pending_tip_to[site] == SENSOR_EO:
                r += 0.6
                self.ep_stats["tip_success"] += 1
                self.pending_tip_to[site] = -1
                self.pending_tip_ttl[site] = 0
            self._mark_success(s, site, "eo_ok", q, cloud)
            if self.collected_recent[site] > 0:
                r -= 0.7  # redundant
            return r

        # SAR: all-weather, lower quality, wasteful if EO was clearly available
        q = self.cfg.sar_quality * (1.0 - self.cfg.sar_cloud_degrade * cloud)
        r = 2.0 * q / self.cfg.sar_quality
        if clear:
            r -= 0.55  # EO would have been better
        if self.pending_tip_to[site] == SENSOR_SAR:
            r += 0.7
            self.ep_stats["tip_success"] += 1
            self.pending_tip_to[site] = -1
            self.pending_tip_ttl[site] = 0
        self.sar_imaged[site] = True
        self._mark_success(s, site, "sar_ok", q, cloud)
        if self.collected_recent[site] > self.cfg.confirm_window // 2:
            r -= 0.4
        return r

    def _mark_success(self, s: int, site: int, kind: str, quality: float, cloud: float):
        self.last_success[s] = True
        self.collected[site] = True
        self.collected_recent[site] = self.cfg.confirm_window
        self.ep_stats["collect_success"] += 1
        self.ep_stats["quality_sum"] += float(quality)
        if self.sensor[s] == SENSOR_EO:
            self.ep_stats["eo_success"] += 1
        else:
            self.ep_stats["sar_success"] += 1
        self.event_log.append(
            {
                "step": self.step_count,
                "kind": kind,
                "sat": s,
                "site": site,
                "cloud": cloud,
                "quality": quality,
            }
        )

    def _team_cloud_cue(self) -> float:
        if self.obs_mode == "local":
            return 0.0
        return float(2.0 * self.true_cloud.mean() - 1.0)

    def _get_obs(self) -> Dict[str, np.ndarray]:
        out = {}
        k = self.num_sites
        priv = self.obs_mode == "privileged"
        team = self.obs_mode in ("team", "privileged")
        cue = self._team_cloud_cue()
        for s, agent in enumerate(self.agents):
            o = np.zeros(self._odim, dtype=np.float32)
            o[s] = 1.0
            p = MAX_SATS
            o[p] = 1.0 if self.sensor[s] == SENSOR_EO else -1.0
            o[p + 1] = float(self.energy[s] * 2 - 1)
            o[p + 2] = 1.0 if self.last_success[s] else -1.0
            o[p + 3] = 1.0 if self.last_fail[s] else -1.0
            o[p + 4] = cue
            p = MAX_SATS + 5
            for t in range(MAX_SITES):
                base = p + t * FEATURES_PER_SITE
                if t >= k:
                    continue
                acc = 1.0 if self.access[s, t] else -1.0
                if priv:
                    cld = float(self.true_cloud[t] * 2 - 1)
                elif self.access[s, t] or team:
                    cld = float(self.est_cloud[s, t] * 2 - 1) if self.access[s, t] else cue
                else:
                    cld = 0.0
                rec = 1.0 if self.collected_recent[t] > 0 else -1.0
                tip_in = (
                    1.0
                    if self.pending_tip_to[t] == self.sensor[s] and self.pending_tip_ttl[t] > 0
                    else -1.0
                )
                tip_out = (
                    1.0
                    if self.pending_from[t] == s and self.pending_tip_ttl[t] > 0
                    else -1.0
                )
                o[base : base + 5] = [acc, cld, rec, tip_in, tip_out]
            out[agent] = np.clip(o, -1.0, 1.0)
        return out

    def _info(self) -> dict:
        att = max(1, self.ep_stats["collect_attempts"])
        return {
            "collect_success_rate": self.ep_stats["collect_success"] / att,
            "eo_success": self.ep_stats["eo_success"],
            "eo_fail_cloud": self.ep_stats["eo_fail_cloud"],
            "sar_success": self.ep_stats["sar_success"],
            "tips": self.ep_stats["tips"],
            "coverage": float(self.collected.mean()),
            "cloud_mean": float(self.true_cloud.mean()),
        }

    def episode_metrics(self) -> dict:
        st = self.ep_stats
        att = max(1, st["collect_attempts"])
        eo_att = max(1, st["eo_attempts"])
        steps = max(1, self.step_count * self.num_sats)
        cloud_n = max(1, st["cloud_n"])
        return {
            "collect_success_rate": st["collect_success"] / att,
            "collect_attempts": st["collect_attempts"],
            "collect_success": st["collect_success"],
            "eo_attempts": st["eo_attempts"],
            "eo_success": st["eo_success"],
            "eo_success_rate": st["eo_success"] / eo_att,
            "eo_fail_cloud": st["eo_fail_cloud"],
            "eo_fail_access": st["eo_fail_access"],
            "sar_attempts": st["sar_attempts"],
            "sar_success": st["sar_success"],
            "tips": st["tips"],
            "sar_usage_rate": st["sar_attempts"] / steps,
            "tip_rate": st["tips"] / steps,
            "tip_success_rate": st["tip_success"] / max(1, st["tips"]),
            "confirmed_coverage": float(self.collected.mean()),
            "successes_per_episode": float(st["collect_success"]),
            "quality_per_episode": float(st["quality_sum"]),
            "opportunity_success": st["collect_success"] / max(1, st["site_access_steps"]),
            "mean_return": st["return_sum"] / max(1, self.step_count),
            "cloud_mean": st["cloud_sum"] / cloud_n,
        }


def make_env(preset: str = "mixed", obs_mode: str = "local", **kwargs) -> EOSARTipEnv:
    from dataclasses import replace
    from .config import PRESETS

    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset}; expected {list(PRESETS)}")
    cfg = replace(PRESETS[preset], obs_mode=obs_mode, **kwargs)
    return EOSARTipEnv(cfg)


def make_env_for_method(method: str, config: Optional[EnvConfig] = None) -> EOSARTipEnv:
    """Heuristics get local or privileged obs. RL names are not accepted here."""
    from dataclasses import replace

    method = method.lower()
    cfg = config or MIXED
    if method in ("privileged_oracle", "privileged", "oracle"):
        return EOSARTipEnv(replace(cfg, obs_mode="privileged"))
    if method in (
        "random",
        "eo_greedy",
        "sar_greedy",
        "phenomenology_heuristic",
        "phenomenology",
        "phenomenology_no_tip",
        "shared_ppo",
    ):
        return EOSARTipEnv(replace(cfg, obs_mode="local"))
    raise ValueError(f"unknown method {method}")
