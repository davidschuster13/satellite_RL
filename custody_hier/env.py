"""Realistic multi-agent satellite custody environment (PettingZoo).

Constraints that create the paper's performance gap:
  - Range-limited ISL + packet dropout (no global team state unless connected)
  - Sensor noise and spatially inconsistent false-positive ghosts
  - Keplerian + J2 motion and a fuel/power budget
  - Persistent custody of moving ground targets (same operational tip rule
    as marl_custody_model_new_5.py: must re-tip every step while visible)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from .config import (
    FEATURES_PER_TARGET,
    HARD,
    MAX_NEIGHBORS,
    MAX_SATS,
    MAX_TARGETS,
    MSG_DIM,
    EnvConfig,
    obs_dim,
)
from .orbits import (
    RE,
    ang_dist_deg,
    apply_dv,
    eci_from_elements,
    eci_to_latlon,
    rk4_step,
)


class RealisticCustodyEnv(ParallelEnv):
    metadata = {"name": "realistic_custody_v1", "render_modes": []}

    def __init__(
        self,
        config: Optional[EnvConfig] = None,
        obs_mode: str = "graph",
        action_mode: str = "hier",
    ):
        super().__init__()
        self.cfg = config or HARD
        self.obs_mode = obs_mode  # local | graph | privileged
        self.action_mode = action_mode  # flat | hier
        self.num_sats = int(self.cfg.num_sats)
        self.num_targets = int(self.cfg.num_targets)
        assert 1 <= self.num_sats <= MAX_SATS
        assert 1 <= self.num_targets <= MAX_TARGETS

        self.agents = [f"sat_{i}" for i in range(self.num_sats)]
        self.possible_agents = self.agents[:]
        self.max_steps = int(self.cfg.max_steps)
        self._odim = obs_dim()

        self.observation_spaces = {
            a: spaces.Box(-1.0, 1.0, shape=(self._odim,), dtype=np.float32) for a in self.agents
        }
        if action_mode == "hier":
            self.action_spaces = {
                a: spaces.MultiDiscrete([self.num_targets + 1, 5]) for a in self.agents
            }
        else:
            self.action_spaces = {
                a: spaces.Discrete(self.num_targets + 1) for a in self.agents
            }

        self.rng = np.random.RandomState(self.cfg.seed)
        self._init_state_arrays()

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    def _init_state_arrays(self):
        n, t = self.num_sats, self.num_targets
        self.r = np.zeros((n, 3))
        self.v = np.zeros((n, 3))
        self.fuel = np.ones(n)
        self.power = np.ones(n)
        self.current_custody = np.full(t, -1, dtype=int)
        self.active_tips = np.zeros((n, t), dtype=bool)
        self.t_sec = 0.0
        self.step_count = 0
        self.tgt_lat = np.zeros(t)
        self.tgt_lon = np.zeros(t)
        self.tgt_vlat = np.zeros(t)
        self.tgt_vlon = np.zeros(t)
        self.graph = np.zeros((n, n), dtype=bool)
        self.comm_volume = 0
        self.fuel_used = 0.0
        self.true_visible = np.zeros((n, t), dtype=bool)
        self.det_lat = np.zeros((n, t))
        self.det_lon = np.zeros((n, t))
        self.det_vis = np.zeros((n, t), dtype=bool)  # reported slot occupancy (may be a ghost)
        self.det_conf = np.zeros((n, t))
        self.true_det = np.zeros((n, t), dtype=bool)  # physics, not shown in local obs
        self.ghost_lat = np.zeros(n)
        self.ghost_lon = np.zeros(n)
        self.ghost_on = np.zeros(n, dtype=bool)
        self.ghost_life = np.zeros(n, dtype=int)
        self.ghost_slot = np.full(n, -1, dtype=int)
        self.track_lat = np.zeros((n, t))
        self.track_lon = np.zeros((n, t))
        self.track_age = np.zeros((n, t), dtype=int)
        self.track_on = np.zeros((n, t), dtype=bool)
        self.prev_det_lat = np.zeros((n, t))
        self.prev_det_lon = np.zeros((n, t))
        self.prev_det_on = np.zeros((n, t), dtype=bool)
        self.assignment = np.full(n, -1, dtype=int)
        self.lat = np.zeros(n)
        self.lon = np.zeros(n)
        self.track_log = []  # (step, sat_lats, sat_lons, tgt_lats, tgt_lons, custody)

    def _place_constellation(self):
        """Walker-style spread (original custody geometry): RAAN diversity so a
        target stays in *someone's* FOV most of the time. For N>=8, pair two
        sats per plane so in-plane ISL can still form."""
        a = RE + self.cfg.altitude_km
        n = self.num_sats
        if n >= 8:
            n_planes = n // 2
            per_plane = 2
        else:
            n_planes = n
            per_plane = 1
        idx = 0
        for p in range(n_planes):
            raan = p * (360.0 / n_planes)
            for j in range(per_plane):
                m_anom = j * self.cfg.inplane_sep_deg
                self.r[idx], self.v[idx] = eci_from_elements(
                    a, self.cfg.inclination_deg, raan, m_anom
                )
                idx += 1
        assert idx == n

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.RandomState(int(seed))
        self._init_state_arrays()
        self.fuel[:] = self.cfg.fuel_init
        self.power[:] = self.cfg.power_init
        self._place_constellation()
        for i in range(self.num_sats):
            self.lat[i], self.lon[i] = eci_to_latlon(self.r[i], self.t_sec)
        band = 42.0
        # Start each target near a different plane's subpoint (persistent custody).
        for t in range(self.num_targets):
            s = t % self.num_sats
            self.tgt_lat[t] = float(np.clip(self.lat[s] + self.rng.uniform(-4.0, 4.0), -band, band))
            self.tgt_lon[t] = float(((self.lon[s] + self.rng.uniform(-8.0, 8.0) + 180.0) % 360.0) - 180.0)
        self.tgt_vlat = self.rng.uniform(-0.02, 0.02, size=self.num_targets)
        self.tgt_vlon = self.rng.uniform(-0.10, 0.10, size=self.num_targets)
        self._update_geometry()
        self._update_sensors_and_graph()
        return self._get_obs(), {a: {} for a in self.agents}

    def _update_geometry(self):
        for i in range(self.num_sats):
            self.lat[i], self.lon[i] = eci_to_latlon(self.r[i], self.t_sec)
        vis = np.zeros((self.num_sats, self.num_targets), dtype=bool)
        for s in range(self.num_sats):
            for t in range(self.num_targets):
                vis[s, t] = ang_dist_deg(self.lat[s], self.lon[s], self.tgt_lat[t], self.tgt_lon[t]) < self.cfg.fov_deg
        self.true_visible = vis

    def _update_sensors_and_graph(self):
        n, nt = self.num_sats, self.num_targets
        noise = self.cfg.sensor_noise_std
        self.det_vis[:] = False
        self.det_conf[:] = 0.0
        self.true_det[:] = False

        # True-target measurements, with misses. Slots are *labeled* but may later
        # be overwritten by a ghost — that is the association problem.
        for s in range(n):
            for t in range(nt):
                if not self.true_visible[s, t]:
                    continue
                if self.rng.rand() < self.cfg.false_negative_rate:
                    continue
                self.true_det[s, t] = True
                self.det_lat[s, t] = self.tgt_lat[t] + self.rng.normal(0.0, noise)
                self.det_lon[s, t] = self.tgt_lon[t] + self.rng.normal(0.0, noise)
                self.det_vis[s, t] = True

        # Independent per-slot clutter: a reported contact may be a ghost even
        # though the true target is in FOV. Tipping that slot points at the ghost.
        for s in range(n):
            for t in range(nt):
                if self.rng.rand() < self.cfg.false_positive_rate:
                    self.det_lat[s, t] = self.lat[s] + self.rng.uniform(-self.cfg.fov_deg, self.cfg.fov_deg)
                    self.det_lon[s, t] = self.lon[s] + self.rng.uniform(-self.cfg.fov_deg, self.cfg.fov_deg)
                    self.det_vis[s, t] = True
                    self.true_det[s, t] = False
        self.ghost_on[:] = False  # unused; overwrite is per-slot now

        g = np.zeros((n, n), dtype=bool)
        vol = 0
        for i in range(n):
            for j in range(i + 1, n):
                d = float(np.linalg.norm(self.r[i] - self.r[j]))
                if d <= self.cfg.comm_range_km and self.rng.rand() > self.cfg.packet_dropout:
                    g[i, j] = g[j, i] = True
                    vol += 1
        self.graph = g
        self.comm_volume = vol

        # ISL track fusion: in a connected component, replace a local ghost
        # with the largest Earth-fixed cluster on that target slot. Pointing
        # then follows the network track, not the corrupted local contact.
        if self.obs_mode in ("graph", "privileged"):
            self._fuse_component_tracks()

        for s in range(n):
            for t in range(nt):
                if not self.det_vis[s, t]:
                    self.det_conf[s, t] = 0.0
                    continue
                conf = 0.0
                for nb in range(n):
                    if not g[s, nb] or not self.det_vis[nb, t]:
                        continue
                    if ang_dist_deg(
                        self.det_lat[s, t], self.det_lon[s, t],
                        self.det_lat[nb, t], self.det_lon[nb, t],
                    ) < self.cfg.cluster_deg:
                        conf += 0.5
                self.det_conf[s, t] = np.clip(conf, 0.0, 1.0)
                # Pointing hits the true target iff the (possibly fused) contact is on it.
                self.true_det[s, t] = (
                    ang_dist_deg(
                        self.det_lat[s, t], self.det_lon[s, t],
                        self.tgt_lat[t], self.tgt_lon[t],
                    )
                    < max(5.0, 3.0 * self.cfg.sensor_noise_std + 2.0)
                )

        # Graph-only track coast: keep last good pointing through ghost frames.
        if self.obs_mode in ("graph", "privileged"):
            self._coast_tracks()

        self.prev_det_lat = self.det_lat.copy()
        self.prev_det_lon = self.det_lon.copy()
        self.prev_det_on = self.det_vis.copy()

    def _fuse_component_tracks(self):
        """Largest agreeing cluster on slot t is the network track for that target."""
        n, nt = self.num_sats, self.num_targets
        for comp in self.connected_components():
            if len(comp) < 2:
                continue
            for t in range(nt):
                pts = []
                for s in comp:
                    if self.det_vis[s, t]:
                        pts.append((s, self.det_lat[s, t], self.det_lon[s, t]))
                if len(pts) < 2:
                    continue
                best = []
                for i, (_, la, lo) in enumerate(pts):
                    cl = [
                        j for j, (_, la2, lo2) in enumerate(pts)
                        if ang_dist_deg(la, lo, la2, lo2) < self.cfg.cluster_deg
                    ]
                    if len(cl) > len(best):
                        best = cl
                if len(best) < 2:
                    continue
                clat = float(np.mean([pts[i][1] for i in best]))
                clon = float(np.mean([pts[i][2] for i in best]))
                # Every member of the component that can see the target adopts the track.
                for s in comp:
                    if not self.true_visible[s, t]:
                        continue
                    self.det_lat[s, t] = clat
                    self.det_lon[s, t] = clon
                    self.det_vis[s, t] = True

    def _coast_tracks(self):
        """Keep last good graph track for a few steps when this frame is clutter."""
        n, nt = self.num_sats, self.num_targets
        hit = max(6.0, 4.0 * self.cfg.sensor_noise_std + 3.0)
        max_age = 10
        for s in range(n):
            for t in range(nt):
                if self.true_det[s, t]:
                    self.track_lat[s, t] = self.det_lat[s, t]
                    self.track_lon[s, t] = self.det_lon[s, t]
                    self.track_age[s, t] = 0
                    self.track_on[s, t] = True
                    continue
                if (
                    self.track_on[s, t]
                    and self.true_visible[s, t]
                    and self.track_age[s, t] < max_age
                ):
                    self.track_age[s, t] += 1
                    self.det_lat[s, t] = self.track_lat[s, t]
                    self.det_lon[s, t] = self.track_lon[s, t]
                    self.det_vis[s, t] = True
                    self.true_det[s, t] = (
                        ang_dist_deg(
                            self.track_lat[s, t], self.track_lon[s, t],
                            self.tgt_lat[t], self.tgt_lon[t],
                        )
                        < hit
                    )
                    self.det_conf[s, t] = max(float(self.det_conf[s, t]), 0.55)
                else:
                    self.track_on[s, t] = False

    def connected_components(self) -> List[List[int]]:
        n = self.num_sats
        seen = np.zeros(n, dtype=bool)
        comps = []
        for i in range(n):
            if seen[i]:
                continue
            stack = [i]
            seen[i] = True
            comp = []
            while stack:
                u = stack.pop()
                comp.append(u)
                for v in range(n):
                    if self.graph[u, v] and not seen[v]:
                        seen[v] = True
                        stack.append(v)
            comps.append(sorted(comp))
        return comps

    def _parse_action(self, act) -> Tuple[int, int]:
        if self.action_mode == "hier":
            arr = np.asarray(act).reshape(-1)
            tip = int(arr[0])
            man = int(arr[1]) if arr.size > 1 else 0
            return tip, man
        return int(act), 0

    def step(self, actions):
        n, nt = self.num_sats, self.num_targets
        self.step_count += 1
        self.active_tips.fill(False)
        maneuvers = np.zeros(n, dtype=int)

        for agent, act in actions.items():
            s = int(agent.split("_")[1])
            tip, man = self._parse_action(act)
            maneuvers[s] = man
            if 1 <= tip <= nt and self.power[s] > 0.05:
                self.active_tips[s, tip - 1] = True
                self.power[s] = max(0.0, self.power[s] - self.cfg.power_tip_cost)
            if 1 <= tip <= nt:
                self.assignment[s] = tip - 1
            elif tip == 0:
                pass

        # Low-level Δv (RTN): 1=prograde, 2=retro, 3=+N, 4=-N
        dv = self.cfg.dv_mps / 1000.0
        for s in range(n):
            man = int(maneuvers[s])
            if man <= 0 or self.fuel[s] < self.cfg.fuel_dv_cost:
                continue
            vec = np.zeros(3)
            if man == 1:
                vec[1] = dv
            elif man == 2:
                vec[1] = -dv
            elif man == 3:
                vec[2] = dv
            elif man == 4:
                vec[2] = -dv
            self.v[s] = apply_dv(self.r[s], self.v[s], vec)
            self.fuel[s] = max(0.0, self.fuel[s] - self.cfg.fuel_dv_cost)
            self.fuel_used += self.cfg.fuel_dv_cost

        # Orbit + targets
        for s in range(n):
            self.r[s], self.v[s] = rk4_step(self.r[s], self.v[s], self.cfg.dt_sec)
        self.t_sec += self.cfg.dt_sec
        self.tgt_lat = np.clip(self.tgt_lat + self.tgt_vlat, -50.0, 50.0)
        self.tgt_lon = ((self.tgt_lon + self.tgt_vlon + 180.0) % 360.0) - 180.0
        self.power = np.clip(self.power + self.cfg.power_regen, 0.0, 1.0)

        self._update_geometry()
        self._update_sensors_and_graph()

        # Custody uses TRUE visibility (physics), tips from actions
        local_r = {a: 0.0 for a in self.agents}
        prev = self.current_custody.copy()
        nxt = prev.copy()
        vis = self.true_visible
        dist = np.zeros((n, nt))
        for s in range(n):
            for t in range(nt):
                dist[s, t] = ang_dist_deg(self.lat[s], self.lon[s], self.tgt_lat[t], self.tgt_lon[t])

        def _good_tip(s, t):
            if not (vis[s, t] and self.active_tips[s, t]):
                return False
            if self.obs_mode == "privileged":
                return True
            return bool(self.true_det[s, t])

        for t in range(nt):
            h = prev[t]
            if h == -1:
                continue
            if vis[h, t]:
                if _good_tip(h, t):
                    local_r[f"sat_{h}"] += 6.0
                else:
                    local_r[f"sat_{h}"] += -7.0
                    nxt[t] = -1
            else:
                local_r[f"sat_{h}"] += -10.0
                nxt[t] = -1

        reserved = {h for h in nxt if h != -1}
        order = list(range(nt))
        if self.step_count % 2:
            order.reverse()
        for t in order:
            if nxt[t] != -1:
                continue
            cands = [s for s in range(n) if _good_tip(s, t) and s not in reserved]
            if not cands:
                continue
            best = min(cands, key=lambda s: dist[s, t])
            nxt[t] = best
            reserved.add(best)
            local_r[f"sat_{best}"] += 14.0

        for s in range(n):
            for t in range(nt):
                if self.active_tips[s, t] and not self.true_det[s, t]:
                    local_r[f"sat_{s}"] += -3.0  # pointed at clutter

        self.current_custody = nxt
        num_held = int(np.sum(nxt != -1))
        prev_held = int(np.sum(prev != -1))
        team = 10.0 * num_held
        if num_held == nt:
            team += 14.0
        if num_held > prev_held:
            team += 8.0 * (num_held - prev_held)
        # Fuel penalty — excessive maneuvering
        team -= 4.0 * float(np.sum(maneuvers > 0))
        rewards = {a: team + local_r[a] for a in self.agents}

        done = self.step_count >= self.max_steps
        term = {a: done for a in self.agents}
        trunc = {a: False for a in self.agents}
        term["__all__"] = done
        trunc["__all__"] = False

        self.track_log.append(
            (
                self.step_count,
                self.lat.copy(),
                self.lon.copy(),
                self.tgt_lat.copy(),
                self.tgt_lon.copy(),
                self.current_custody.copy(),
            )
        )
        infos = {
            a: {
                "custody": num_held / nt,
                "comm_volume": self.comm_volume,
                "fuel_mean": float(self.fuel.mean()),
            }
            for a in self.agents
        }
        return self._get_obs(), rewards, term, trunc, infos

    def _get_obs(self) -> Dict[str, np.ndarray]:
        n, nt = self.num_sats, self.num_targets
        out = {}
        priv = self.obs_mode == "privileged"
        use_graph = self.obs_mode in ("graph", "privileged")
        for s, agent in enumerate(self.agents):
            o = np.zeros(self._odim, dtype=np.float32)
            p = 0
            o[p + s] = 1.0
            p += MAX_SATS
            o[p] = self.fuel[s] * 2 - 1
            o[p + 1] = self.power[s] * 2 - 1
            deg = self.graph[s].sum() / max(1, n - 1)
            o[p + 2] = deg * 2 - 1
            p += 3
            asg = self.assignment[s]
            o[p + (asg + 1 if 0 <= asg < nt else 0)] = 1.0
            p += MAX_TARGETS + 1
            held_any = 1.0 if (self.current_custody != -1).any() else -1.0
            for t in range(MAX_TARGETS):
                slot = p + t * FEATURES_PER_TARGET
                if t >= nt:
                    continue
                if priv:
                    dlat = self.tgt_lat[t] - self.lat[s]
                    dlon = ((self.tgt_lon[t] - self.lon[s] + 180) % 360) - 180
                    dist = ang_dist_deg(self.lat[s], self.lon[s], self.tgt_lat[t], self.tgt_lon[t])
                    vis = 1.0 if self.true_visible[s, t] else -1.0
                    conf = 1.0
                else:
                    if self.det_vis[s, t]:
                        dlat = self.det_lat[s, t] - self.lat[s]
                        dlon = ((self.det_lon[s, t] - self.lon[s] + 180) % 360) - 180
                        dist = ang_dist_deg(self.lat[s], self.lon[s], self.det_lat[s, t], self.det_lon[s, t])
                        vis = 1.0
                        # Local policies do not get consensus. Graph policies do.
                        conf = (self.det_conf[s, t] * 2 - 1) if use_graph else 0.0
                    else:
                        dlat, dlon, dist, vis, conf = 0.0, 0.0, 1.0, -1.0, 0.0
                cid = self.current_custody[t]
                # Local / graph agents only know custody if they hold it OR a neighbor reports it
                know = priv or cid == s
                if (not know) and use_graph and cid >= 0 and self.graph[s, cid]:
                    know = True
                my_hold = 1.0 if cid == s else -1.0
                held = 1.0 if know and cid != -1 else (-1.0 if not know else -1.0)
                if know:
                    held = 1.0 if cid != -1 else -1.0
                o[slot : slot + FEATURES_PER_TARGET] = [
                    np.clip(dlat / 45.0, -1, 1),
                    np.clip(dlon / 180.0, -1, 1),
                    np.clip(dist / 40.0, -1, 1),
                    vis,
                    conf,
                    vis * conf,
                    my_hold,
                    held if (use_graph or priv or cid == s) else -1.0,
                ]
            p += MAX_TARGETS * FEATURES_PER_TARGET
            # Neighbor messages
            nbs = [j for j in range(n) if j != s and (self.graph[s, j] if use_graph else False)]
            nbs = nbs[:MAX_NEIGHBORS]
            for k in range(MAX_NEIGHBORS):
                base = p + k * MSG_DIM
                if k >= len(nbs):
                    continue
                j = nbs[k]
                msg = np.zeros(MSG_DIM, dtype=np.float32)
                msg[0] = self.fuel[j] * 2 - 1
                aj = self.assignment[j]
                msg[1 + (aj + 1 if 0 <= aj < nt else 0)] = 1.0
                off = 1 + MAX_TARGETS + 1
                for t in range(nt):
                    if self.det_vis[j, t]:
                        msg[off + t * 3] = np.clip((self.det_lat[j, t] - self.lat[s]) / 45.0, -1, 1)
                        msg[off + t * 3 + 1] = np.clip((((self.det_lon[j, t] - self.lon[s] + 180) % 360) - 180) / 180.0, -1, 1)
                        msg[off + t * 3 + 2] = self.det_conf[j, t] * 2 - 1
                o[base : base + MSG_DIM] = msg
            p += MAX_NEIGHBORS * MSG_DIM
            mask_off = p
            for k in range(MAX_NEIGHBORS):
                o[mask_off + k] = 1.0 if k < len(nbs) else -1.0
            out[agent] = np.clip(o, -1.0, 1.0)
        return out


def make_env_for_method(method: str, config: Optional[EnvConfig] = None) -> RealisticCustodyEnv:
    cfg = config or HARD
    method = method.lower()
    if method in ("greedy", "ippo", "shared_ppo", "flat"):
        return RealisticCustodyEnv(cfg, obs_mode="local", action_mode="flat")
    if method in ("auction",):
        return RealisticCustodyEnv(cfg, obs_mode="graph", action_mode="flat")
    if method in ("centralized_ppo", "centralized", "privileged"):
        return RealisticCustodyEnv(cfg, obs_mode="privileged", action_mode="flat")
    if method in ("hier_comm", "hier", "hierarchical"):
        return RealisticCustodyEnv(cfg, obs_mode="graph", action_mode="hier")
    raise ValueError(f"unknown method {method}")
