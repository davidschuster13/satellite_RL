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
    coast_gate_deg,
    credit_gate_deg,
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
        # local | graph | privileged | fusion | coast
        # fusion = neighbor fusion, no coast. coast = local observable coast, no fusion.
        self.obs_mode = obs_mode
        self.action_mode = action_mode  # flat | hier
        self.coast_source, self.use_fusion, self.use_coast, self.use_neighbors = _obs_flags(obs_mode)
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
        # Evaluator-only. Training steps leave this off so the shadow
        # fusion+coast pass does not run during rollout collection.
        self.record_diagnostics = False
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
        self.track_conf = np.zeros((n, t))  # last confirmed (observable) confidence
        self.track_age = np.zeros((n, t), dtype=int)
        self.track_on = np.zeros((n, t), dtype=bool)
        self.prev_det_lat = np.zeros((n, t))
        self.prev_det_lon = np.zeros((n, t))
        self.prev_det_on = np.zeros((n, t), dtype=bool)
        self.assignment = np.full(n, -1, dtype=int)
        self.lat = np.zeros(n)
        self.lon = np.zeros(n)
        self.track_log = []  # (step, sat_lats, sat_lons, tgt_lats, tgt_lons, custody)
        # Diagnostic track, independent of the policy's coast state.
        # 0 raw, 1 fusion rewrote the slot, 2 coast, 3 neighbor-track refresh.
        self.contact_origin = np.zeros((n, t), dtype=np.int8)
        self.fusion_changed = np.zeros((n, t), dtype=bool)
        self.pre_fusion_vis = np.zeros((n, t), dtype=bool)
        self.pre_fusion_lat = np.zeros((n, t))
        self.pre_fusion_lon = np.zeros((n, t))
        self.diag_track_lat = np.zeros((n, t))
        self.diag_track_lon = np.zeros((n, t))
        self.diag_track_conf = np.zeros((n, t))
        self.diag_track_age = np.zeros((n, t), dtype=int)
        self.diag_track_on = np.zeros((n, t), dtype=bool)
        self.diag_prev_det_lat = np.zeros((n, t))
        self.diag_prev_det_lon = np.zeros((n, t))
        self.diag_prev_det_on = np.zeros((n, t), dtype=bool)
        self.diag_frames = 0
        self.diag_vis_any = 0
        self.diag_tgt_frames = 0
        self.diag_local_fov = 0
        self.diag_local_hit = 0
        self.diag_local_fov_agent = np.zeros(n, dtype=np.int64)
        self.diag_local_hit_agent = np.zeros(n, dtype=np.int64)
        self.diag_graph_fov = 0
        self.diag_graph_hit = 0
        self.diag_fusion_slots = 0
        self.diag_fusion_rewrites = 0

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
        band = float(self.cfg.target_spawn_band_deg)
        spawn_lat = float(self.cfg.target_spawn_lat_deg)
        spawn_lon = float(self.cfg.target_spawn_lon_deg)
        # Start each target near a different plane's subpoint (persistent custody).
        for t in range(self.num_targets):
            s = t % self.num_sats
            self.tgt_lat[t] = float(np.clip(self.lat[s] + self.rng.uniform(-spawn_lat, spawn_lat), -band, band))
            self.tgt_lon[t] = float(((self.lon[s] + self.rng.uniform(-spawn_lon, spawn_lon) + 180.0) % 360.0) - 180.0)
        self.tgt_vlat = self.rng.uniform(
            -self.cfg.target_speed_lat, self.cfg.target_speed_lat, size=self.num_targets
        )
        self.tgt_vlon = self.rng.uniform(
            -self.cfg.target_speed_lon, self.cfg.target_speed_lon, size=self.num_targets
        )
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

        # Memoryless contacts, before fusion or coast. Diagnostics only.
        mem_vis = self.det_vis.copy()
        mem_lat = self.det_lat.copy()
        mem_lon = self.det_lon.copy()
        self.pre_fusion_vis = mem_vis
        self.pre_fusion_lat = mem_lat
        self.pre_fusion_lon = mem_lon
        self._accum_local_ceilings(mem_vis, mem_lat, mem_lon)
        if self.record_diagnostics:
            self._accum_graph_ceiling(mem_vis, mem_lat, mem_lon)

        self.contact_origin[:] = 0
        # Coast runs on the memoryless contacts. Fusion is applied after
        # and may refresh a track only when the fused pointing still lies
        # inside the coast gate. A fused ghost cannot replace a coast.
        self._publish_tracks(mem_vis, mem_lat, mem_lon)
        reported = mem_vis | self.det_vis
        self.diag_fusion_slots += int(reported.sum())
        self.diag_fusion_rewrites += int(self.fusion_changed.sum()) if self.use_fusion else 0
        # true_det is an evaluator label. Coast and fusion do not read it.
        self._label_true_contacts()

        self.prev_det_lat = self.det_lat.copy()
        self.prev_det_lon = self.det_lon.copy()
        self.prev_det_on = self.det_vis.copy()

    def _hit_gate_deg(self) -> float:
        return credit_gate_deg(self.cfg)

    def _on_target(self, vis, lat, lon) -> np.ndarray:
        """Evaluator hit test. Same gate as ``_label_true_contacts``."""
        dlat = self.tgt_lat.reshape(1, -1) - lat
        dlon = ((self.tgt_lon.reshape(1, -1) - lon + 180.0) % 360.0) - 180.0
        dist = np.sqrt(dlat * dlat + dlon * dlon)
        return vis & (dist < self._hit_gate_deg())

    def _pointing_changed(self, vis0, lat0, lon0) -> np.ndarray:
        changed = self.det_vis != vis0
        both = self.det_vis & vis0
        dlat = self.det_lat - lat0
        dlon = ((self.det_lon - lon0 + 180.0) % 360.0) - 180.0
        dist = np.sqrt(dlat * dlat + dlon * dlon)
        return changed | (both & (dist > 1e-3))

    def _accum_local_ceilings(self, vis, lat, lon):
        """Any-sat true FOV, and memoryless true-det given each agent's FOV."""
        any_vis = np.any(self.true_visible, axis=0)
        self.diag_frames += 1
        self.diag_tgt_frames += int(self.num_targets)
        self.diag_vis_any += int(np.sum(any_vis))
        hit = self._on_target(vis, lat, lon)
        fov = self.true_visible
        self.diag_local_fov += int(fov.sum())
        self.diag_local_hit += int(np.sum(fov & hit))
        self.diag_local_fov_agent += fov.sum(axis=1).astype(np.int64)
        self.diag_local_hit_agent += (fov & hit).sum(axis=1).astype(np.int64)

    def _swap_diag_tracks(self):
        pairs = (
            ("track_lat", "diag_track_lat"),
            ("track_lon", "diag_track_lon"),
            ("track_conf", "diag_track_conf"),
            ("track_age", "diag_track_age"),
            ("track_on", "diag_track_on"),
            ("prev_det_lat", "diag_prev_det_lat"),
            ("prev_det_lon", "diag_prev_det_lon"),
            ("prev_det_on", "diag_prev_det_on"),
        )
        for live_name, diag_name in pairs:
            live = getattr(self, live_name)
            diag = getattr(self, diag_name)
            tmp = live.copy()
            live[:] = diag
            diag[:] = tmp

    def _accum_graph_ceiling(self, vis, lat, lon):
        """True-det | FOV after non-privileged fusion + coast.

        Uses a private track so the controller's obs mode cannot change the
        ceiling. Restores contacts, flags, and the policy track before return.
        """
        saved = (
            self.det_vis.copy(),
            self.det_lat.copy(),
            self.det_lon.copy(),
            self.det_conf.copy(),
            self.true_det.copy(),
            self.contact_origin.copy(),
            self.fusion_changed.copy(),
        )
        flags = (self.coast_source, self.use_fusion, self.use_coast, self.use_neighbors)
        self._swap_diag_tracks()
        try:
            self.det_vis[:] = vis
            self.det_lat[:] = lat
            self.det_lon[:] = lon
            self.det_conf[:] = 0.0
            self.coast_source = "neighbor"
            self.use_fusion = True
            self.use_coast = True
            self.use_neighbors = True
            self._publish_tracks(vis, lat, lon)
            self._label_true_contacts()
            fov = self.true_visible
            self.diag_graph_fov += int(fov.sum())
            self.diag_graph_hit += int(np.sum(fov & self.true_det))
        finally:
            self.coast_source, self.use_fusion, self.use_coast, self.use_neighbors = flags
            self._swap_diag_tracks()
            (
                self.det_vis[:],
                self.det_lat[:],
                self.det_lon[:],
                self.det_conf[:],
                self.true_det[:],
                self.contact_origin[:],
                self.fusion_changed[:],
            ) = saved

    def _publish_tracks(self, mem_vis, mem_lat, mem_lon):
        """Coast the memoryless contacts, then let fusion refresh a track.

        ``det_*`` must already hold the memoryless contacts. Neighbor
        confidence is computed on those contacts, before fusion, so a
        cluster mean cannot manufacture agreement. With coast enabled, an
        untracked slot keeps its memoryless contact: fusion may not create
        a new pointing the local coast would not have shown.
        """
        self._assign_neighbor_confidence()
        if self.use_coast and int(self.cfg.max_coast_age) > 0:
            self._coast_tracks()
        adopted = np.zeros_like(self.det_vis)
        if self.use_fusion:
            adopted = self._adopt_consistent_fusion(mem_vis, mem_lat, mem_lon)
        self.fusion_changed = adopted

    def _fused_contacts(self, vis, lat, lon):
        """Cluster ``vis/lat/lon`` without touching the published coast state."""
        saved = (
            self.det_vis.copy(),
            self.det_lat.copy(),
            self.det_lon.copy(),
            self.det_conf.copy(),
            self.contact_origin.copy(),
        )
        self.det_vis[:] = vis
        self.det_lat[:] = lat
        self.det_lon[:] = lon
        self._fuse_component_tracks()
        out = (self.det_vis.copy(), self.det_lat.copy(), self.det_lon.copy())
        (
            self.det_vis[:],
            self.det_lat[:],
            self.det_lon[:],
            self.det_conf[:],
            self.contact_origin[:],
        ) = saved
        return out

    def _adopt_consistent_fusion(self, mem_vis, mem_lat, mem_lon):
        """Write a fused contact only when it does not fight the coast.

        An existing track accepts the cluster mean inside the coast gate and
        refreshes age to 0. With coast on and no track, the memoryless
        contact stays, matching coast-only. Fusion-only (coast off) still
        adopts the cluster.
        """
        fused_vis, fused_lat, fused_lon = self._fused_contacts(mem_vis, mem_lat, mem_lon)
        changed = self._contacts_differ(mem_vis, mem_lat, mem_lon, fused_vis, fused_lat, fused_lon)
        adopted = np.zeros_like(changed)
        gate = self._consistency_gate_deg()
        for s in range(self.num_sats):
            for t in range(self.num_targets):
                if not changed[s, t]:
                    continue
                if self.track_on[s, t]:
                    if ang_dist_deg(
                        fused_lat[s, t], fused_lon[s, t],
                        self.track_lat[s, t], self.track_lon[s, t],
                    ) >= gate:
                        continue
                    self.track_lat[s, t] = fused_lat[s, t]
                    self.track_lon[s, t] = fused_lon[s, t]
                    self.track_age[s, t] = 0
                elif self.use_coast:
                    continue
                self.det_lat[s, t] = fused_lat[s, t]
                self.det_lon[s, t] = fused_lon[s, t]
                self.det_vis[s, t] = True
                self.contact_origin[s, t] = 1
                adopted[s, t] = True
        return adopted

    def _contacts_differ(self, vis0, lat0, lon0, vis1, lat1, lon1) -> np.ndarray:
        changed = vis0 != vis1
        both = vis0 & vis1
        dlat = lat1 - lat0
        dlon = ((lon1 - lon0 + 180.0) % 360.0) - 180.0
        dist = np.sqrt(dlat * dlat + dlon * dlon)
        return changed | (both & (dist > 1e-3))

    def _assign_neighbor_confidence(self):
        """Agreement confidence from direct ISL neighbors. Observable only."""
        n, nt = self.num_sats, self.num_targets
        self.det_conf[:] = 0.0
        if not self.use_neighbors:
            return
        for s in range(n):
            for t in range(nt):
                if not self.det_vis[s, t]:
                    continue
                conf = 0.0
                for nb in range(n):
                    if not self.graph[s, nb] or not self.det_vis[nb, t]:
                        continue
                    if ang_dist_deg(
                        self.det_lat[s, t], self.det_lon[s, t],
                        self.det_lat[nb, t], self.det_lon[nb, t],
                    ) < self.cfg.cluster_deg:
                        conf += float(self.cfg.neighbor_conf_per_agree)
                self.det_conf[s, t] = np.clip(conf, 0.0, 1.0)

    def ceiling_snapshot(self) -> Dict[str, float]:
        """Pooled detection ceilings for the episode so far."""
        def _rate(num, den):
            return float(num) / float(den) if den else float("nan")

        agents = []
        for s in range(self.num_sats):
            agents.append(_rate(self.diag_local_hit_agent[s], self.diag_local_fov_agent[s]))
        return {
            "vis_any": _rate(self.diag_vis_any, self.diag_tgt_frames),
            "local_true_det": _rate(self.diag_local_hit, self.diag_local_fov),
            "graph_true_det": _rate(self.diag_graph_hit, self.diag_graph_fov),
            "fusion_contact_change": _rate(self.diag_fusion_rewrites, self.diag_fusion_slots),
            "n_tgt_frames": float(self.diag_tgt_frames),
            "n_vis_any": float(self.diag_vis_any),
            "n_local_fov": float(self.diag_local_fov),
            "n_local_hit": float(self.diag_local_hit),
            "n_graph_fov": float(self.diag_graph_fov),
            "n_graph_hit": float(self.diag_graph_hit),
            "n_fusion_slots": float(self.diag_fusion_slots),
            "n_fusion_rewrites": float(self.diag_fusion_rewrites),
            "local_true_det_agents": agents,
            "local_fov_agents": [float(x) for x in self.diag_local_fov_agent],
            "local_hit_agents": [float(x) for x in self.diag_local_hit_agent],
        }

    def _fuse_component_tracks(self):
        """Largest agreeing cluster of *reported* contacts on slot t.

        Observable only: det_vis / det_lat / det_lon and direct ISL neighbors.
        Does not read true FOV or true-detection labels. A satellite adopts
        the cluster if it reported the slot or a neighbor message is in the
        cluster (fused neighbor message). It does not invent a contact merely
        because the target is geometrically in view.
        """
        nt = self.num_targets
        min_n = int(self.cfg.fusion_min_count)
        for comp in self.connected_components():
            if len(comp) < min_n:
                continue
            for t in range(nt):
                pts = []
                for s in comp:
                    if self.det_vis[s, t]:
                        pts.append((s, self.det_lat[s, t], self.det_lon[s, t]))
                if len(pts) < min_n:
                    continue
                best = []
                for i, (_, la, lo) in enumerate(pts):
                    cl = [
                        j for j, (_, la2, lo2) in enumerate(pts)
                        if ang_dist_deg(la, lo, la2, lo2) < self.cfg.cluster_deg
                    ]
                    if len(cl) > len(best):
                        best = cl
                if len(best) < min_n:
                    continue
                clat = float(np.mean([pts[i][1] for i in best]))
                clon = float(np.mean([pts[i][2] for i in best]))
                cluster_sats = {pts[i][0] for i in best}
                for s in comp:
                    heard = any(self.graph[s, j] and j in cluster_sats for j in cluster_sats)
                    if not (self.det_vis[s, t] or heard):
                        continue
                    self.det_lat[s, t] = clat
                    self.det_lon[s, t] = clon
                    self.det_vis[s, t] = True

    def _neighbor_track_match(self, s: int, t: int, gate: float):
        """Mean of neighbor contacts consistent with this sat's track, or None.

        Uses the ISL adjacency and reported neighbor slots only.
        """
        if not self.use_neighbors or not self.track_on[s, t]:
            return None
        lats, lons = [], []
        for nb in range(self.num_sats):
            if nb == s or not self.graph[s, nb] or not self.det_vis[nb, t]:
                continue
            if ang_dist_deg(
                self.det_lat[nb, t], self.det_lon[nb, t],
                self.track_lat[s, t], self.track_lon[s, t],
            ) < gate:
                lats.append(self.det_lat[nb, t])
                lons.append(self.det_lon[nb, t])
        if not lats:
            return None
        return float(np.mean(lats)), float(np.mean(lons))

    def _contact_is_high(self, s: int, t: int, gate: float) -> bool:
        """Observable 'high confidence'. Never reads true FOV or true_det.

        neighbor: at least one agreeing ISL contact (det_conf).
        local: the agent's own report. A new track opens only when this
        contact agrees with the previous local report, so a one-frame ghost
        does not lock. An existing track treats the report as a candidate
        and lets the consistency gate accept it or coast.
        """
        if not self.det_vis[s, t]:
            return False
        # Neighbor agreement is extra evidence. It does not replace the
        # local two-frame rule, or a missing neighbor would erase coast.
        if (
            self.coast_source == "neighbor"
            and float(self.det_conf[s, t]) >= float(self.cfg.coast_conf_min)
        ):
            return True
        if self.coast_source in ("neighbor", "local"):
            if self.track_on[s, t]:
                return True
            if self.prev_det_on[s, t]:
                return (
                    ang_dist_deg(
                        self.det_lat[s, t], self.det_lon[s, t],
                        self.prev_det_lat[s, t], self.prev_det_lon[s, t],
                    )
                    < gate
                )
        return False

    def _consistency_gate_deg(self) -> float:
        """Observable association ball. Does not use truth.

        ``coast_consistency_mult`` × sensor noise is the sensor ball.
        ``persist_deg`` is a configured lower bound so one step of target
        motion still matches the last confirmed pointing; FOV-scale ghosts
        fail either term.
        """
        return coast_gate_deg(self.cfg)

    def _coast_tracks(self):
        """Observable coast. Fully non-privileged.

        Decision inputs are the reported contact and this satellite's own
        track state (last confirmed pointing, track_age, last confidence).
        Graph mode uses the same local two-frame rule as coast mode, and also
        treats neighbor agreement as high confidence. A neighbor contact that
        matches the track refreshes it even if the local slot is a ghost.
        Coast mode uses only the local contact stream.
        Does not read true FOV or true-detection labels.

        Update:
          - high-confidence contact consistent with the last confirmed
            pointing (or a high-confidence contact that opens a track)
            → track_age = 0 and refresh last_confirmed_pointing
          - else if track_age < max_coast_age → increment age and keep the
            last confirmed pointing (coast)
          - else → drop the track
        """
        n, nt = self.num_sats, self.num_targets
        gate = self._consistency_gate_deg()
        max_age = int(self.cfg.max_coast_age)
        for s in range(n):
            for t in range(nt):
                reported = bool(self.det_vis[s, t])
                high = self._contact_is_high(s, t, gate)
                if self.track_on[s, t] and reported:
                    offset = ang_dist_deg(
                        self.det_lat[s, t], self.det_lon[s, t],
                        self.track_lat[s, t], self.track_lon[s, t],
                    )
                    consistent = offset < gate
                else:
                    # No prior pointing: a high-confidence contact may open the track.
                    consistent = not self.track_on[s, t]
                if high and consistent:
                    self.track_lat[s, t] = self.det_lat[s, t]
                    self.track_lon[s, t] = self.det_lon[s, t]
                    self.track_conf[s, t] = float(self.det_conf[s, t])
                    self.track_age[s, t] = 0
                    self.track_on[s, t] = True
                    continue
                # Neighbor message that lands on the last confirmed pointing.
                # Observable (graph edge + reported contact). A local ghost
                # does not block the refresh. No link → this branch never fires.
                neighbor_pt = self._neighbor_track_match(s, t, gate)
                if neighbor_pt is not None:
                    self.track_lat[s, t] = neighbor_pt[0]
                    self.track_lon[s, t] = neighbor_pt[1]
                    self.track_conf[s, t] = max(float(self.track_conf[s, t]), float(self.cfg.coast_conf_min))
                    self.track_age[s, t] = 0
                    self.track_on[s, t] = True
                    self.det_lat[s, t] = neighbor_pt[0]
                    self.det_lon[s, t] = neighbor_pt[1]
                    self.det_vis[s, t] = True
                    self.det_conf[s, t] = max(float(self.det_conf[s, t]), float(self.cfg.coast_conf_min))
                    self.contact_origin[s, t] = 3
                    continue
                if self.track_on[s, t] and self.track_age[s, t] < max_age:
                    self.track_age[s, t] += 1
                    self.det_lat[s, t] = self.track_lat[s, t]
                    self.det_lon[s, t] = self.track_lon[s, t]
                    self.det_vis[s, t] = True
                    self.det_conf[s, t] = float(self.track_conf[s, t])
                    self.contact_origin[s, t] = 2
                else:
                    self.track_on[s, t] = False
                    self.track_age[s, t] = 0

    def _label_true_contacts(self):
        """Evaluator-only label: does the reported pointing lie on the true target?

        Runs after fusion and coast. Not an input to either. The graph
        true-detection ceiling is the rate of this label under obs_mode='graph',
        not a quantity the coast rule is allowed to read.
        """
        n, nt = self.num_sats, self.num_targets
        hit = self._hit_gate_deg()
        self.true_det[:] = False
        for s in range(n):
            for t in range(nt):
                if not self.det_vis[s, t]:
                    continue
                self.true_det[s, t] = (
                    ang_dist_deg(
                        self.det_lat[s, t], self.det_lon[s, t],
                        self.tgt_lat[t], self.tgt_lon[t],
                    )
                    < hit
                )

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
            if 1 <= tip <= nt and self.power[s] > self.cfg.power_tip_min:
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
        lim = float(self.cfg.target_lat_limit_deg)
        self.tgt_lat = np.clip(self.tgt_lat + self.tgt_vlat, -lim, lim)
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
                    local_r[f"sat_{h}"] += self.cfg.reward_sustain
                else:
                    local_r[f"sat_{h}"] += self.cfg.reward_bad_tip
                    nxt[t] = -1
            else:
                local_r[f"sat_{h}"] += self.cfg.reward_lost_fov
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
            local_r[f"sat_{best}"] += self.cfg.reward_acquire

        for s in range(n):
            for t in range(nt):
                if self.active_tips[s, t] and not self.true_det[s, t]:
                    local_r[f"sat_{s}"] += self.cfg.reward_clutter

        self.current_custody = nxt
        num_held = int(np.sum(nxt != -1))
        prev_held = int(np.sum(prev != -1))
        team = self.cfg.reward_per_held * num_held
        if num_held == nt:
            team += self.cfg.reward_all_held
        if num_held > prev_held:
            team += self.cfg.reward_gain * (num_held - prev_held)
        team += self.cfg.reward_maneuver * float(np.sum(maneuvers > 0))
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
        use_graph = self.use_neighbors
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


def _obs_flags(obs_mode: str):
    """Return (coast_source, use_fusion, use_coast, use_neighbors)."""
    table = {
        # no memory
        "local": ("none", False, False, False),
        # fusion + observable coast + neighbor messages
        "graph": ("neighbor", True, True, True),
        "privileged": ("neighbor", True, True, True),
        # ablation: fusion, no coast (max_coast_age = 0)
        "fusion": ("none", True, False, True),
        # ablation: local observable coast, no fusion, no neighbor messages
        "coast": ("local", False, True, False),
    }
    if obs_mode not in table:
        raise ValueError(f"unknown obs_mode {obs_mode}; choose from {list(table)}")
    return table[obs_mode]


# Heuristic name or PPO alias → (obs_mode, action_mode).
# PPO aliases are flat-tip envs for a later training run; they are not heuristics.
METHOD_ENV = {
    "greedy": ("local", "flat"),
    "ippo": ("local", "flat"),
    "shared_ppo": ("local", "flat"),
    "flat": ("local", "flat"),
    "random": ("local", "flat"),
    "auction": ("graph", "flat"),
    "hier_heuristic": ("graph", "hier"),
    "hier_comm": ("graph", "hier"),
    "hier": ("graph", "hier"),
    "hierarchical": ("graph", "hier"),
    "privileged": ("privileged", "flat"),
    "oracle": ("privileged", "flat"),
    "centralized_ppo": ("privileged", "flat"),
    "centralized": ("privileged", "flat"),
    "fusion_only": ("fusion", "hier"),
    "ppo_fusion": ("fusion", "flat"),
    "coast_only": ("coast", "flat"),
    "local_greedy_with_coast": ("coast", "flat"),
    "ppo_coast": ("coast", "flat"),
    "ppo_local_coast": ("coast", "flat"),
}


def make_env_for_method(method: str, config: Optional[EnvConfig] = None) -> RealisticCustodyEnv:
    cfg = config or HARD
    key = method.lower()
    if key not in METHOD_ENV:
        raise ValueError(f"unknown method {method}; choose from {sorted(METHOD_ENV)}")
    obs_mode, action_mode = METHOD_ENV[key]
    return RealisticCustodyEnv(cfg, obs_mode=obs_mode, action_mode=action_mode)




