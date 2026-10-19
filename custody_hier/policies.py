"""Heuristic baselines: noisy local greedy, graph auction, hierarchical controller."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .env import RealisticCustodyEnv
from .orbits import ang_dist_deg


def greedy_actions(env: RealisticCustodyEnv) -> Dict[str, int]:
    """Tip nearest occupied slot. Ghosts overwrite slots, so this chases clutter."""
    actions = {}
    for s, agent in enumerate(env.agents):
        best_t, best_d = -1, 1e9
        for t in range(env.num_targets):
            if not env.det_vis[s, t]:
                continue
            d = ang_dist_deg(env.lat[s], env.lon[s], env.det_lat[s, t], env.det_lon[s, t])
            if d < best_d:
                best_d, best_t = d, t
        actions[agent] = 0 if best_t < 0 else best_t + 1
    return actions


def _component_held(env: RealisticCustodyEnv, comp) -> dict:
    """Custody knowledge restricted to a connected component."""
    known = {}
    members = set(comp)
    for t in range(env.num_targets):
        h = env.current_custody[t]
        if h in members:
            known[t] = h
    return known


def auction_actions(env: RealisticCustodyEnv) -> Dict[str, int]:
    """Each sat tips a graph-confirmed / coasted track; greedy only to bootstrap."""
    n, nt = env.num_sats, env.num_targets
    held = {t for t in range(nt) if env.current_custody[t] != -1}
    actions = {}
    used_t = set()
    order = list(range(n))
    for s in order:
        confirmed = []
        for t in range(nt):
            if not env.det_vis[s, t]:
                continue
            conf = env.det_conf[s, t]
            tracked = bool(getattr(env, "track_on", np.zeros((n, nt)))[s, t])
            if conf >= float(env.cfg.coast_conf_min) or tracked:
                d = ang_dist_deg(env.lat[s], env.lon[s], env.det_lat[s, t], env.det_lon[s, t])
                # A coasted track outranks an untracked high-conf contact.
                # Among tracks, prefer an unheld target, then the nearest.
                # Confidence is not allowed to outrank distance: a fused
                # agreement must not pull the tip off the coasted slot.
                pri = (
                    0 if t not in held and t not in used_t else 1,
                    0 if tracked else 1,
                    d,
                )
                confirmed.append((pri, t))
        if confirmed:
            confirmed.sort()
            t = confirmed[0][1]
            actions[f"sat_{s}"] = t + 1
            used_t.add(t)
            continue
        best_t, best_d = -1, 1e9
        for t in range(nt):
            if not env.det_vis[s, t]:
                continue
            d = ang_dist_deg(env.lat[s], env.lon[s], env.det_lat[s, t], env.det_lon[s, t])
            if d < best_d:
                best_d, best_t = d, t
        actions[f"sat_{s}"] = 0 if best_t < 0 else best_t + 1
        if best_t >= 0:
            used_t.add(best_t)
    return actions


def hierarchical_actions(env: RealisticCustodyEnv) -> Dict[str, np.ndarray]:
    """Fusion+coast auction. A holder with a live track re-tips that target.

    The shared auction prefers an unheld target. With fusion, a second true
    track is often visible, and that preference makes the holder abandon a
    good coast. Re-tipping the held track restores persistent custody.
    """
    tips = auction_actions(env)
    for s, agent in enumerate(env.agents):
        for t in range(env.num_targets):
            if env.current_custody[t] == s and env.track_on[s, t] and env.det_vis[s, t]:
                tips[agent] = t + 1
                break
    actions = {}
    for s, agent in enumerate(env.agents):
        tip = tips[agent]
        man = 0
        t = tip - 1
        # Observable only: maneuver toward a coasted track whose pointing is
        # outside the FOV. Do not read true FOV, and do not chase an untracked ghost.
        if (
            t >= 0
            and env.track_on[s, t]
            and env.fuel[s] > env.cfg.fuel_dv_cost * env.cfg.hier_fuel_margin
        ):
            offset = ang_dist_deg(env.lat[s], env.lon[s], env.det_lat[s, t], env.det_lon[s, t])
            if offset > env.cfg.fov_deg:
                dlat = env.det_lat[s, t] - env.lat[s]
                if abs(dlat) > 2.0:
                    man = 3 if dlat > 0 else 4
                else:
                    man = 1
        actions[agent] = np.array([tip, man], dtype=np.int64)
    return actions


def policy_fn(method: str):
    """Heuristic controllers only. RL method names are *not* aliases."""
    m = method.lower()
    if m in ("greedy", "flat", "local_greedy_with_coast"):
        return greedy_actions
    if m in ("auction", "coast_only"):
        # coast_only: same tip rule, but the env has no fusion and no neighbor conf.
        # Slots qualify via the local track (track_on), then greedy bootstrap.
        return auction_actions
    if m in ("privileged", "oracle"):
        return _privileged_greedy
    if m in ("hier_heuristic", "hierarchical_heuristic", "fusion_only"):
        # fusion_only uses this controller on obs_mode='fusion' (coast off).
        return hierarchical_actions
    if m in ("random",):
        return random_actions
    raise ValueError(
        f"{method} is not a heuristic. Train/evaluate RL with custody_hier.train / evaluate_algo."
    )


def random_actions(env: RealisticCustodyEnv):
    n_tip = env.num_targets + 1
    out = {}
    for agent in env.agents:
        if env.action_mode == "hier":
            out[agent] = np.array([int(env.rng.randint(0, n_tip)), int(env.rng.randint(0, 5))], dtype=np.int64)
        else:
            out[agent] = int(env.rng.randint(0, n_tip))
    return out


def _privileged_greedy(env: RealisticCustodyEnv) -> Dict[str, int]:
    """Oracle-like: true FOV, exclusive nearest uncovered/sustain. Upper reference."""
    n, nt = env.num_sats, env.num_targets
    act = {s: 0 for s in range(n)}
    taken = set()
    # Sustain holders
    for t in range(nt):
        h = env.current_custody[t]
        if h >= 0 and env.true_visible[h, t]:
            act[h] = t + 1
            taken.add(h)
    # Assign remaining sats to uncovered visible targets
    held = {t for t in range(nt) if env.current_custody[t] != -1 and act.get(env.current_custody[t], 0) == t + 1}
    bids = []
    for s in range(n):
        if s in taken:
            continue
        for t in range(nt):
            if t in held:
                continue
            if not env.true_visible[s, t]:
                continue
            d = ang_dist_deg(env.lat[s], env.lon[s], env.tgt_lat[t], env.tgt_lon[t])
            bids.append((d, s, t))
    bids.sort()
    used_t, used_s = set(held), set(taken)
    for d, s, t in bids:
        if s in used_s or t in used_t:
            continue
        act[s] = t + 1
        used_s.add(s)
        used_t.add(t)
    return {f"sat_{s}": act[s] for s in range(n)}
