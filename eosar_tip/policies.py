"""Hand-coded EO–SAR controllers. Never used as stand-ins for PPO."""

from __future__ import annotations

from typing import Callable, Dict

import numpy as np

from .env import EOSARTipEnv, SENSOR_EO, SENSOR_SAR


def collect_action(site: int) -> int:
    return int(site) + 1


def tip_action(env: EOSARTipEnv, site: int) -> int:
    return int(env.num_sites) + int(site) + 1


def _cloud(env: EOSARTipEnv, s: int, t: int, privileged: bool) -> float:
    if privileged:
        return float(env.true_cloud[t])
    return float(env.est_cloud[s, t])


def _clear(env: EOSARTipEnv, s: int, t: int, privileged: bool) -> bool:
    return _cloud(env, s, t, privileged) < env.cfg.cloud_threshold


def _best_site(env: EOSARTipEnv, s: int, sites, taken) -> int:
    open_sites = [t for t in sites if t not in taken]
    if not open_sites:
        return -1
    fresh = [t for t in open_sites if env.collected_recent[t] <= 0]
    pool = fresh if fresh else open_sites
    return min(pool, key=lambda t: _cloud(env, s, t, env.obs_mode == "privileged"))


def random_actions(env: EOSARTipEnv) -> Dict[str, int]:
    n_act = 1 + 2 * env.num_sites
    return {a: int(env.rng.randint(0, n_act)) for a in env.agents}


def eo_greedy_actions(env: EOSARTipEnv) -> Dict[str, int]:
    """EO collects if access and predicted clear. SAR idles."""
    taken = set()
    actions = {}
    for s, agent in enumerate(env.agents):
        if env.sensor[s] != SENSOR_EO or env.energy[s] < env.cfg.collect_energy:
            actions[agent] = 0
            continue
        cands = [t for t in range(env.num_sites) if env.access[s, t] and _clear(env, s, t, False)]
        t = _best_site(env, s, cands, taken)
        if t < 0:
            actions[agent] = 0
        else:
            actions[agent] = collect_action(t)
            taken.add(t)
    return actions


def sar_greedy_actions(env: EOSARTipEnv) -> Dict[str, int]:
    """SAR collects whenever in access. EO idles."""
    taken = set()
    actions = {}
    for s, agent in enumerate(env.agents):
        if env.sensor[s] != SENSOR_SAR or env.energy[s] < env.cfg.collect_energy:
            actions[agent] = 0
            continue
        cands = [t for t in range(env.num_sites) if env.access[s, t]]
        t = _best_site(env, s, cands, taken)
        if t < 0:
            actions[agent] = 0
        else:
            actions[agent] = collect_action(t)
            taken.add(t)
    return actions


def phenomenology_actions(
    env: EOSARTipEnv, privileged: bool = False, allow_tips: bool = True
) -> Dict[str, int]:
    """If predicted clear → EO; if cloudy → SAR collect or tip; optional EO confirm."""
    taken = set()
    actions: Dict[str, int] = {a: 0 for a in env.agents}

    for s, agent in enumerate(env.agents):
        if env.sensor[s] != SENSOR_SAR or env.energy[s] < env.cfg.collect_energy:
            continue
        tipped = []
        if allow_tips:
            tipped = [
                t for t in range(env.num_sites)
                if env.access[s, t]
                and env.pending_tip_to[t] == SENSOR_SAR
                and env.pending_tip_ttl[t] > 0
            ]
        cloudy = [
            t for t in range(env.num_sites)
            if env.access[s, t] and not _clear(env, s, t, privileged)
        ]
        cands = tipped if tipped else cloudy
        t = _best_site(env, s, cands, taken)
        if t >= 0:
            actions[agent] = collect_action(t)
            taken.add(t)
            continue
        if not allow_tips:
            continue
        confirms = [
            t for t in range(env.num_sites)
            if env.access[s, t]
            and _clear(env, s, t, privileged)
            and env.sar_imaged[t]
            and env.pending_tip_to[t] != SENSOR_EO
        ]
        if confirms and env.energy[s] >= env.cfg.tip_energy:
            actions[agent] = tip_action(env, confirms[0])

    for s, agent in enumerate(env.agents):
        if env.sensor[s] != SENSOR_EO:
            continue
        if env.energy[s] < env.cfg.collect_energy:
            continue
        clear = [
            t for t in range(env.num_sites)
            if env.access[s, t] and _clear(env, s, t, privileged)
        ]
        t = _best_site(env, s, clear, taken)
        if t >= 0:
            actions[agent] = collect_action(t)
            taken.add(t)
            continue
        if not allow_tips:
            continue
        cloudy = [
            t for t in range(env.num_sites)
            if env.access[s, t]
            and not _clear(env, s, t, privileged)
            and env.pending_tip_ttl[t] <= 0
        ]
        if cloudy and env.energy[s] >= env.cfg.tip_energy:
            t = max(cloudy, key=lambda u: _cloud(env, s, u, privileged))
            actions[agent] = tip_action(env, t)
    return actions


def phenomenology_no_tip_actions(env: EOSARTipEnv) -> Dict[str, int]:
    """Same sensor rules as phenomenology, but never send a tip."""
    return phenomenology_actions(env, privileged=False, allow_tips=False)


def privileged_oracle_actions(env: EOSARTipEnv) -> Dict[str, int]:
    """True cloud + exclusive assignment. Upper reference, not deployable."""
    return phenomenology_actions(env, privileged=True)


HEURISTICS = (
    "random",
    "eo_greedy",
    "sar_greedy",
    "phenomenology_heuristic",
    "privileged_oracle",
)

RL_METHODS = ("shared_ppo",)


def policy_fn(method: str) -> Callable:
    method = method.lower()
    if method in RL_METHODS:
        raise ValueError(f"{method} is an RL method — use evaluate_algo() after training")
    if method == "random":
        return random_actions
    table = {
        "eo_greedy": eo_greedy_actions,
        "sar_greedy": sar_greedy_actions,
        "phenomenology_heuristic": phenomenology_actions,
        "phenomenology": phenomenology_actions,
        "phenomenology_no_tip": phenomenology_no_tip_actions,
        "privileged_oracle": privileged_oracle_actions,
        "privileged": privileged_oracle_actions,
        "oracle": privileged_oracle_actions,
    }
    if method not in table:
        raise ValueError(f"unknown heuristic {method}; expected {HEURISTICS}")
    return table[method]
