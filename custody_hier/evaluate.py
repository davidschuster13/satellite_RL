"""Rollout metrics for the hierarchical custody paper."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

import numpy as np
import torch

from .env import RealisticCustodyEnv, make_env_for_method
from .policies import policy_fn


def _coerce_env_action(env: RealisticCustodyEnv, act):
    arr = np.asarray(act).reshape(-1)
    if env.action_mode == "hier":
        tip = int(arr[0])
        man = int(arr[1]) if arr.size > 1 else 0
        return np.array([tip, man], dtype=np.int64)
    return int(arr[0])


def rollout_episode(env: RealisticCustodyEnv, act_fn: Callable, seed: int) -> Dict[str, float]:
    """act_fn(env, obs) -> action dict."""
    obs, _ = env.reset(seed=seed)
    custody_steps = 0
    handoffs = 0
    comm = 0
    prev = env.current_custody.copy()
    held_hist = []
    fuel0 = float(env.fuel.sum())
    for _ in range(env.max_steps):
        actions = act_fn(env, obs)
        actions = {a: _coerce_env_action(env, actions[a]) for a in env.agents}
        obs, _, term, trunc, info = env.step(actions)
        held = int(np.sum(env.current_custody != -1))
        custody_steps += held
        held_hist.append(held / env.num_targets)
        comm += env.comm_volume
        for t in range(env.num_targets):
            if prev[t] != -1 and env.current_custody[t] != -1 and prev[t] != env.current_custody[t]:
                handoffs += 1
        prev = env.current_custody.copy()
        if term.get("__all__") or trunc.get("__all__"):
            break
    steps = max(1, env.step_count)
    custody = custody_steps / (steps * env.num_targets)
    fuel_used = max(0.0, fuel0 - float(env.fuel.sum()))
    tail = held_hist[int(0.75 * len(held_hist)) :] or held_hist
    return {
        "custody": custody,
        "handoffs": float(handoffs),
        "fuel_used": fuel_used,
        "comm_volume": float(comm) / steps,
        "stress_success": float(np.mean(tail) >= 0.5),
        "mean_tail_custody": float(np.mean(tail)),
        "held_hist": held_hist,
    }


def _heuristic_act_fn(method: str) -> Callable:
    fn = policy_fn(method)

    def _inner(env, obs):
        return fn(env)

    return _inner


_HEURISTIC_ENV = {
    "greedy": "greedy",
    "random": "greedy",
    "auction": "auction",
    "hier_heuristic": "hier_comm",
    "privileged": "centralized_ppo",
    "oracle": "centralized_ppo",
}


def evaluate_method(
    method: str,
    config,
    seeds: List[int],
    act_fn: Optional[Callable] = None,
) -> Dict[str, float]:
    env_key = _HEURISTIC_ENV.get(method)
    if env_key is None:
        raise ValueError(
            f"{method} is an RL method — use evaluate_algo() after training, "
            "or pass a heuristic name: greedy, auction, hier_heuristic, privileged, random"
        )
    env = make_env_for_method(env_key, config)
    fn = act_fn or _heuristic_act_fn("random" if method == "random" else (
        "hier_heuristic" if method == "hier_heuristic" else (
            "privileged" if method in ("privileged", "oracle") else method
        )
    ))
    rows = [rollout_episode(env, fn, seed=s) for s in seeds]
    keys = ["custody", "handoffs", "fuel_used", "comm_volume", "stress_success", "mean_tail_custody"]
    out = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    out["custody_std"] = float(np.std([r["custody"] for r in rows]))
    out["n"] = float(len(rows))
    out["source"] = "heuristic"
    return out


def policy_id_for(method: str, agent_id: str) -> str:
    if method == "ippo":
        return f"p_{int(str(agent_id).split('_')[1])}"
    return "shared_policy"


def actions_from_algo(algo, obs: Dict[str, np.ndarray], method: str, explore: bool = False) -> Dict:
    actions = {}
    with torch.no_grad():
        for agent_id, o in obs.items():
            policy = algo.get_policy(policy_id_for(method, agent_id))
            t = torch.from_numpy(np.asarray(o, dtype=np.float32)).unsqueeze(0)
            device = next(policy.model.parameters()).device
            t = t.to(device)
            logits, _ = policy.model({"obs": t})
            dist = policy.dist_class(logits, policy.model)
            act = dist.sample() if explore else dist.deterministic_sample()
            actions[agent_id] = act.squeeze(0).detach().cpu().numpy()
    return actions


def evaluate_algo(algo, method: str, config, seeds: List[int], explore: bool = False) -> Dict[str, float]:
    env = make_env_for_method(method, config)

    def act_fn(e, o):
        return actions_from_algo(algo, o, method, explore=explore)

    rows = [rollout_episode(env, act_fn, seed=s) for s in seeds]
    keys = ["custody", "handoffs", "fuel_used", "comm_volume", "stress_success", "mean_tail_custody"]
    out = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    out["custody_std"] = float(np.std([r["custody"] for r in rows]))
    out["n"] = float(len(rows))
    out["source"] = "rllib"
    return out
