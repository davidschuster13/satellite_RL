"""Heuristic evaluation. RL names are rejected here (evaluate_algo is Phase 4)."""

from __future__ import annotations

import argparse
from typing import Callable, Dict, List, Optional

import numpy as np

from .config import PRESETS
from .env import EOSARTipEnv, make_env_for_method
from .policies import HEURISTICS, RL_METHODS, policy_fn


METRIC_KEYS = [
    "collect_success_rate",
    "successes_per_episode",
    "opportunity_success",
    "eo_success_rate",
    "eo_attempts",
    "sar_usage_rate",
    "sar_attempts",
    "tip_rate",
    "tip_success_rate",
    "confirmed_coverage",
    "mean_return",
    "cloud_mean",
    "quality_per_episode",
]


def rollout_episode(env: EOSARTipEnv, act_fn: Callable, seed: int) -> Dict[str, float]:
    """act_fn(env, obs) -> action dict."""
    obs, _ = env.reset(seed=seed)
    for _ in range(env.max_steps):
        actions = act_fn(env, obs)
        obs, _, term, trunc, _ = env.step(actions)
        if term.get("__all__") or trunc.get("__all__"):
            break
    return env.episode_metrics()


def evaluate_method(
    method: str,
    preset: str = "mixed",
    seeds: Optional[List[int]] = None,
    max_steps: Optional[int] = None,
    config=None,
) -> Dict[str, float]:
    method = method.lower()
    if method in RL_METHODS:
        raise ValueError(
            f"{method} is an RL method — use evaluate_algo() after training, "
            f"not evaluate_method()"
        )
    from dataclasses import replace

    seeds = list(seeds or [11, 22, 33, 44, 55])
    if config is not None:
        cfg = config
        preset_name = preset
    else:
        if preset not in PRESETS:
            raise ValueError(f"unknown preset {preset}")
        cfg = PRESETS[preset]
        preset_name = preset
    if max_steps is not None:
        cfg = replace(cfg, max_steps=int(max_steps))
    env = make_env_for_method(method, cfg)
    raw = policy_fn(method)

    def act_fn(env, obs):
        return raw(env)

    rows = [rollout_episode(env, act_fn, seed=s) for s in seeds]
    out = {k: float(np.mean([r[k] for r in rows])) for k in METRIC_KEYS}
    out["confirmed_coverage_std"] = float(np.std([r["confirmed_coverage"] for r in rows]))
    out["successes_per_episode_std"] = float(np.std([r["successes_per_episode"] for r in rows]))
    out["n"] = float(len(rows))
    out["source"] = "heuristic"
    out["method"] = method
    out["preset"] = preset_name
    return out


def evaluate_algo(algo, method: str, config, seeds: List[int], explore: bool = False) -> Dict[str, float]:
    """Frozen RLlib policy. Never aliases a heuristic."""

    env = make_env_for_method(method, config)

    def act_fn(e, o):
        return actions_from_algo(algo, o, explore=explore)

    rows = [rollout_episode(env, act_fn, seed=s) for s in seeds]
    out = {k: float(np.mean([r[k] for r in rows])) for k in METRIC_KEYS}
    out["successes_per_episode_std"] = float(np.std([r["successes_per_episode"] for r in rows]))
    out["confirmed_coverage_std"] = float(np.std([r["confirmed_coverage"] for r in rows]))
    out["n"] = float(len(rows))
    out["source"] = "rllib"
    out["method"] = method
    return out


def actions_from_algo(algo, obs: Dict[str, np.ndarray], explore: bool = False) -> Dict[str, int]:
    import torch

    actions = {}
    with torch.no_grad():
        for agent_id, o in obs.items():
            policy = algo.get_policy("shared_policy")
            t = torch.from_numpy(np.asarray(o, dtype=np.float32)).unsqueeze(0)
            device = next(policy.model.parameters()).device
            t = t.to(device)
            logits, _ = policy.model({"obs": t})
            dist = policy.dist_class(logits, policy.model)
            act = dist.sample() if explore else dist.deterministic_sample()
            actions[agent_id] = int(act.reshape(-1)[0].detach().cpu().item())
    return actions


def comparison_table(seeds: List[int], max_steps: Optional[int] = None) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for preset in ("clear", "mixed", "heavy"):
        out[preset] = {}
        print(f"\n=== {preset.upper()} ===", flush=True)
        for method in HEURISTICS:
            met = evaluate_method(method, preset, seeds, max_steps=max_steps)
            out[preset][method] = met
            print(
                f"  {method:24s}  cov={100*met['confirmed_coverage']:5.1f}%  "
                f"ok/ep={met['successes_per_episode']:5.1f}  "
                f"EO-ok={100*met['eo_success_rate']:5.1f}%  "
                f"SAR-use={100*met['sar_usage_rate']:4.1f}%  "
                f"tips={100*met['tip_rate']:4.1f}%  "
                f"source={met['source']}",
                flush=True,
            )
    return out


def main():
    p = argparse.ArgumentParser(description="Phase 2 heuristic table (not PPO)")
    p.add_argument("--seeds", type=int, nargs="*", default=[11, 22, 33, 44, 55])
    p.add_argument("--steps", type=int, default=300)
    args = p.parse_args()
    print("EO–SAR heuristics only. RL names are not evaluated.")
    comparison_table(list(args.seeds), max_steps=args.steps)


if __name__ == "__main__":
    main()
