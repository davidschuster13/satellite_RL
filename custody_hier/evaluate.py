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


def _tip_index(act) -> int:
    return int(np.asarray(act).reshape(-1)[0])


def _fusion_tip_changes(env: RealisticCustodyEnv, act_fn: Callable, actions) -> int:
    """How many agents pick a different tip once fusion's rewrites are undone.

    Only slots that fusion rewrote and coast did not replace (origin == 1)
    revert to the memoryless contact. Coasted and neighbor-refreshed
    pointings stay. Confidence is recomputed on that contact set. The live
    contacts and the episode RNG are restored before returning.
    """
    saved = (
        env.det_vis.copy(),
        env.det_lat.copy(),
        env.det_lon.copy(),
        env.det_conf.copy(),
    )
    rng_state = env.rng.get_state()
    revert = env.contact_origin == 1
    env.det_vis[revert] = env.pre_fusion_vis[revert]
    env.det_lat[revert] = env.pre_fusion_lat[revert]
    env.det_lon[revert] = env.pre_fusion_lon[revert]
    try:
        env._assign_neighbor_confidence()
        actions_cf = act_fn(env, env._get_obs())
    finally:
        env.det_vis[:], env.det_lat[:], env.det_lon[:], env.det_conf[:] = saved
        env.rng.set_state(rng_state)
    changed = 0
    for agent in env.agents:
        if _tip_index(actions[agent]) != _tip_index(actions_cf[agent]):
            changed += 1
    return changed


def rollout_episode(env: RealisticCustodyEnv, act_fn: Callable, seed: int) -> Dict[str, float]:
    """act_fn(env, obs) -> action dict.

    Detection ceilings are accumulated on every sensor frame, including the
    initial frame. Tip diagnostics are taken when the action is issued, on
    the contacts the policy actually saw.
    """
    env.record_diagnostics = True
    obs, _ = env.reset(seed=seed)
    custody_steps = 0
    handoffs = 0
    comm = 0
    prev = env.current_custody.copy()
    held_hist = []
    fuel0 = float(env.fuel.sum())
    n_tips = 0
    n_tips_coast = 0
    n_tips_fused = 0
    n_tips_neighbor = 0
    tip_age_sum = 0.0
    n_decisions = 0
    n_fusion_tip_change = 0
    episode_return = 0.0
    for _ in range(env.max_steps):
        actions = act_fn(env, obs)
        actions = {a: _coerce_env_action(env, actions[a]) for a in env.agents}
        for agent, act in actions.items():
            s = int(agent.split("_")[1])
            tip = _tip_index(act)
            if not (1 <= tip <= env.num_targets and env.power[s] > float(env.cfg.power_tip_min)):
                continue
            t = tip - 1
            n_tips += 1
            origin = int(env.contact_origin[s, t])
            if origin == 2:
                n_tips_coast += 1
            elif origin == 1:
                n_tips_fused += 1
            elif origin == 3:
                n_tips_neighbor += 1
            tip_age_sum += float(env.track_age[s, t]) if env.track_on[s, t] else 0.0
        n_fusion_tip_change += _fusion_tip_changes(env, act_fn, actions)
        n_decisions += env.num_sats
        obs, rewards, term, trunc, info = env.step(actions)
        agent_rewards = [float(rewards[a]) for a in env.agents if a in rewards]
        if agent_rewards:
            episode_return += float(np.mean(agent_rewards))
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
    ceilings = env.ceiling_snapshot()

    def _rate(num, den):
        return float(num) / float(den) if den else float("nan")

    out = {
        "custody": custody,
        "episode_return": float(episode_return),
        "handoffs": float(handoffs),
        "fuel_used": fuel_used,
        "comm_volume": float(comm) / steps,
        "stress_success": float(np.mean(tail) >= 0.5),
        "mean_tail_custody": float(np.mean(tail)),
        "held_hist": held_hist,
        "frac_tips_coast": _rate(n_tips_coast, n_tips),
        "frac_tips_fused": _rate(n_tips_fused, n_tips),
        "frac_tips_neighbor": _rate(n_tips_neighbor, n_tips),
        "mean_tip_track_age": _rate(tip_age_sum, n_tips),
        "fusion_decision_change": _rate(n_fusion_tip_change, n_decisions),
        "n_tips": float(n_tips),
        "n_tips_coast": float(n_tips_coast),
        "n_tips_fused": float(n_tips_fused),
        "n_tips_neighbor": float(n_tips_neighbor),
        "tip_age_sum": float(tip_age_sum),
        "n_decisions": float(n_decisions),
        "n_fusion_tip_change": float(n_fusion_tip_change),
    }
    out.update(ceilings)
    return out


def _heuristic_act_fn(method: str) -> Callable:
    fn = policy_fn(method)

    def _inner(env, obs):
        return fn(env)

    return _inner


# Heuristic name → make_env_for_method key (same string when the env matches).
_HEURISTIC_ENV = {
    "greedy": "greedy",
    "random": "random",
    "auction": "auction",
    "hier_heuristic": "hier_heuristic",
    "privileged": "privileged",
    "oracle": "privileged",
    "fusion_only": "fusion_only",
    "coast_only": "coast_only",
    "local_greedy_with_coast": "local_greedy_with_coast",
}

# HARD ablation order. Heuristics only.
CONTROLLER_METHODS = (
    "hier_heuristic",
    "fusion_only",
    "coast_only",
    "local_greedy_with_coast",
    "greedy",
    "privileged",
)


def controller_comparison(config, seeds: List[int]) -> Dict[str, Dict[str, float]]:
    """HARD-style table: hier, fusion-only, coast-only, greedy+coast, greedy, privileged."""
    out = {}
    for method in CONTROLLER_METHODS:
        out[method] = evaluate_method(method, config, list(seeds))
    return out


def format_controller_table(rows: Dict[str, Dict[str, float]]) -> str:
    header = f"{'method':<24} {'custody':>10} {'±':>8} {'tail':>8} {'handoffs':>10} {'fuel':>8}"
    lines = [header, "-" * len(header)]
    for method in CONTROLLER_METHODS:
        r = rows[method]
        lines.append(
            f"{method:<24} {100*r['custody']:9.1f}% {100*r['custody_std']:7.1f}% "
            f"{100*r['mean_tail_custody']:7.1f}% {r['handoffs']:10.1f} {r['fuel_used']:8.2f}"
        )
    return "\n".join(lines)


# Pooled rate, numerator count, denominator count.
_DIAG_RATES = (
    ("vis_any", "n_vis_any", "n_tgt_frames"),
    ("local_true_det", "n_local_hit", "n_local_fov"),
    ("graph_true_det", "n_graph_hit", "n_graph_fov"),
    ("frac_tips_coast", "n_tips_coast", "n_tips"),
    ("frac_tips_fused", "n_tips_fused", "n_tips"),
    ("frac_tips_neighbor", "n_tips_neighbor", "n_tips"),
    ("mean_tip_track_age", "tip_age_sum", "n_tips"),
    ("fusion_decision_change", "n_fusion_tip_change", "n_decisions"),
    ("fusion_contact_change", "n_fusion_rewrites", "n_fusion_slots"),
)


def _aggregate_diagnostics(rows: List[Dict]) -> Dict[str, float]:
    """Pool episode counts. Episode-rate std is across seeds."""
    out: Dict[str, float] = {}
    for rate, num, den in _DIAG_RATES:
        nsum = float(sum(r[num] for r in rows))
        dsum = float(sum(r[den] for r in rows))
        out[rate] = nsum / dsum if dsum else float("nan")
        out[num] = nsum
        out[den] = dsum
        vals = [r[rate] for r in rows if r[rate] == r[rate]]
        out[f"{rate}_std"] = float(np.std(vals)) if vals else float("nan")
    hit = np.sum([np.asarray(r["local_hit_agents"], dtype=float) for r in rows], axis=0)
    fov = np.sum([np.asarray(r["local_fov_agents"], dtype=float) for r in rows], axis=0)
    agents = [float(h / f) if f else float("nan") for h, f in zip(hit, fov)]
    out["local_true_det_agents"] = agents
    return out


def _fmt_pct(x, std=None) -> str:
    if x != x:
        return "n/a"
    if std is None or std != std:
        return f"{100.0 * x:.1f}%"
    return f"{100.0 * x:.1f}±{100.0 * std:.1f}"


def format_ceiling_summary(rows: Dict[str, Dict], methods=None) -> str:
    """Paper summary of detection ceilings and tip/fusion logs."""
    methods = list(methods or rows.keys())
    lines = [
        "Detection ceilings and tip diagnostics",
        "  vis_any        target-frames seen by at least one satellite (true FOV)",
        "  local | FOV    memoryless true-detection rate, per agent, given that agent's true FOV",
        "  graph | FOV    true-detection rate after non-privileged fusion + coast, given true FOV",
        "  tip coast      issued tips whose contact is a coasted track (age incremented)",
        "  tip fused      issued tips whose contact was rewritten by fusion this frame",
        "  tip neighbor   issued tips refreshed by a neighbor contact on the track",
        "  tip age        mean track age of the tipped slot (0 when the slot has no track)",
        "  fusion tip     agent-steps whose tip index changes when fusion's rewrites are reverted",
        "  fusion slot    reported slots whose pointing fusion actually rewrote",
    ]
    header = (
        f"{'method':<24} {'vis_any':>12} {'local|FOV':>12} {'graph|FOV':>12} "
        f"{'tip coast':>10} {'tip fused':>10} {'tip nbr':>10} {'tip age':>8} "
        f"{'fusion tip':>12} {'fusion slot':>12}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for method in methods:
        r = rows[method]
        age = r["mean_tip_track_age"]
        age_s = "n/a" if age != age else f"{age:.2f}"
        lines.append(
            f"{method:<24} "
            f"{_fmt_pct(r['vis_any'], r.get('vis_any_std')):>12} "
            f"{_fmt_pct(r['local_true_det'], r.get('local_true_det_std')):>12} "
            f"{_fmt_pct(r['graph_true_det'], r.get('graph_true_det_std')):>12} "
            f"{_fmt_pct(r['frac_tips_coast']):>10} "
            f"{_fmt_pct(r['frac_tips_fused']):>10} "
            f"{_fmt_pct(r['frac_tips_neighbor']):>10} "
            f"{age_s:>8} "
            f"{_fmt_pct(r['fusion_decision_change']):>12} "
            f"{_fmt_pct(r['fusion_contact_change']):>12}"
        )
        agents = r.get("local_true_det_agents") or []
        if agents:
            bits = "  ".join(_fmt_pct(a) for a in agents)
            lines.append(f"{'':<24} local | FOV by agent: {bits}")
    return "\n".join(lines)


def controller_csv_text(rows: Dict[str, Dict], methods=None) -> str:
    methods = list(methods or CONTROLLER_METHODS)
    header = (
        "method,custody,custody_std,mean_tail_custody,handoffs,fuel_used,comm_volume,n,"
        "vis_any,vis_any_std,local_true_det,local_true_det_std,graph_true_det,graph_true_det_std,"
        "frac_tips_coast,frac_tips_fused,frac_tips_neighbor,mean_tip_track_age,"
        "fusion_decision_change,fusion_contact_change,local_true_det_agents"
    )
    lines = [header]
    for method in methods:
        r = rows[method]
        agents = r.get("local_true_det_agents") or []
        agent_s = ";".join(f"{a:.6f}" for a in agents)
        lines.append(
            f"{method},{r['custody']:.6f},{r['custody_std']:.6f},"
            f"{r['mean_tail_custody']:.6f},{r['handoffs']:.4f},"
            f"{r['fuel_used']:.4f},{r['comm_volume']:.4f},{int(r['n'])},"
            f"{r['vis_any']:.6f},{r['vis_any_std']:.6f},"
            f"{r['local_true_det']:.6f},{r['local_true_det_std']:.6f},"
            f"{r['graph_true_det']:.6f},{r['graph_true_det_std']:.6f},"
            f"{r['frac_tips_coast']:.6f},{r['frac_tips_fused']:.6f},{r['frac_tips_neighbor']:.6f},"
            f"{r['mean_tip_track_age']:.6f},{r['fusion_decision_change']:.6f},"
            f"{r['fusion_contact_change']:.6f},{agent_s}"
        )
    return "\n".join(lines) + "\n"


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
            f"or pass a heuristic name: {', '.join(_HEURISTIC_ENV)}"
        )
    env = make_env_for_method(env_key, config)
    fn = act_fn or _heuristic_act_fn(method)
    rows = [rollout_episode(env, fn, seed=s) for s in seeds]
    keys = ["custody", "episode_return", "handoffs", "fuel_used", "comm_volume", "stress_success", "mean_tail_custody"]
    out = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    out["custody_std"] = float(np.std([r["custody"] for r in rows]))
    out["n"] = float(len(rows))
    out["source"] = "heuristic"
    out.update(_aggregate_diagnostics(rows))
    return out


def main():
    import argparse
    from pathlib import Path

    from dataclasses import replace

    from .config import PRESETS, format_experiment_config, with_sats

    p = argparse.ArgumentParser(description="HARD controller ablation table")
    p.add_argument("--preset", default="hard")
    p.add_argument("--num-sats", type=int, default=4)
    p.add_argument("--seeds", type=int, nargs="*", default=[11, 22, 33, 44, 55])
    p.add_argument("--max-steps", type=int, default=240)
    p.add_argument("--out", default="custody_hier_results/controller_comparison.csv")
    args = p.parse_args()
    cfg = with_sats(replace(PRESETS[args.preset], max_steps=args.max_steps), args.num_sats)
    rows = controller_comparison(cfg, args.seeds)
    print(format_controller_table(rows))
    print()
    print(format_ceiling_summary(rows))
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(controller_csv_text(rows))
    print(f"wrote {path}")
    config_text = format_experiment_config(
        cfg, preset=args.preset, method="hier_comm", eval_seeds=args.seeds,
    )
    print()
    print(config_text)
    config_path = path.parent / f"experiment_config_{args.preset}.txt"
    config_path.write_text(config_text)
    print(f"wrote {config_path}")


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
    keys = ["custody", "episode_return", "handoffs", "fuel_used", "comm_volume", "stress_success", "mean_tail_custody"]
    out = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    out["custody_std"] = float(np.std([r["custody"] for r in rows]))
    out["n"] = float(len(rows))
    out["source"] = "rllib"
    out.update(_aggregate_diagnostics(rows))
    return out


if __name__ == "__main__":
    main()
