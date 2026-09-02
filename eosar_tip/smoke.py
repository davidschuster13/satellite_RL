"""Phase 1 smoke: random rollout + forced-collect physics check."""

from __future__ import annotations

import argparse

import numpy as np

from .env import EOSARTipEnv, make_env


def _random_actions(env: EOSARTipEnv, rng: np.random.RandomState) -> dict:
    n_act = env.action_spaces[env.agents[0]].n
    return {a: int(rng.randint(0, n_act)) for a in env.agents}


def _always_collect_if_access(env: EOSARTipEnv) -> dict:
    """Each sat collects its nearest accessible site, else idle. No tips."""
    actions = {}
    for s, agent in enumerate(env.agents):
        sites = np.where(env.access[s])[0]
        actions[agent] = 0 if len(sites) == 0 else int(sites[0]) + 1
    return actions


def _rollout(env: EOSARTipEnv, seed: int, policy: str) -> dict:
    rng = np.random.RandomState(seed)
    obs, _ = env.reset(seed=seed)
    for _ in range(env.max_steps):
        if policy == "random":
            act = _random_actions(env, rng)
        else:
            act = _always_collect_if_access(env)
        obs, _, term, trunc, _ = env.step(act)
        if term.get("__all__") or trunc.get("__all__"):
            break
    met = env.episode_metrics()
    mean, cmin, cmax = env.clouds.stats()
    met["cloud_grid_mean"] = mean
    met["cloud_grid_min"] = cmin
    met["cloud_grid_max"] = cmax
    met["access_frac"] = float(env.access.mean())
    return met


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--seed", type=int, default=11)
    args = p.parse_args()

    print("=== Phase 1 smoke: EO–SAR tip-and-cue ===")
    print(f"sats: 3 EO + 2 SAR | AOIs: 3 | steps={args.steps} | seed={args.seed}")
    print()

    print("-- Cloud field stats (idle geometry, 80 steps) --")
    for name in ("clear", "mixed", "heavy"):
        env = make_env(name, max_steps=80, seed=args.seed)
        env.reset(seed=args.seed)
        opac = []
        for _ in range(80):
            env.step({a: 0 for a in env.agents})
            opac.append(float(env.true_cloud.mean()))
        gmean, gmin, gmax = env.clouds.stats()
        print(
            f"  {name:6s}  AOI opacity mean={np.mean(opac):.3f}  "
            f"grid mean/min/max={gmean:.3f}/{gmin:.3f}/{gmax:.3f}  "
            f"thresh={env.cfg.cloud_threshold:.2f}"
        )

    print()
    print("-- Random policy (collect rate is not a paper result) --")
    for name in ("clear", "mixed", "heavy"):
        env = make_env(name, max_steps=args.steps, seed=args.seed)
        met = _rollout(env, args.seed, "random")
        print(
            f"  {name:6s}  success={100*met['collect_success_rate']:5.1f}%  "
            f"EO {met['eo_success']}/{met['eo_attempts']} ok  "
            f"EO cloud-fail={met['eo_fail_cloud']}  "
            f"SAR {met['sar_success']}/{met['sar_attempts']} ok  "
            f"tips={env.ep_stats['tips']}  "
            f"cloud={met['cloud_mean']:.2f}"
        )

    print()
    print("-- Forced collect-if-access (physics check) --")
    ok = True
    for name in ("clear", "mixed", "heavy"):
        env = make_env(name, max_steps=args.steps, seed=args.seed)
        met = _rollout(env, args.seed, "collect")
        eo_att = max(1, met["eo_attempts"])
        sar_att = max(1, met["sar_attempts"])
        eo_cloud_fail_frac = met["eo_fail_cloud"] / eo_att
        sar_ok_frac = met["sar_success"] / sar_att
        print(
            f"  {name:6s}  EO attempts={met['eo_attempts']:3d}  "
            f"EO success={100*met['eo_success_rate']:5.1f}%  "
            f"EO cloud-fail={100*eo_cloud_fail_frac:5.1f}%  "
            f"SAR attempts={met['sar_attempts']:3d}  "
            f"SAR success={100*sar_ok_frac:5.1f}%  "
            f"coverage={100*met['confirmed_coverage']:5.1f}%  "
            f"cloud={met['cloud_mean']:.2f}"
        )
        if name == "heavy" and eo_cloud_fail_frac < 0.45:
            print("  WARN: HEAVY EO should fail often under cloud")
            ok = False
        if name == "heavy" and sar_ok_frac < 0.85:
            print("  WARN: HEAVY SAR should succeed whenever in access")
            ok = False
        if name == "clear" and met["eo_success_rate"] < 0.55:
            print("  WARN: CLEAR EO success looks too low")
            ok = False

    print()
    print("PASS" if ok else "CHECK WARNINGS")


if __name__ == "__main__":
    main()
