"""Train IPPO, shared PPO, centralized PPO, and hierarchical graph PPO.

Every iteration logs *env return* from RLlib and a frozen-policy custody eval
on held-out seeds so learning (or collapse) is visible. Heuristics are never
substituted for these numbers.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import replace
from pathlib import Path
from typing import List, Optional

import numpy as np
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.env.wrappers.pettingzoo_env import ParallelPettingZooEnv
from ray.rllib.models import ModelCatalog
from ray.tune.registry import register_env

from .config import PPOHyperParams, PRESETS, EnvConfig, format_experiment_config, with_sats
from .env import make_env_for_method
from .evaluate import evaluate_algo
from .models import CommGraphHierModel, FlatMLPModel

ModelCatalog.register_custom_model("comm_graph_hier", CommGraphHierModel)
ModelCatalog.register_custom_model("flat_mlp", FlatMLPModel)

# ppo_fusion / ppo_coast / ppo_local_coast are flat-tip PPO configs on the
# ablation observation modes. They are not part of the default training loop.
RL_METHODS = (
    "shared_ppo",
    "ippo",
    "centralized_ppo",
    "hier_comm",
    "ppo_fusion",
    "ppo_coast",
    "ppo_local_coast",
)


def _mean_return(res: dict) -> float:
    for key in (
        ("env_runners", "episode_return_mean"),
        ("env_runners", "episode_reward_mean"),
        ("episode_return_mean",),
        ("episode_reward_mean",),
    ):
        cur = res
        ok = True
        for k in key:
            if not isinstance(cur, dict) or k not in cur:
                ok = False
                break
            cur = cur[k]
        if ok and cur is not None:
            try:
                v = float(cur)
                if v == v:
                    return v
            except (TypeError, ValueError):
                pass
    return float("nan")


def _env_creator(method: str, cfg: EnvConfig):
    def _fn(_):
        return ParallelPettingZooEnv(make_env_for_method(method, cfg))

    return _fn


def build_trainer(
    method: str,
    cfg: EnvConfig,
    num_gpus: int = 0,
    num_env_runners: int = 2,
    train_batch_size: int = 4096,
    ppo: Optional[PPOHyperParams] = None,
):
    hp = replace(
        ppo or PPOHyperParams(),
        train_batch_size=int(train_batch_size),
        num_env_runners=int(num_env_runners),
        num_gpus=int(num_gpus),
    )
    dummy = make_env_for_method(method, cfg)
    obs_sp = dummy.observation_space("sat_0")
    act_sp = dummy.action_space("sat_0")
    # Stable name so a later process can register the same env and restore weights.
    env_name = f"custody_{method}"
    register_env(env_name, _env_creator(method, cfg))

    use_hier_model = method in ("hier_comm", "hier", "hierarchical")
    model_cfg = {
        "custom_model": "comm_graph_hier" if use_hier_model else "flat_mlp",
        "custom_model_config": {"hid": hp.hidden_size, "attn_mask_fill": hp.attn_mask_fill},
        "vf_share_layers": hp.vf_share_layers,
    }

    if method == "ippo":
        policies = {f"p_{i}": (None, obs_sp, act_sp, {}) for i in range(cfg.num_sats)}

        def map_fn(agent_id, *args, **kwargs):
            return f"p_{int(str(agent_id).split('_')[1])}"

    else:
        policies = {"shared_policy": (None, obs_sp, act_sp, {})}

        def map_fn(*args, **kwargs):
            return "shared_policy"

    config = (
        PPOConfig()
        .api_stack(
            enable_rl_module_and_learner=False,
            enable_env_runner_and_connector_v2=False,
        )
        .environment(env_name)
        .framework("torch")
        .training(
            train_batch_size=hp.train_batch_size,
            minibatch_size=hp.effective_minibatch(),
            num_sgd_iter=hp.num_sgd_iter,
            lr=hp.lr,
            gamma=hp.gamma,
            lambda_=hp.lambda_,
            entropy_coeff=hp.entropy_coeff,
            clip_param=hp.clip_param,
            vf_clip_param=hp.vf_clip_param,
            model=model_cfg,
        )
        .multi_agent(policies=policies, policy_mapping_fn=map_fn)
        .resources(num_gpus=num_gpus)
        .env_runners(num_env_runners=num_env_runners)
    )
    return config.build()


def train(
    method: str = "hier_comm",
    preset: str = "hard",
    num_sats: int = 4,
    iters: int = 40,
    num_gpus: int = 0,
    num_env_runners: int = 2,
    eval_every: int = 2,
    eval_seeds: Optional[List[int]] = None,
    out_dir: Optional[str] = None,
    train_batch_size: int = 4096,
):
    import ray

    os.environ.setdefault("RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO", "0")
    if method not in RL_METHODS:
        raise ValueError(f"method must be one of {RL_METHODS}, got {method}")
    cfg = with_sats(PRESETS[preset], num_sats)
    seeds = list(eval_seeds or [11, 22, 33])
    hp = replace(
        PPOHyperParams(),
        train_batch_size=int(train_batch_size),
        num_env_runners=int(num_env_runners),
        num_gpus=int(num_gpus),
    )
    config_text = format_experiment_config(
        cfg, preset=preset, ppo=hp, method=method, eval_seeds=seeds,
    )
    print(config_text, flush=True)
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "experiment_config.txt").write_text(config_text)
    ray.init(ignore_reinit_error=True)
    ModelCatalog.register_custom_model("comm_graph_hier", CommGraphHierModel)
    ModelCatalog.register_custom_model("flat_mlp", FlatMLPModel)
    algo = build_trainer(
        method, cfg,
        num_gpus=num_gpus,
        num_env_runners=num_env_runners,
        train_batch_size=train_batch_size,
    )
    hist = []
    # Iteration 0 = untrained network (must be near-random, not a heuristic).
    met0 = evaluate_algo(algo, method, cfg, seeds)
    row0 = {"iter": 0, "return": float("nan"), "custody": met0["custody"], "custody_std": met0["custody_std"]}
    hist.append(row0)
    print(
        f"{method} iter   0  UNTRAINED  custody={100*met0['custody']:.1f}% "
        f"(±{100*met0['custody_std']:.1f}%)  source={met0['source']}",
        flush=True,
    )

    for i in range(1, iters + 1):
        res = algo.train()
        ret = _mean_return(res)
        row = {"iter": i, "return": ret, "custody": float("nan"), "custody_std": float("nan")}
        if i == 1 or i % eval_every == 0 or i == iters:
            met = evaluate_algo(algo, method, cfg, seeds)
            row["custody"] = met["custody"]
            row["custody_std"] = met["custody_std"]
            print(
                f"{method} iter {i:3d}  return={ret:8.1f}  "
                f"custody={100*met['custody']:.1f}% (±{100*met['custody_std']:.1f}%)",
                flush=True,
            )
        else:
            print(f"{method} iter {i:3d}  return={ret:8.1f}", flush=True)
        hist.append(row)

    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        try:
            algo.save(out_dir)
        except Exception as exc:
            print(f"checkpoint save skipped: {exc}", flush=True)
        csv_path = Path(out_dir) / "training_history.csv"
        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["iter", "return", "custody", "custody_std"])
            w.writeheader()
            w.writerows(hist)
        (Path(out_dir) / "training_history.json").write_text(json.dumps(hist, indent=2))
    ray.shutdown()
    return hist


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", default="hier_comm", choices=list(RL_METHODS))
    p.add_argument("--preset", default="hard")
    p.add_argument("--num-sats", type=int, default=4)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--num-gpus", type=int, default=0)
    p.add_argument("--num-env-runners", type=int, default=2)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--out", default="custody_hier_results/ckpts")
    args = p.parse_args()
    train(
        method=args.method,
        preset=args.preset,
        num_sats=args.num_sats,
        iters=args.iters,
        num_gpus=args.num_gpus,
        num_env_runners=args.num_env_runners,
        eval_every=args.eval_every,
        out_dir=str(Path(args.out) / args.method),
    )


if __name__ == "__main__":
    main()
