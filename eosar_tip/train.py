"""Shared-policy PPO for EO–SAR tip-and-cue. Heuristics are never substituted."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import List, Optional

from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.env.wrappers.pettingzoo_env import ParallelPettingZooEnv
from ray.rllib.models import ModelCatalog
from ray.tune.registry import register_env

from .config import PRESETS, EnvConfig
from .env import make_env_for_method
from .evaluate import evaluate_algo, evaluate_method
from .models import FlatMLPModel
from .plot import plot_training_curves

ModelCatalog.register_custom_model("eosar_mlp", FlatMLPModel)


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


def _env_creator(cfg: EnvConfig):
    def _fn(_):
        return ParallelPettingZooEnv(make_env_for_method("shared_ppo", cfg))

    return _fn


def build_trainer(
    cfg: EnvConfig,
    num_gpus: int = 0,
    num_env_runners: int = 2,
    train_batch_size: int = 4096,
):
    dummy = make_env_for_method("shared_ppo", cfg)
    agent0 = dummy.agents[0]
    obs_sp = dummy.observation_space(agent0)
    act_sp = dummy.action_space(agent0)
    env_name = f"eosar_shared_{id(cfg)}"
    register_env(env_name, _env_creator(cfg))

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
            train_batch_size=train_batch_size,
            minibatch_size=min(1024, train_batch_size),
            num_sgd_iter=8,
            lr=3e-4,
            gamma=0.99,
            lambda_=0.95,
            entropy_coeff=0.05,
            clip_param=0.2,
            vf_clip_param=20.0,
            model={
                "custom_model": "eosar_mlp",
                "custom_model_config": {"hid": 128},
                "vf_share_layers": True,
            },
        )
        .multi_agent(
            policies={"shared_policy": (None, obs_sp, act_sp, {})},
            policy_mapping_fn=map_fn,
        )
        .resources(num_gpus=num_gpus)
        .env_runners(num_env_runners=num_env_runners)
    )
    return config.build()


def train(
    preset: str = "mixed",
    iters: int = 16,
    num_gpus: int = 0,
    num_env_runners: int = 2,
    eval_every: int = 1,
    eval_seeds: Optional[List[int]] = None,
    out_dir: Optional[str] = None,
):
    import ray

    os.environ.setdefault("RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO", "0")
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset}")
    cfg = PRESETS[preset]
    seeds = list(eval_seeds or [11, 22, 33])
    ray.init(ignore_reinit_error=True)
    ModelCatalog.register_custom_model("eosar_mlp", FlatMLPModel)
    algo = build_trainer(cfg, num_gpus=num_gpus, num_env_runners=num_env_runners)

    hist = []
    met0 = evaluate_algo(algo, "shared_ppo", cfg, seeds)
    hist.append(
        {
            "iter": 0,
            "return": float("nan"),
            "successes_per_episode": met0["successes_per_episode"],
            "successes_std": met0["successes_per_episode_std"],
            "quality_per_episode": met0["quality_per_episode"],
            "confirmed_coverage": met0["confirmed_coverage"],
        }
    )
    print(
        f"shared_ppo iter   0  UNTRAINED  ok/ep={met0['successes_per_episode']:.1f} "
        f"(±{met0['successes_per_episode_std']:.1f})  "
        f"quality={met0['quality_per_episode']:.1f}  "
        f"cov={100*met0['confirmed_coverage']:.1f}%  source={met0['source']}",
        flush=True,
    )

    for i in range(1, iters + 1):
        res = algo.train()
        ret = _mean_return(res)
        row = {
            "iter": i,
            "return": ret,
            "successes_per_episode": float("nan"),
            "successes_std": float("nan"),
            "quality_per_episode": float("nan"),
            "confirmed_coverage": float("nan"),
        }
        if i == 1 or i % eval_every == 0 or i == iters:
            met = evaluate_algo(algo, "shared_ppo", cfg, seeds)
            row["successes_per_episode"] = met["successes_per_episode"]
            row["successes_std"] = met["successes_per_episode_std"]
            row["quality_per_episode"] = met["quality_per_episode"]
            row["confirmed_coverage"] = met["confirmed_coverage"]
            print(
                f"shared_ppo iter {i:3d}  return={ret:8.1f}  "
                f"ok/ep={met['successes_per_episode']:.1f} "
                f"(±{met['successes_per_episode_std']:.1f})  "
                f"quality={met['quality_per_episode']:.1f}  "
                f"cov={100*met['confirmed_coverage']:.1f}%",
                flush=True,
            )
        else:
            print(f"shared_ppo iter {i:3d}  return={ret:8.1f}", flush=True)
        hist.append(row)

    phen = evaluate_method("phenomenology_heuristic", preset, seeds)
    eo = evaluate_method("eo_greedy", preset, seeds)
    last = next(r for r in reversed(hist) if r.get("successes_per_episode") == r.get("successes_per_episode"))
    print(
        f"\nMIXED comparison (eval seeds {seeds}, source heuristic vs rllib):\n"
        f"  eo_greedy                 ok/ep={eo['successes_per_episode']:.1f}  "
        f"quality={eo['quality_per_episode']:.1f}  source={eo['source']}\n"
        f"  phenomenology_heuristic   ok/ep={phen['successes_per_episode']:.1f}  "
        f"quality={phen['quality_per_episode']:.1f}  source={phen['source']}\n"
        f"  shared_ppo iter {last['iter']}        ok/ep={last['successes_per_episode']:.1f}  "
        f"quality={last['quality_per_episode']:.1f}  source=rllib",
        flush=True,
    )

    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        try:
            algo.save(out_dir)
        except Exception as exc:
            print(f"checkpoint save skipped: {exc}", flush=True)
        csv_path = Path(out_dir) / "training_history.csv"
        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "iter", "return", "successes_per_episode", "successes_std",
                    "quality_per_episode", "confirmed_coverage",
                ],
            )
            w.writeheader()
            w.writerows(hist)
        (Path(out_dir) / "training_history.json").write_text(json.dumps(hist, indent=2))
        plot_training_curves(
            hist,
            Path(out_dir) / "training_curves.png",
            hlines={
                "eo_greedy": eo["successes_per_episode"],
                "phenomenology_heuristic": phen["successes_per_episode"],
            },
        )
        figs = Path("eosar_tip_results") / "figs"
        figs.mkdir(parents=True, exist_ok=True)
        plot_training_curves(
            hist,
            figs / "training_curves.png",
            hlines={
                "eo_greedy": eo["successes_per_episode"],
                "phenomenology_heuristic": phen["successes_per_episode"],
            },
        )
    ray.shutdown()
    return hist


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", default="mixed")
    p.add_argument("--iters", type=int, default=16)
    p.add_argument("--num-gpus", type=int, default=0)
    p.add_argument("--num-env-runners", type=int, default=2)
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--out", default="eosar_tip_results/ckpts/shared_ppo")
    args = p.parse_args()
    train(
        preset=args.preset,
        iters=args.iters,
        num_gpus=args.num_gpus,
        num_env_runners=args.num_env_runners,
        eval_every=args.eval_every,
        out_dir=args.out,
    )


if __name__ == "__main__":
    main()
