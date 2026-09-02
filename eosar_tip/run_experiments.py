"""Phase 3: heuristic sweeps and publication figures. No PPO aliases."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

from .config import MIXED
from .env import make_env_for_method
from .evaluate import comparison_table, evaluate_method, rollout_episode
from .plot import (
    plot_ablation,
    plot_cloud_sensitivity,
    plot_example_rollout,
    plot_preset_comparison,
)
from .policies import phenomenology_actions

DEFAULT_SEEDS = (11, 22, 33, 44, 55)
ABLATION = (
    "eo_greedy",
    "sar_greedy",
    "phenomenology_no_tip",
    "phenomenology_heuristic",
    "privileged_oracle",
)
CLOUD_METHODS = (
    "eo_greedy",
    "sar_greedy",
    "phenomenology_heuristic",
    "privileged_oracle",
)
CLOUD_MEANS = (0.08, 0.22, 0.35, 0.45, 0.62, 0.78)


def sweep_cloud(seeds, max_steps: int):
    xs = list(CLOUD_MEANS)
    series = {m: [] for m in CLOUD_METHODS}
    for mu in xs:
        std = 0.06 if mu < 0.15 else (0.12 if mu > 0.7 else 0.22)
        cfg = replace(MIXED, cloud_mean=float(mu), cloud_std=float(std), max_steps=max_steps)
        print(f"  cloud_mean={mu:.2f}", flush=True)
        for m in CLOUD_METHODS:
            met = evaluate_method(m, preset=f"cloud_{mu:.2f}", seeds=list(seeds), config=cfg)
            series[m].append(met["successes_per_episode"])
    return {"x": xs, "series": series}


def ablation_mixed(seeds, max_steps: int):
    out = {}
    print("Ablation MIXED", flush=True)
    for m in ABLATION:
        met = evaluate_method(m, "mixed", seeds=list(seeds), max_steps=max_steps)
        out[m] = met
        print(
            f"  {m:24s}  ok/ep={met['successes_per_episode']:5.1f}  "
            f"quality={met['quality_per_episode']:5.1f}  "
            f"cov={100*met['confirmed_coverage']:5.1f}%  tips={100*met['tip_rate']:4.1f}%",
            flush=True,
        )
    return out


def example_rollout(seed: int, max_steps: int):
    env = make_env_for_method("phenomenology_heuristic", replace(MIXED, max_steps=max_steps))
    rollout_episode(env, lambda e, o: phenomenology_actions(e), seed=seed)
    return env.frame_log


def _write_csv(path: Path, rows: list):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="eosar_tip_results")
    p.add_argument("--seeds", type=int, nargs="*", default=list(DEFAULT_SEEDS))
    p.add_argument("--steps", type=int, default=300)
    args = p.parse_args()
    seeds = tuple(args.seeds)
    out = Path(args.out)
    figs = out / "figs"
    figs.mkdir(parents=True, exist_ok=True)

    print("Preset comparison (heuristics only)", flush=True)
    comparison = comparison_table(list(seeds), max_steps=args.steps)

    print("\nCloud opacity sweep", flush=True)
    cloud = sweep_cloud(seeds, args.steps)

    ablation = ablation_mixed(seeds, args.steps)

    print("Example MIXED rollout (seed 11)", flush=True)
    frames = example_rollout(int(seeds[0]), args.steps)

    plot_preset_comparison(comparison, figs / "preset_comparison.png")
    plot_cloud_sensitivity(cloud["x"], cloud["series"], figs / "cloud_sensitivity.png")
    plot_ablation(
        {k: ablation[k]["successes_per_episode"] for k in ABLATION},
        figs / "ablation.png",
        title="Ablation — MIXED (heuristics, not PPO)",
    )
    plot_example_rollout(frames, figs / "example_rollout.png")

    preset_rows = []
    for preset, methods in comparison.items():
        for method, met in methods.items():
            row = dict(met)
            row["preset"] = preset
            row["method"] = method
            preset_rows.append(row)
    _write_csv(out / "preset_comparison.csv", preset_rows)
    _write_csv(
        out / "ablation.csv",
        [dict(met) for met in ablation.values()],
    )
    cloud_rows = []
    for i, mu in enumerate(cloud["x"]):
        for m, ys in cloud["series"].items():
            cloud_rows.append({"cloud_mean": mu, "method": m, "successes_per_episode": ys[i]})
    _write_csv(out / "cloud_sensitivity.csv", cloud_rows)

    payload = {
        "comparison": comparison,
        "cloud": cloud,
        "ablation": ablation,
        "note": (
            "All rows are heuristics. shared_ppo is not in these figures. "
            "training_curves.png is Phase 4."
        ),
    }
    (out / "metrics.json").write_text(json.dumps(payload, indent=2, default=float))
    print(f"Wrote {out / 'metrics.json'} and figures under {figs}", flush=True)


if __name__ == "__main__":
    main()
