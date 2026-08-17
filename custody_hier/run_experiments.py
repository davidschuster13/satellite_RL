"""Run paper experiments and export metrics + figures.

Heuristics and RL are *never* mixed:
  greedy / auction / hier_heuristic / privileged / random  — controllers
  shared_ppo / ippo / centralized_ppo / hier_comm          — trained PPO only

Default is heuristics + a real PPO training run for shared_ppo and hier_comm
so training_curves.png cannot be a flat placeholder.

  python -m custody_hier.run_experiments --heuristics-only
  python -m custody_hier.run_experiments --train-iters 30
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

from .config import EASY, HARD, MEDIUM, with_sats
from .env import make_env_for_method
from .evaluate import evaluate_method, rollout_episode
from .plot import (
    plot_ablation_bars,
    plot_gap_vs_x,
    plot_rollout_tracks,
    plot_scalability,
    plot_training_curves,
)
from .policies import hierarchical_actions

HEURISTICS = ["random", "greedy", "auction", "hier_heuristic", "privileged"]
DEFAULT_SEEDS = (11, 22, 33, 44, 55)
# Names used on gap plots (honest: no fake PPO labels)
GAP_METHODS = ["greedy", "auction", "hier_heuristic", "privileged"]


def _eval(method, cfg, seeds):
    return evaluate_method(method, cfg, list(seeds))


def sweep_comm_range(num_sats=4, episodes_seeds=DEFAULT_SEEDS, max_steps=200):
    # Adjacent 4-plane Walker sats are ~9800 km; HARD default is 11000 km.
    ranges = [5000, 8000, 10000, 11000, 15000, 20000]
    series = {m: [] for m in GAP_METHODS}
    for r in ranges:
        cfg = replace(HARD, comm_range_km=float(r), max_steps=max_steps)
        cfg = with_sats(cfg, num_sats)
        print(f"  comm_range={r} km", flush=True)
        for m in GAP_METHODS:
            series[m].append(_eval(m, cfg, episodes_seeds)["custody"])
    return {"x": ranges, "series": series}


def sweep_noise(num_sats=4, episodes_seeds=DEFAULT_SEEDS, max_steps=200):
    # Include HARD default FP=0.40.
    fps = [0.0, 0.20, 0.40, 0.60, 0.85]
    series = {m: [] for m in GAP_METHODS}
    for fp in fps:
        cfg = replace(HARD, false_positive_rate=fp, sensor_noise_std=0.04 + 0.18 * fp, max_steps=max_steps)
        cfg = with_sats(cfg, num_sats)
        print(f"  false_positive={fp}", flush=True)
        for m in GAP_METHODS:
            series[m].append(_eval(m, cfg, episodes_seeds)["custody"])
    return {"x": fps, "series": series}


def sweep_sats(episodes_seeds=DEFAULT_SEEDS, max_steps=180):
    ns = [4, 8, 12]
    series = {m: [] for m in ["greedy", "auction", "hier_heuristic", "privileged"]}
    for n in ns:
        cfg = with_sats(replace(HARD, max_steps=max_steps), n)
        print(f"  num_sats={n}", flush=True)
        for m in series:
            series[m].append(_eval(m, cfg, episodes_seeds)["custody"])
    return {"x": ns, "series": series}


def _load_training_csv(path: Path):
    if not path.is_file():
        return []
    rows = []
    with path.open() as f:
        for rec in csv.DictReader(f):
            ret = rec.get("return", "")
            rows.append({
                "iter": int(float(rec["iter"])),
                "return": float(ret) if ret not in ("", "nan", "NaN") else float("nan"),
                "custody": float(rec["custody"]),
                "custody_std": float(rec.get("custody_std") or 0.0),
            })
    return rows


def comparison_table(num_sats=4, seeds=DEFAULT_SEEDS, max_steps=240):
    out = {}
    for preset, cfg0 in [("easy", EASY), ("medium", MEDIUM), ("hard", HARD)]:
        cfg = with_sats(replace(cfg0, max_steps=max_steps), num_sats)
        out[preset] = {}
        print(f"Heuristic comparison preset={preset}", flush=True)
        for m in HEURISTICS:
            met = _eval(m, cfg, seeds)
            out[preset][m] = met
            print(
                f"  {m:16s}  custody={100*met['custody']:.1f}%  "
                f"handoff={met['handoffs']:.1f}  source={met['source']}",
                flush=True,
            )
    return out


def ablation_hard(num_sats=4, seeds=DEFAULT_SEEDS, max_steps=240):
    hard = with_sats(replace(HARD, max_steps=max_steps), num_sats)
    no_comm = replace(hard, comm_range_km=2.0e4, packet_dropout=0.0)
    no_noise = replace(hard, sensor_noise_std=0.01, false_positive_rate=0.0)
    return {
        "random": _eval("random", hard, seeds)["custody"],
        "greedy": _eval("greedy", hard, seeds)["custody"],
        "auction": _eval("auction", hard, seeds)["custody"],
        "hier_heuristic": _eval("hier_heuristic", hard, seeds)["custody"],
        "privileged": _eval("privileged", hard, seeds)["custody"],
        "hier_no_comm_limit": _eval("hier_heuristic", no_comm, seeds)["custody"],
        "hier_no_noise": _eval("hier_heuristic", no_noise, seeds)["custody"],
        "greedy_no_noise": _eval("greedy", no_noise, seeds)["custody"],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="custody_hier_results")
    p.add_argument("--num-sats", type=int, default=4)
    p.add_argument("--seeds", type=int, nargs="*", default=list(DEFAULT_SEEDS))
    p.add_argument("--heuristics-only", action="store_true")
    p.add_argument("--train-iters", type=int, default=30,
                   help="PPO iterations per RL method. 0 = skip training.")
    p.add_argument("--num-gpus", type=int, default=0)
    p.add_argument("--num-env-runners", type=int, default=2)
    p.add_argument("--eval-every", type=int, default=2)
    args = p.parse_args()
    if args.heuristics_only:
        args.train_iters = 0
    seeds = tuple(args.seeds)
    out = Path(args.out)
    fig = out / "figures"
    fig.mkdir(parents=True, exist_ok=True)

    print("Sweep: communication range (heuristics only)", flush=True)
    comm = sweep_comm_range(num_sats=args.num_sats, episodes_seeds=seeds)
    print("Sweep: sensor noise / false positives (heuristics only)", flush=True)
    noise = sweep_noise(num_sats=args.num_sats, episodes_seeds=seeds)
    print("Sweep: satellite count (heuristics only)", flush=True)
    scale = sweep_sats(episodes_seeds=seeds)
    print("Preset comparison + HARD ablation (heuristics only)", flush=True)
    comparison = comparison_table(num_sats=args.num_sats, seeds=seeds)
    ab = ablation_hard(num_sats=args.num_sats, seeds=seeds)

    plot_gap_vs_x(
        comm["series"], comm["x"],
        "ISL range (km)",
        "Custody vs communication range — heuristics (not PPO)",
        fig / "custody_vs_comm_range.png",
    )
    plot_gap_vs_x(
        noise["series"], noise["x"],
        "False-positive rate",
        "Custody vs sensor clutter — heuristics (not PPO)",
        fig / "custody_vs_noise.png",
    )
    plot_scalability(scale["series"], scale["x"], fig / "scalability.png")
    plot_ablation_bars(ab, fig / "ablation_bars.png", title="Ablation — HARD (heuristics)")

    env = make_env_for_method("hier_comm", with_sats(HARD, args.num_sats))
    rollout_episode(env, lambda e, o: hierarchical_actions(e), seed=int(seeds[0]))
    plot_rollout_tracks(env, fig / "rollout_tracks.png")

    train_hist = {}
    trained_eval = {}
    if args.train_iters > 0:
        from .train import train as rl_train

        for m in ("shared_ppo", "hier_comm"):
            print(f"\n=== REAL PPO TRAIN {m} ({args.train_iters} iters) ===", flush=True)
            train_hist[m] = rl_train(
                method=m,
                preset="hard",
                num_sats=args.num_sats,
                iters=args.train_iters,
                num_gpus=args.num_gpus,
                num_env_runners=args.num_env_runners,
                eval_every=args.eval_every,
                eval_seeds=list(seeds[:3]),
                out_dir=str(out / "ckpts" / m),
            )
            last = next(r for r in reversed(train_hist[m]) if r.get("custody") == r.get("custody"))
            trained_eval[m] = last
            print(
                f"  {m} final trained custody={100*last['custody']:.1f}% "
                f"(iter 0 was untrained weights, not a heuristic)",
                flush=True,
            )
        hlines = {
            "greedy": comparison["hard"]["greedy"]["custody"],
            "hier_heuristic": comparison["hard"]["hier_heuristic"]["custody"],
            "random": comparison["hard"]["random"]["custody"],
        }
        plot_training_curves(train_hist, fig / "training_curves.png", hlines=hlines)
    else:
        # Re-plot real PPO logs if they already exist; never invent curves.
        for m in ("shared_ppo", "hier_comm"):
            hist = _load_training_csv(out / "ckpts" / m / "training_history.csv")
            if hist:
                train_hist[m] = hist
                last = next(r for r in reversed(hist) if r.get("custody") == r.get("custody"))
                trained_eval[m] = last
        if train_hist:
            hlines = {
                "greedy": comparison["hard"]["greedy"]["custody"],
                "hier_heuristic": comparison["hard"]["hier_heuristic"]["custody"],
                "random": comparison["hard"]["random"]["custody"],
            }
            plot_training_curves(train_hist, fig / "training_curves.png", hlines=hlines)
            print(f"Replotted training_curves.png from existing PPO CSVs.", flush=True)
        else:
            print(
                "Skipping PPO (--heuristics-only or --train-iters 0) and no "
                "training_history.csv found. training_curves.png not written.",
                flush=True,
            )

    payload = {
        "comm": comm,
        "noise": noise,
        "scale": scale,
        "comparison_heuristics": comparison,
        "ablation_heuristics": ab,
        "trained": trained_eval,
        "training_history": train_hist,
        "note": (
            "Heuristic names (greedy, auction, hier_heuristic, privileged, random) "
            "are hand-coded controllers. RL names (shared_ppo, hier_comm, ippo, "
            "centralized_ppo) appear only after PPO training; iter 0 is an untrained net."
        ),
    }
    (out / "metrics.json").write_text(json.dumps(payload, indent=2, default=float))
    print(f"Wrote {out / 'metrics.json'} and figures under {fig}", flush=True)


if __name__ == "__main__":
    main()
