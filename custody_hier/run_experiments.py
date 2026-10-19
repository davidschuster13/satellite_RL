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

from .config import EASY, HARD, HARD_LINK, MEDIUM, with_sats
from .env import make_env_for_method
from .evaluate import (
    CONTROLLER_METHODS,
    controller_comparison,
    controller_csv_text,
    evaluate_method,
    format_ceiling_summary,
    format_controller_table,
    rollout_episode,
)
from .plot import (
    plot_ablation_bars,
    plot_gap_vs_x,
    plot_hard_comparison,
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


# Adjacent 4-plane Walker sats are ~9800 km. Both sweeps use this grid.
COMM_RANGES = [5000, 8000, 10000, 11000, 15000, 20000]
# Methods on the communication-sensitive preset: local policies should stay
# flat; fusion policies should move once the link reaches the neighbor.
LINK_METHODS = [
    "greedy",
    "coast_only",
    "local_greedy_with_coast",
    "fusion_only",
    "hier_heuristic",
    "privileged",
]


def sweep_comm_range(
    num_sats=4,
    episodes_seeds=DEFAULT_SEEDS,
    max_steps=200,
    base=None,
    methods=None,
):
    """Custody vs ISL range. Default base is original HARD (often flat)."""
    base = HARD if base is None else base
    methods = list(methods or GAP_METHODS)
    series = {m: [] for m in methods}
    for r in COMM_RANGES:
        cfg = with_sats(replace(base, comm_range_km=float(r), max_steps=max_steps), num_sats)
        print(f"  comm_range={r} km", flush=True)
        for m in methods:
            series[m].append(_eval(m, cfg, episodes_seeds)["custody"])
    return {"x": list(COMM_RANGES), "series": series, "methods": methods}


def sweep_comm_range_hard_link(num_sats=4, episodes_seeds=DEFAULT_SEEDS, max_steps=200):
    """HARD_LINK: one-step coast, heavier clutter, faster targets, FOV wide enough for the 9 800 km neighbor to share a contact."""
    return sweep_comm_range(
        num_sats=num_sats,
        episodes_seeds=episodes_seeds,
        max_steps=max_steps,
        base=HARD_LINK,
        methods=LINK_METHODS,
    )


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
    p.add_argument(
        "--controllers-only",
        action="store_true",
        help="HARD table only: hier, fusion_only, coast_only, local_greedy_with_coast, greedy, privileged",
    )
    p.add_argument(
        "--comm-sweep",
        action="store_true",
        help="Custody vs ISL range on HARD_LINK (original HARD preset is not modified)",
    )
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
    if args.controllers_only:
        cfg = with_sats(replace(HARD, max_steps=240), args.num_sats)
        print("HARD controller ablation", flush=True)
        rows = controller_comparison(cfg, list(seeds))
        print(format_controller_table(rows), flush=True)
        print(flush=True)
        print(format_ceiling_summary(rows), flush=True)
        csv_path = out / "controller_comparison.csv"
        csv_path.write_text(controller_csv_text(rows))
        plot_ablation_bars(
            {m: rows[m]["custody"] for m in CONTROLLER_METHODS},
            fig / "controller_comparison.png",
            title="HARD controller ablation (heuristics)",
        )
        (out / "controller_comparison.json").write_text(json.dumps(rows, indent=2))
        print(f"Wrote {csv_path} and {fig / 'controller_comparison.png'}", flush=True)
        return
    if args.comm_sweep:
        print("Custody vs ISL range on HARD_LINK", flush=True)
        link = sweep_comm_range_hard_link(num_sats=args.num_sats, episodes_seeds=seeds, max_steps=200)
        plot_gap_vs_x(
            link["series"], link["x"],
            "ISL range (km)",
            "HARD_LINK — custody vs communication range",
            fig / "custody_vs_comm_range_hard_link.png",
        )
        csv_path = out / "comm_range_hard_link.csv"
        with csv_path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["comm_range_km", *link["methods"]])
            for i, r in enumerate(link["x"]):
                w.writerow([r, *[f"{link['series'][m][i]:.6f}" for m in link["methods"]]])
        (out / "comm_range_hard_link.json").write_text(json.dumps(link, indent=2))
        print(f"Wrote {csv_path} and {fig / 'custody_vs_comm_range_hard_link.png'}", flush=True)
        for m in link["methods"]:
            ys = " ".join(f"{100*y:.1f}" for y in link["series"][m])
            print(f"  {m:<24} {ys}", flush=True)
        return
    train_hist = {}
    trained_eval = {}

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

# HARD comparison bar chart (heuristics + any trained finals we already have)
    hard_means = {
        "random": comparison["hard"]["random"]["custody"],
        "greedy": comparison["hard"]["greedy"]["custody"],
        "auction": comparison["hard"]["auction"]["custody"],
        "hier_heuristic": comparison["hard"]["hier_heuristic"]["custody"],
        "privileged": comparison["hard"]["privileged"]["custody"],
    }
    # Optional: fold in trained PPO finals if present
    if "shared_ppo" in trained_eval:
        hard_means["shared_ppo"] = trained_eval["shared_ppo"]["custody"]
    if "hier_comm" in trained_eval:
        hard_means["hier_comm"] = trained_eval["hier_comm"]["custody"]

    plot_hard_comparison(
        hard_means,
        fig / "hard_comparison.png",
        title="HARD preset — mean custody (heuristics + trained PPO if available)",
    )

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
        # ---- HARD comparison bar chart (always safe) ----
    hard_means = {}
    try:
        hard_block = comparison.get("hard", comparison)
        for k in ("random", "greedy", "auction", "hier_heuristic", "privileged"):
            if k in hard_block and "custody" in hard_block[k]:
                hard_means[k] = hard_block[k]["custody"]
    except Exception as exc:
        print(f"hard_means from comparison failed: {exc}", flush=True)

    # Optional trained finals (may be empty on --heuristics-only)
    for k in ("shared_ppo", "hier_comm"):
        if k in trained_eval and "custody" in trained_eval[k]:
            hard_means[k] = trained_eval[k]["custody"]

    if hard_means:
        plot_hard_comparison(
            hard_means,
            fig / "hard_comparison.png",
            title="HARD preset — mean custody",
        )
        print(f"Wrote {fig / 'hard_comparison.png'}", flush=True)
    else:
        print("Skipping hard_comparison.png (no custody means available)", flush=True)
    (out / "metrics.json").write_text(json.dumps(payload, indent=2, default=float))
    print(f"Wrote {out / 'metrics.json'} and figures under {fig}", flush=True)


if __name__ == "__main__":
    main()
